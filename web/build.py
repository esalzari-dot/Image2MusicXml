"""Costruisce la PWA in web/dist, pronta per Cloudflare Pages. Usa solo la libreria standard.

    npm ci && python3 build.py

I pacchetti scaricati (versioni e impronte in sources.json) restano in web/.cache.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
SOURCE, DIST, CACHE = HERE / "src", HERE / "dist", HERE / ".cache"
PACKAGE = HERE.parent / "image2musicxml"
MODULES = HERE / "node_modules"
PART = 8 * 1024 * 1024  # pezzi piccoli: avanzamento più regolare e meno memoria sul telefono
FILE_LIMIT = 25 * 1024 * 1024  # limite di Cloudflare Pages per ogni file
# Modelli che conviene eseguire sulla scheda grafica, con la forma dell'ingresso per scaldarla (null: varia)
ON_GPU = {"segnet": [1, 3, 320, 320], "encoder": [1, 1, 256, 1280], "PP-OCRv6_det": None}
PYODIDE_PACKAGES = ["numpy", "opencv-python", "pillow", "shapely", "pyclipper", "pyyaml", "six"]
# Moduli dell'applicazione che servono nel browser
OWN_MODULES = ["__init__", "convert", "diagrams", "faster", "midi", "mscz", "musicxml", "notation", "reader", "score", "signs", "tab", "title"]


def download(url: str, sha256: str) -> bytes:
    CACHE.mkdir(exist_ok=True)
    kept = CACHE / f"{sha256[:12]}-{url.rsplit('/', 1)[1]}"
    for attempt in range(4):
        if not kept.exists():
            try:
                print("scarico", url, flush=True)
                request = urllib.request.Request(url, headers={"User-Agent": "image2musicxml-build"})
                with urllib.request.urlopen(request, timeout=120) as response:
                    data = response.read()
            except OSError as error:
                print(f"  {error}", flush=True)
                time.sleep(2**attempt)
                continue
        else:
            data = kept.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha256:
            kept.unlink(missing_ok=True)
            sys.exit(f"{url}: il contenuto non corrisponde all'impronta attesa")
        kept.write_bytes(data)
        return data
    sys.exit(f"Impossibile scaricare {url}")


def version(package: str) -> str:
    return json.loads((MODULES / package / "package.json").read_text())["version"]


def _varint(data: bytes, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[at]
        value |= (byte & 0x7F) << shift
        at, shift = at + 1, shift + 7
        if byte < 0x80:
            return value, at


def _fields(data: bytes):
    """Campi di un messaggio protobuf: (numero, contenuto)."""
    at = 0
    while at < len(data):
        key, at = _varint(data, at)
        if key & 7 == 2:
            size, at = _varint(data, at)
            yield key >> 3, data[at : at + size]
            at += size
        elif key & 7 == 0:
            value, at = _varint(data, at)
            yield key >> 3, value
        else:
            at += 8 if key & 7 == 1 else 4


def metadata(model: bytes) -> dict[str, str]:
    """metadata_props di un file ONNX: per l'OCR contiene l'alfabeto, che onnxruntime-web non espone."""
    result = {}
    for number, content in _fields(model):
        if number == 14:
            entry = dict(_fields(content))
            result[entry[1].decode()] = entry.get(2, b"").decode()
    return result


def put(path: str, data: bytes) -> None:
    target = DIST / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def put_parts(data: bytes) -> list[str]:
    """Scrive un file grande a pezzi, in una cartella che dipende dal contenuto."""
    folder = f"modelli/{hashlib.sha256(data).hexdigest()[:12]}"
    parts = [f"./{folder}/{i // PART}.bin" for i in range(0, len(data), PART)]
    for i, part in enumerate(parts):
        put(part, data[i * PART : (i + 1) * PART])
    return parts


def build_models(sources: dict, rapidocr: zipfile.ZipFile) -> dict:
    with ThreadPoolExecutor(4) as pool:
        archives = pool.map(lambda m: download(m["url"], m["sha256"]), sources["models"])
    found = []
    for model, archive in zip(sources["models"], archives):
        with zipfile.ZipFile(io.BytesIO(archive)) as opened:
            (name,) = [n for n in opened.namelist() if n.endswith(".onnx")]
            found.append((Path(name).stem, model["stage"], opened.read(name)))
    for name in rapidocr.namelist():
        if name.endswith(".onnx"):
            found.append((Path(name).stem, "testo", rapidocr.read(name)))
    models = {}
    for name, stage, data in found:
        models[name] = {"size": len(data), "stage": stage, "parts": put_parts(data), "meta": metadata(data)}
        for start, dims in ON_GPU.items():
            if name.startswith(start):
                models[name]["gpu"] = {"dims": dims}
    return models


def build_libraries(sources: dict) -> dict[str, str]:
    """Copia le librerie in lib/<nome>-<versione>; restituisce nome -> cartella."""
    wanted = {
        "pyodide": ("pyodide", ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip"]),
        "onnxruntime": ("onnxruntime-web", ["dist/ort.wasm.min.mjs", "dist/ort-wasm-simd-threaded.mjs", "dist/ort-wasm-simd-threaded.wasm", "dist/ort.webgpu.min.mjs", "dist/ort-wasm-simd-threaded.asyncify.mjs"]),
        "verovio": ("verovio", ["dist/verovio.mjs", "dist/verovio-module.mjs"]),
        "pdfjs": ("pdfjs-dist", ["legacy/build/pdf.min.mjs", "legacy/build/pdf.worker.min.mjs"]),
    }
    folders = {}
    for name, (package, files) in wanted.items():
        folders[name] = f"lib/{name}-{version(package)}"
        for file in files:
            put(f"{folders[name]}/{Path(file).name}", (MODULES / package / file).read_bytes())
    for folder in ("wasm", "standard_fonts"):
        for file in (MODULES / "pdfjs-dist" / folder).iterdir():
            put(f"{folders['pdfjs']}/{folder}/{file.name}", file.read_bytes())
    lock = json.loads((MODULES / "pyodide/pyodide-lock.json").read_text())
    lock["packages"] = {name: lock["packages"][name] for name in PYODIDE_PACKAGES}
    base = sources["pyodide_packages"].format(version=version("pyodide"))
    for package in lock["packages"].values():
        put(f"{folders['pyodide']}/{package['file_name']}", download(base + package["file_name"], package["sha256"]))
    put(f"{folders['pyodide']}/pyodide-lock.json", json.dumps(lock).encode())
    return folders


# ONNX Runtime copia ogni ingresso nella memoria di WebAssembly a ogni esecuzione. Quelli marcati con
# «kept» si copiano una volta sola: per il modello delle note sono 40 MB in meno a ogni simbolo.
COPY = "else m=w.byteLength,l=s._malloc(m),n.push(l),s.HEAPU8.set(new Uint8Array(w.buffer,w.byteOffset,m),l)}}"
KEEP = (
    "else m=w.byteLength,l=w.kept?.at,l||(l=s._malloc(m),s.HEAPU8.set(new Uint8Array(w.buffer,w.byteOffset,m),l),"
    "w.kept?(w.kept.at=l,w.kept.free=()=>s._free(l)):n.push(l))}}"
)


def keep_inputs(folder: str) -> None:
    script = DIST / folder / "ort.wasm.min.mjs"
    text = script.read_text("utf-8")
    if text.count(COPY) != 1:
        sys.exit("ONNX Runtime è cambiato: aggiorna COPY e KEEP in build.py")
    # Nome nuovo perché il contenuto non è più quello della versione pubblicata: le copie già scaricate restano valide a vita
    (DIST / folder / "ort.wasm.kept.mjs").write_text(text.replace(COPY, KEEP), "utf-8")
    script.unlink()


def build_program(wheels: list[zipfile.ZipFile]) -> bytes:
    """app.zip: il nostro codice Python, i sostituti per il browser e le librerie di solo Python."""
    content = {}
    for wheel in wheels:
        for name in wheel.namelist():
            if not name.endswith((".onnx", "/")) and "/testing/" not in name:
                content[name] = wheel.read(name)
    for name in OWN_MODULES:
        content[f"image2musicxml/{name}.py"] = (PACKAGE / f"{name}.py").read_bytes()
    for file in (SOURCE / "py").glob("*.py"):
        content[file.name] = file.read_bytes()
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(content):  # data fissa e ordine fisso: stesso codice, stesso file
            archive.writestr(zipfile.ZipInfo(name), content[name], zipfile.ZIP_DEFLATED)
    return packed.getvalue()


def commit() -> str:
    """Il commit pubblicato: l'app lo mostra, così si capisce quale versione si sta usando."""
    found = os.environ.get("CF_PAGES_COMMIT_SHA") or os.environ.get("WORKERS_CI_COMMIT_SHA")
    if not found:
        try:
            found = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return ""
    return found.strip()[:7]


def main() -> None:
    if not MODULES.is_dir():
        sys.exit("Mancano le librerie JavaScript: esegui prima «npm ci» nella cartella web")
    sources = json.loads((HERE / "sources.json").read_text())
    shutil.rmtree(DIST, ignore_errors=True)
    wheels = {w["name"]: zipfile.ZipFile(io.BytesIO(download(w["url"], w["sha256"]))) for w in sources["wheels"]}
    models = build_models(sources, wheels["rapidocr"])
    folders = build_libraries(sources)
    keep_inputs(folders["onnxruntime"])
    # La variante di ONNX Runtime per la scheda grafica supera il limite di Cloudflare: va divisa anche lei
    engine = (MODULES / "onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.wasm").read_bytes()
    gpu = {"size": len(engine), "parts": put_parts(engine)}
    library = []
    for file in sorted(f for f in DIST.rglob("*") if f.is_file()):
        url = f"./{file.relative_to(DIST).as_posix()}"
        only_gpu = url in gpu["parts"] or "webgpu" in url or "asyncify" in url
        library.append({"url": url, "size": file.stat().st_size} | ({"gpu": True} if only_gpu else {}))

    put("app.zip", build_program(list(wheels.values())))
    put("assets.json", json.dumps({"library": library, "models": models, "gpu": gpu, "version": commit()}, ensure_ascii=False).encode())
    for script in ("app.js", "lettore.js", "motore.js", "anteprima.js"):
        text = (SOURCE / script).read_text("utf-8")
        for name, folder in folders.items():
            text = text.replace(f"./lib/{name}/", f"./{folder}/")
        put(script, text.encode())
    for file in ("manifest.webmanifest", "_headers", "404.html"):
        put(file, (SOURCE / file).read_bytes())
    for icon in (SOURCE / "icone").glob("*.png"):
        put(f"icone/{icon.name}", icon.read_bytes())

    credits = (SOURCE / "licenze.html").read_text("utf-8")
    versions = {w["name"].upper(): w["version"] for w in sources["wheels"]}
    versions |= {"PYODIDE": version("pyodide"), "ORT": version("onnxruntime-web"), "VEROVIO": version("verovio"), "PDFJS": version("pdfjs-dist")}
    put("licenze.html", re.sub(r"%(\w+)%", lambda m: versions[m[1]], credits).encode())

    page = (PACKAGE / "static/index.html").read_text("utf-8")
    head = """<link rel="manifest" href="./manifest.webmanifest">
<link rel="icon" href="./icone/192.png">
<link rel="apple-touch-icon" href="./icone/180.png">
<meta name="theme-color" content="#1f5f8b">
<meta name="description" content="Da foto e PDF di spartiti a MIDI, MuseScore e tablatura, sul tuo dispositivo">"""
    for marker, content in (("<!--pwa:head-->", head), ("<!--pwa:script-->", '<script src="./app.js"></script>')):
        if marker not in page:
            sys.exit(f"index.html non contiene più {marker}")
        page = page.replace(marker, content)
    put("index.html", page.encode())

    shell = ["./"] + sorted(
        f"./{f.relative_to(DIST).as_posix()}"
        for f in DIST.rglob("*")
        if f.is_file() and f.name not in ("_headers", "404.html", "index.html") and f.relative_to(DIST).parts[0] not in ("lib", "modelli")
    )
    worker = (SOURCE / "sw.js").read_text("utf-8")
    digest = hashlib.sha256(worker.encode())
    for file in shell[1:] + ["index.html"]:
        digest.update((DIST / file).read_bytes())
    put("sw.js", worker.replace("%BUILD%", digest.hexdigest()[:12]).replace("%SHELL%", json.dumps(shell)).encode())

    files = [f for f in DIST.rglob("*") if f.is_file()]
    heavy = [str(f) for f in files if f.stat().st_size > FILE_LIMIT]
    if heavy:
        sys.exit(f"Troppo grandi per Cloudflare Pages: {heavy}")
    largest = max(files, key=lambda f: f.stat().st_size)
    print(f"Pronto in {DIST}: {len(files)} file, {sum(f.stat().st_size for f in files) / 1e6:.0f} MB; il più grande è {largest.name}, {largest.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
