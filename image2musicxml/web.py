"""Interfaccia web locale: carica, controlla, correggi, scarica."""

from __future__ import annotations

import json
import re
import shutil
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file

from .convert import Choices, apply_choices, describe, write_all
from .reader import IMAGE_SUFFIXES, UnreadableInput, prepare_pages, read_pages
from .score import build_score
from .tab import TUNINGS

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 200 * 1024 * 1024
DOWNLOADS = {"mid": "audio/midi", "mscz": "application/x-musescore", "musicxml": "application/vnd.recordare.musicxml+xml"}


def create_app(folder: Path) -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD
    app.json.sort_keys = False  # l'ordine delle accordature conta: la prima è quella proposta
    folder.mkdir(parents=True, exist_ok=True)
    states: dict[str, dict] = {}

    def job_folder(job: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{32}", job) or not (folder / job).is_dir():
            abort(404)
        return folder / job

    def pages_of(job: str) -> list[dict]:
        raw = job_folder(job) / "lettura.json"
        if not raw.exists():
            abort(409)
        return json.loads(raw.read_text("utf-8"))

    def work(job: str, files: list[Path]) -> None:
        state, target = states[job], folder / job
        try:
            pages = prepare_pages(files, target)
            state.update(status="lettura", total=len(pages))
            data = read_pages(pages, lambda done, total: state.update(done=done, total=total))
            (target / "lettura.json").write_text(json.dumps(data), "utf-8")
            state["status"] = "pronto"
        except UnreadableInput as error:
            state.update(status="errore", message=str(error))
        except Exception as error:
            traceback.print_exc()
            state.update(status="errore", message=f"Errore imprevisto durante la lettura: {error}")

    @app.get("/")
    def index():
        return send_file(STATIC / "index.html")

    @app.post("/api/lavori")
    def upload():
        received = [f for f in request.files.getlist("files") if f.filename]
        if not received:
            return jsonify(message="Scegli almeno un file"), 400
        job = uuid.uuid4().hex
        target = folder / job
        target.mkdir()
        files = []
        for i, item in enumerate(received):
            suffix = Path(item.filename).suffix.lower()
            if suffix not in IMAGE_SUFFIXES | {".pdf"}:
                shutil.rmtree(target)
                return jsonify(message=f"{item.filename}: formato non supportato. Usa JPG, PNG o PDF."), 400
            files.append(target / f"originale-{i + 1}{suffix}")
            item.save(files[-1])
        states[job] = {"status": "preparazione", "done": 0, "total": 0, "message": ""}
        threading.Thread(target=work, args=(job, files), daemon=True).start()
        return jsonify(id=job)

    @app.get("/api/lavori/<job>")
    def status(job: str):
        target = job_folder(job)
        if job in states:
            return jsonify(states[job])
        return jsonify(status="pronto" if (target / "lettura.json").exists() else "errore", message="Lettura interrotta: ricarica i file")

    @app.get("/api/lavori/<job>/spartito")
    def score(job: str):
        pages = pages_of(job)
        summary = describe(build_score(pages))
        summary["pages"] = [{"width": p["width"], "height": p["height"]} for p in pages]
        summary["tunings"] = {key: name for key, (name, _) in TUNINGS.items()}
        return jsonify(summary)

    @app.post("/api/lavori/<job>/genera")
    def generate(job: str):
        pages, target = pages_of(job), job_folder(job)
        body = request.get_json(force=True)
        tab_part = body.get("tab_part")
        tuning = body.get("tuning", "standard")
        if tuning not in TUNINGS:
            return jsonify(message="Accordatura sconosciuta"), 400
        try:
            choices = Choices(
                title=str(body.get("title", ""))[:200],
                tempo=min(400.0, max(10.0, float(body["tempo"]))) if body.get("tempo") else None,
                parts=body.get("parts", []),
                lyrics=body.get("lyrics", []),
                chords=body.get("chords", []),
                tab_part=None if tab_part is None else int(tab_part),
                tuning=tuning,
                capo=min(12, max(0, int(body.get("capo") or 0))),
            )
            result = apply_choices(pages, choices)
        except (KeyError, TypeError, ValueError) as error:
            return jsonify(message=f"Una delle scelte non è valida: {error}"), 400
        write_all(result, target / "risultato")
        return jsonify(warnings=result.warnings, preview=render(target / "risultato" / "spartito.musicxml"))

    @app.get("/api/lavori/<job>/pagina/<int:number>")
    def page(job: str, number: int):
        path = job_folder(job) / f"pagina-{number}.png"
        return send_file(path) if path.exists() else abort(404)

    @app.get("/api/lavori/<job>/scarica/<kind>")
    def download(job: str, kind: str):
        path = job_folder(job) / "risultato" / f"spartito.{kind}"
        if kind not in DOWNLOADS or not path.exists():
            abort(404)
        name = re.sub(r"[^\w\- ]", "", request.args.get("nome", "")).strip() or "spartito"
        return send_file(path, mimetype=DOWNLOADS[kind], as_attachment=True, download_name=f"{name}.{kind}")

    return app


# Verovio disegna solo nel primo thread che lo usa, mentre Flask ne apre uno per richiesta
_drawer = ThreadPoolExecutor(max_workers=1)


def render(musicxml: Path) -> list[str]:
    """Anteprima dello spartito in SVG, una stringa per pagina."""
    return _drawer.submit(_render, musicxml.read_text("utf-8")).result()


def _render(musicxml: str) -> list[str]:
    import verovio

    verovio.enableLog(verovio.LOG_OFF)
    toolkit = verovio.toolkit()
    toolkit.setOptions(
        {
            "scale": 38, "pageWidth": 2300, "pageHeight": 3200, "adjustPageHeight": True, "breaks": "line",
            "header": "none", "footer": "none", "svgViewBox": True,
        }  # fmt: skip
    )
    toolkit.loadData(musicxml)
    return [toolkit.renderToSVG(i + 1) for i in range(toolkit.getPageCount())]
