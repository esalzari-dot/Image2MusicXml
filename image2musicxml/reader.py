"""Legge le pagine: note con homr, testo e nomi degli accordi con RapidOCR, diagrammi con OpenCV.

Il risultato è una struttura di soli dizionari e liste, con le coordinate dell'immagine
originale: si può salvare in JSON e ricostruire lo spartito senza rileggere la foto.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageOps

from .diagrams import _ink, find_diagrams, pitch_classes
from .signs import find_signs

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
PDF_DPI = 250
_lock = threading.Lock()  # i modelli non sono pensati per girare in parallelo
_ocr = None
# Chi può far lavorare i modelli in parallelo (la PWA) viene avvisato qui appena si sa dove sono i
# pentagrammi: può cominciare a leggere note e testo prima che gli vengano chiesti.
look_ahead: Callable | None = None


class UnreadableInput(Exception):
    """Un problema che l'utente può risolvere (file sbagliato, nessun pentagramma...)."""


def prepare_pages(files: list[Path], folder: Path) -> list[Path]:
    """Converte foto e PDF in una sequenza di PNG, una per pagina."""
    pages: list[Path] = []
    for file in files:
        suffix = file.suffix.lower()
        images, texts = [], []
        try:
            if suffix == ".pdf":
                import pypdfium2

                document = pypdfium2.PdfDocument(str(file))
                for page in document:
                    images.append(page.render(scale=PDF_DPI / 72).to_pil())
                    texts.append(_pdf_words(page, PDF_DPI / 72))
            elif suffix in IMAGE_SUFFIXES:
                # La foto del telefono contiene spesso la rotazione solo nei metadati
                images = [ImageOps.exif_transpose(Image.open(file))]
        except Exception as error:
            raise UnreadableInput(f"Non riesco ad aprire {file.name}: {error}") from error
        if not images:
            raise UnreadableInput(f"{file.name}: formato non supportato (usa JPG, PNG o PDF)")
        for number, image in enumerate(images):
            target = folder / f"pagina-{len(pages) + 1}.png"
            image.convert("RGB").save(target)
            if texts:
                target.with_suffix(".testo.json").write_text(json.dumps(texts[number]), "utf-8")
            pages.append(target)
    return pages


def _pdf_words(page, scale: float) -> list[list]:
    """Le parole scritte come testo nel PDF: [testo, x0, y0, x1, y1, font], in punti dell'immagine."""
    import ctypes

    from pypdfium2 import raw

    text, height = page.get_textpage(), page.get_height()
    words: list[list] = []
    name = ctypes.create_string_buffer(200)
    for i in range(text.count_chars()):
        char = chr(raw.FPDFText_GetUnicode(text, i))
        x0, y0, x1, y1 = text.get_charbox(i, loose=True)
        if char.isspace() or char == "\0" or raw.FPDFText_IsGenerated(text, i) == 1:
            words.append([])
            continue
        raw.FPDFText_GetFontInfo(text, i, name, 200, None)
        box = [x0 * scale, (height - y1) * scale, x1 * scale, (height - y0) * scale]
        font = name.value.decode("utf-8", "replace")
        last = words[-1] if words else []
        size = box[3] - box[1]
        if last and last[5] == font and abs(last[2] - box[1]) < 0.3 * size and -0.5 * size < box[0] - last[3] < 0.2 * size:
            words[-1] = [last[0] + char, min(last[1], box[0]), last[2], max(last[3], box[2]), last[4], font]
        else:
            words.append([char, *box, font])
    return [w for w in words if w]


# Font che contengono simboli musicali e non lettere; le varianti "Text" e "Chords" invece sono testo
_MUSIC_FONT = re.compile(
    r"^(?!.*(text|chord)).*(opus|maestro|petrucci|sonata|emmentaler|feta|bravura|leland|gonville|gootville|leipzig|petaluma|"
    r"november|engraver|mscore|inkpen|reprise|helsinki|norfolk|broadway|finale|sebastian|musejazz|jazz)",
    re.I,
)
# Come il font degli accordi di Sibelius scrive minore, sus, bemolle e diesis
_OPUS_CHORDS = str.maketrans({"\u2039": "m", "\u201c": "sus", "\xa8": "b", "\xa9": "#"})


def _trusted_text(path: Path) -> list[dict] | None:
    """Le parole del PDF, se viene da un programma di notazione; None = serve l'OCR.

    Una scansione può avere un testo nascosto pieno di errori: la presenza di un font musicale la esclude.
    """
    source = path.with_suffix(".testo.json")
    if not source.exists():
        return None
    found = json.loads(source.read_text("utf-8"))
    if not any(_MUSIC_FONT.search(w[5]) for w in found):
        return None
    words = []
    for number, (text, x0, y0, x1, y1, font) in enumerate(w for w in found if not _MUSIC_FONT.search(w[5])):
        if re.search("opus.*chord", font, re.I):
            text = text.translate(_OPUS_CHORDS)
        words.append(
            {"text": text, "score": 1.0, "row": number, "x0": round(x0, 1), "x1": round(x1, 1), "y": round((y0 + y1) / 2, 1), "h": round(y1 - y0, 1)}
        )
    readable = "".join(w["text"] for w in words)
    letters = len(LATIN.findall(readable))
    # Con i font senza tabella dei caratteri il testo esce come simboli a caso
    return words if letters >= 8 and letters > 0.5 * len(readable) else None


LATIN = re.compile(r"[A-Za-z\u00c0-\u024f]")


def phrases(words: list[dict]) -> list[list[dict]]:
    """Unisce le parole vicine sulla stessa riga: 'Mi' + '(sus4)', 'D.' + 'S.', 'To' + 'Coda'."""
    result: list[list[dict]] = []
    for word in sorted(words, key=lambda w: w["x0"]):
        for group in reversed(result):
            last = group[-1]
            size = max(last["h"], word["h"])
            if abs(last["y"] - word["y"]) < 0.5 * size and -0.3 * size < word["x0"] - last["x1"] < 0.6 * size:
                group.append(word)
                break
        else:
            result.append([word])
    return result


def _get_ocr():
    global _ocr
    if _ocr is None:
        import logging

        from rapidocr import RapidOCR

        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
        _ocr = RapidOCR()
    return _ocr


# --- note ---------------------------------------------------------------------------------


def _read_staves(path: Path, page: np.ndarray, gray: np.ndarray) -> list[dict]:
    from homr.main import (
        NoStaffDetectedError,
        ProcessingConfig,
        detect_staffs_in_image,
        download_weights,
    )
    from homr.staff_parsing import parse_staff_image
    from homr.staff_regions import StaffRegions
    from homr.system_repair import repair_systems
    from homr.transformer.configs import Config

    from . import faster

    faster.install()
    download_weights(False, False, False)
    options = ProcessingConfig(
        enable_debug=False,
        enable_cache=False,
        write_staff_positions=False,
        read_staff_positions=False,
        selected_staff=-1,
        transformer_use_gpu=False,
        segnet_use_gpu=False,
        coreml_encoder=False,
        title_detection=False,
    )
    try:
        rows, image, debug, _, _, to_input = detect_staffs_in_image(str(path), options)
    except NoStaffDetectedError as error:
        raise UnreadableInput(
            "Non ho trovato pentagrammi. Serve una pagina dritta, a fuoco e ben illuminata."
        ) from error
    rows = repair_systems(debug, rows)
    config = Config()
    config.use_gpu_inference = False
    regions = StaffRegions(rows)

    def point(x: float, y: float) -> list[float]:
        px, py = to_input((float(x), float(y)))
        return [round(float(px), 1), round(float(py), 1)]

    def shape(staff) -> dict:
        grid = []
        for g in staff.grid[:: max(1, len(staff.grid) // 24)] + [staff.grid[-1]]:
            line = [point(g.x, y) for y in g.y]
            grid.append([line[0][0], [p[1] for p in line]])
        return {
            "grand": bool(staff.is_grandstaff),
            "grid": grid,
            "unit": float(np.median(np.diff(np.array([g[1][:5] for g in grid]), axis=1))),
            "heads": sorted(point(*n.center) for n in staff.get_notes()),
        }

    found = [(row_no, staff, shape(staff)) for row_no, row in enumerate(rows) for staff in row.staffs]
    if look_ahead:
        look_ahead(page, gray, [staff for _, staff, _ in found], [s for *_, s in found], image, regions, debug)
    systems: list[dict] = []
    last_row = None
    for index, (row_no, staff, described) in enumerate(found):
        symbols = parse_staff_image(debug, index, staff, image, regions, config, to_input)
        if not symbols:
            continue
        tokens = []
        for s in symbols:
            at = s.image_coordinates or (None, None)
            tokens.append(
                [s.rhythm, s.pitch, s.lift, s.articulation, s.slur, s.position]
                + [None if v is None else round(float(v), 1) for v in at]
            )
        if row_no != last_row:
            systems.append({"staves": []})
            last_row = row_no
        systems[-1]["staves"].append(described | {"tokens": tokens})
    return systems


def line_y(staff: dict, x: float, line: int) -> float:
    """Altezza di una riga del pentagramma (0 = in alto, -1 = in basso) nel punto x."""
    grid = staff["grid"]
    return float(np.interp(x, [g[0] for g in grid], [g[1][line] for g in grid]))


def _staff_contrast(gray: np.ndarray, staff: dict) -> float:
    """Quanto sono scure le righe: quelle che traspaiono dal retro del foglio sono pallide."""
    values = []
    for x in np.linspace(staff["grid"][0][0], staff["grid"][-1][0], 80)[4:-4]:
        for line in range(5):
            y, half = line_y(staff, x, line), staff["unit"] / 2
            column = gray[max(0, int(y - half)) : int(y + half) + 1, int(np.clip(x, 0, gray.shape[1] - 1))]
            if len(column):
                values.append((float(column.max()) - float(column.min())) / max(1.0, float(column.max())))
    return float(np.median(values)) if values else 0.0


# --- testo --------------------------------------------------------------------------------

SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_ITALIAN = {"DO": "C", "RE": "D", "MI": "E", "FA": "F", "SOL": "G", "LA": "A", "SI": "B"}
_CHORD = re.compile(
    r"^(?P<root>[A-G])(?P<alter>[b#♭♯]?)"
    r"(?P<kind>(?:maj|min|dim|aug|sus|add|no|alt|M|m|°|º|ø|Δ|\+|-|[2-79]|1[13]|[b#♭♯](?=\d)|\(|\)|,)*)"
    r"(?:/(?P<bass>[A-G][b#♭♯]?))?$"
)


_RAISED = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉⁺⁻⁽⁾", "01234567890123456789+-()")


def parse_chord(text: str) -> dict | None:
    """'Bb' -> {'root': 'B', 'alter': -1, 'kind': '', 'bass': ''}; None se non è un accordo."""
    text = re.sub(r"^\[?\d{1,2}[.,]?\s*(?=[A-G])", "", text)  # "1.C": l'accordo è sotto un finale numerato
    text = re.sub(r"[\s。.·'`’_]", "", text).replace("♭", "b").replace("♯", "#").translate(_RAISED)
    text = re.sub(r"\(([^()]*)\)?", r"\1", text)  # "Mi(sus4)" è Misus4; l'ultima parentesi può mancare
    italian = re.match(r"^(DO|RE|MI|FA|SOL|LA|SI)(?![a-z])", text) or re.match(
        r"^(Do|Re|Mi|Fa|Sol|La|Si)(?=$|[b#m\-+0-9/]|sus|dim|aug|add|maj|min)", text
    )
    if italian:
        text = _ITALIAN[italian[1].upper()] + text[italian.end() :]
    text = re.sub(r"/(DO|RE|MI|FA|SOL|LA|SI)(?=[b#]?$)", lambda m: "/" + _ITALIAN[m[1].upper()], text, flags=re.I)
    text = re.sub(r"^([A-G][b#])[oO0](?=$|/|7)", r"\1°", text)  # il cerchietto di diminuito letto come lettera
    match = _CHORD.match(text)
    if not match:
        return None
    alter = {"b": -1, "#": 1}.get(match["alter"], 0)
    return {"root": match["root"], "alter": alter, "kind": match["kind"], "bass": match["bass"] or ""}


def _ocr_words(image: np.ndarray, x0: float = 0, y0: float = 0, scale: float = 1) -> list[dict]:
    """Parole riconosciute con la loro posizione, in coordinate della pagina."""
    # RapidOCR ricorda le opzioni della chiamata precedente: vanno passate sempre tutte
    # Niente use_cls: capovolgeva sillabe dritte ("ri-e" diventava "e-r"); una pagina capovolta non si legge comunque
    result = _get_ocr()(image, use_det=True, use_cls=False, use_rec=True, return_word_box=True)
    words = []
    if getattr(result, "boxes", None) is None or not result.word_results:
        return words
    for row, line in enumerate(result.word_results):
        for text, score, box in line or []:
            box = np.asarray(box, dtype=float) / scale + [x0, y0]
            words.append(
                {
                    "text": text,
                    "score": round(float(score), 2),
                    "row": row,
                    "x0": round(float(box[:, 0].min()), 1),
                    "x1": round(float(box[:, 0].max()), 1),
                    "y": round(float(box[:, 1].mean()), 1),
                    "h": round(float(box[:, 1].max() - box[:, 1].min()), 1),
                }
            )
    return words


def _staff_labels(image: np.ndarray, systems: list[dict], words: list[dict], ocr: bool) -> None:
    """Mette in staff["label"] il nome scritto a sinistra di ogni pentagramma: 'Soprano', 'S.', 'Clarinet in Bb'."""
    for staff in (s for row in systems for s in row["staves"]):
        unit, x0 = staff["unit"], staff["grid"][0][0]
        top, bottom = line_y(staff, x0, 0), line_y(staff, x0, -1)
        near = [
            w for w in words
            if x0 - 14 * unit < w["x0"] and w["x1"] < x0 + 0.3 * unit and top - unit < w["y"] < bottom + unit and LATIN.search(w["text"])
        ]  # fmt: skip
        near.sort(key=lambda w: (round((w["y"] - top) / (2 * unit)), w["x0"]))
        staff["label"] = " ".join(w["text"] for w in near)
        if near or not ocr:
            continue
        # Un'abbreviazione di una lettera sfugge spesso alla ricerca del testo: si guarda dove dovrebbe stare
        crop = image[int(max(0, top)) : int(bottom), int(max(0, x0 - 8 * unit)) : int(max(0, x0 - 0.9 * unit))]
        if min(crop.shape[:2]) < 6:
            continue
        crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        out = _get_ocr()(crop, use_det=False, use_cls=False, use_rec=True, return_word_box=False)
        text, score = (out.txts or [""])[0].strip(), float((out.scores or [0])[0])
        if score > 0.6 and re.fullmatch(r"(?:[A-Z][a-z]*\.? ?){1,3}", text):
            staff["label"] = text


def _chord_name(image: np.ndarray, diagram: dict, unit: float, words: list[dict]) -> tuple[dict | None, str]:
    x0, y0, x1, _ = diagram["box"]
    margin = (x1 - x0) * 0.45
    candidates = []
    for group in phrases([w for w in words if y0 - 6 * unit < w["y"] < y0]):
        text, middle = "".join(w["text"] for w in group), (group[0]["x0"] + group[-1]["x1"]) / 2
        chord = parse_chord(text)
        if chord and abs(middle - (x0 + x1) / 2) < 0.8 * (x1 - x0):
            candidates.append((matches_diagram(chord, diagram), min(w["score"] for w in group), text, chord))
    if any(good for good, *_ in candidates) or (candidates and candidates[0][1] == 1.0):
        best = max(candidates, key=lambda c: (c[0], c[1]))
        return best[3], best[2]
    # Il nome sta sopra il riquadro, più in alto se in mezzo ci sono cerchietti o un arco
    for top, bottom in ((3.2, 0.7), (3.6, 1.1), (2.9, 0.4), (4.2, 1.2)):
        a, b = int(max(0, y0 - top * unit)), int(y0 - bottom * unit)
        crop = image[a:b, int(max(0, x0 - margin)) : int(x1 + margin)]
        if crop.size == 0 or crop.shape[0] < 6:
            continue
        crop = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        out = _get_ocr()(crop, use_det=False, use_cls=False, use_rec=True, return_word_box=False)
        for text, score in zip(out.txts or [], out.scores or []):
            chord = parse_chord(text)
            if chord:
                candidates.append((matches_diagram(chord, diagram), float(score), text, chord))
    if not candidates:
        return None, ""
    best = max(candidates, key=lambda c: (c[0], c[1]))
    return best[3], best[2]


def chord_tones(chord: dict) -> set[int]:
    root = (SEMITONES[chord["root"]] + chord["alter"]) % 12
    kind = chord["kind"]
    minor = bool(re.match(r"^(m(?!aj)|min|-)", kind))
    third = 5 if "sus4" in kind or kind == "sus" else 2 if "sus2" in kind else 3 if minor or re.match("dim|°|º|ø", kind) else 4
    return {root, (root + third) % 12}


def matches_diagram(chord: dict, diagram: dict) -> bool:
    tones, sounding = chord_tones(chord), pitch_classes(diagram)
    if chord["bass"]:  # con il basso scritto a parte la fondamentale spesso si omette
        root = (SEMITONES[chord["root"]] + chord["alter"]) % 12
        bass = (SEMITONES[chord["bass"][0]] + {"b": -1, "#": 1}.get(chord["bass"][1:], 0)) % 12
        return bass in sounding and tones - {root} <= sounding
    return tones <= sounding


def _read_text(
    image: np.ndarray, gray: np.ndarray, systems: list[dict], written: list[dict] | None
) -> tuple[list[dict], list[dict], float | None]:
    unit = float(np.median([s["unit"] for row in systems for s in row["staves"]]))
    words = _page_words(image, systems) if written is None else written
    _staff_labels(image, systems, words, written is None)

    chords = []
    for diagram in find_diagrams(gray, unit):
        chord, text = _chord_name(image, diagram, unit, words)
        x0, y0, x1, _ = diagram["box"]
        strings = [s for s, _ in diagram["dots"]]
        # Una corda si preme in un punto solo: più pallini su molte corde sono ombra, non un diagramma
        dark = len(strings) - len(set(strings)) > 2
        chords.append({"chord": chord, "text": text, "x": (x0 + x1) / 2, "y": y0, "diagram": None if dark else diagram, "unsure": dark})

    names: list[tuple[dict, list[dict]]] = []
    # Nomi di accordi senza diagramma: parole isolate sopra un sistema
    tops = [row["staves"][0] for row in systems]
    for group in phrases(words):
        joined = "".join(w["text"] for w in group)
        if re.match(r"D\.?[SC]\.?(al.*)?$", joined):
            continue  # Dal Segno e Da Capo, non un Re
        if len(group) > 1 and parse_chord(joined):
            pieces = [{**group[0], "text": joined, "x1": group[-1]["x1"], "score": min(w["score"] for w in group)}]
        else:
            pieces = group
        names += [(piece, group) for piece in pieces]
    for word, group in names:
        chord = parse_chord(word["text"])
        x = (word["x0"] + word["x1"]) / 2
        above = [(line_y(t, x, 0) - word["y"]) / t["unit"] for t in tops]
        if not chord or word["score"] < 0.7 or not any(1 < a < 11 for a in above):
            continue
        same_row = [w for w in words if abs(w["y"] - word["y"]) < unit and not any(w is g for g in group)]
        in_lyrics = any(re.search(r"[a-zàèéìòù]{3}", w["text"]) and not parse_chord(w["text"]) for w in same_row)
        # Un pezzo del nome già letto sopra il diagramma, come la B di «Bb°/Ab», non è un altro accordo
        near = any(abs(c["x"] - x) < (4.5 if c["diagram"] else 3) * unit and abs(c["y"] - word["y"]) < 7 * unit for c in chords)
        if not near and not in_lyrics:
            chords.append({"chord": chord, "text": word["text"], "x": x, "y": word["y"], "diagram": None})
    first = systems[0]["staves"][0]
    tempo = _tempo(words, first)
    if tempo is None and written is None:
        # Indicazione piccola: si riguarda più da vicino l'angolo sopra il primo pentagramma
        x0, y1 = int(first["grid"][0][0]), int(min(g[1][0] for g in first["grid"]) + unit)
        y0 = int(max(0, y1 - 11 * unit))
        corner = image[y0:y1, x0 : x0 + int(45 * unit)]
        if corner.size:
            corner = cv2.resize(corner, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            tempo = _tempo(_ocr_words(corner, x0, y0, 2), first)
    if written is None:
        # Per ultimo: le sillabe ritrovate non devono poter diventare accordi
        words = _complete_lyrics(image, gray, systems, words)
    return words, chords, tempo


def _cuts(height: int, staves: list[dict]) -> list[tuple[int, int]]:
    """Strisce di pagina tagliate a metà dei pentagrammi: così il testo resta grande anche su pagine fitte."""
    cuts = [0]
    for staff in staves:
        middle = int(np.mean([np.mean(g[1]) for g in staff["grid"]]))
        if middle - cuts[-1] > 6 * staff["unit"]:
            cuts.append(middle)
    cuts.append(height)
    return list(zip(cuts, cuts[1:]))


def _strip(image: np.ndarray, unit: float, a: int, b: int) -> tuple[np.ndarray, int, float]:
    """L'immagine di una striscia: (immagine, riga da cui parte, ingrandimento)."""
    # Una pagina curva può spingere il testo oltre il taglio: un po' di margine su entrambi i lati
    margin = int(2 * unit)
    top, bottom = max(0, a - margin), min(image.shape[0], b + margin)
    strip = image[top:bottom]
    # Ingrandire serve solo se la foto è piccola; su testo già nitido peggiora la lettura
    scale = min(2.0, 14 / unit, 2000 / max(strip.shape[:2]))
    if unit < 9 and scale > 1.05:
        return cv2.resize(strip, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC), top, scale
    return strip, top, 1.0


def _page_words(image: np.ndarray, systems: list[dict]) -> list[dict]:
    """OCR di tutta la pagina, una striscia alla volta."""
    staves = [s for row in systems for s in row["staves"]]
    words = []
    for number, (a, b) in enumerate(_cuts(image.shape[0], staves)):
        strip, top, scale = _strip(image, staves[0]["unit"], a, b)
        for word in _ocr_words(strip, 0, top, scale):
            if a <= word["y"] < b:
                word["row"] += 1000 * number
                words.append(word)
    return words


# L'OCR legge quasi sempre come zero una «O» da sola, perché non ha lettere vicine con cui confrontarla
_LONE_O = re.compile(r"^[0Oo○〇。](?=[h,.!?]*$)")


def _marks(ink: np.ndarray, staff: dict, row: float) -> list[list[float]]:
    """I segni scritti su una riga di testo, [x0, y0, x1, y1]; row è la distanza dal pentagramma in spazi."""
    unit, grid = staff["unit"], staff["grid"]
    left, right = int(max(0, grid[0][0])), int(min(ink.shape[1], grid[-1][0] + 2 * unit))
    middle = [line_y(staff, x, -1) + row * unit for x in (left, right)] + [g[1][-1] + row * unit for g in grid]
    top, bottom = int(max(0, min(middle) - 2 * unit)), int(min(ink.shape[0], max(middle) + 2 * unit))
    if right <= left or bottom <= top:
        return []
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink[top:bottom, left:right], connectivity=8)
    marks = []
    for x, y, w, h, _ in stats[1:]:
        x0, y0 = float(left + x), float(top + y)
        off = (y0 + h / 2 - line_y(staff, x0 + w / 2, -1)) / unit - row
        if 0.6 * unit < h < 2.6 * unit and w < 6 * unit and abs(off) < 0.8:
            marks.append([x0, y0, x0 + float(w), y0 + float(h)])
    return sorted(marks)


def _lyric_rows(staves: list[dict], words: list[dict]) -> list[tuple[dict, float, list[dict]]]:
    """Le righe di testo cantato della pagina: pentagramma, distanza in spazi e parole."""
    sure, unsure = [], []
    for staff, following in zip(staves, staves[1:] + [None]):
        near = []
        for word in words:
            x = (word["x0"] + word["x1"]) / 2
            if not staff["grid"][0][0] <= x <= staff["grid"][-1][0] + 2 * staff["unit"]:
                continue
            below = (word["y"] - line_y(staff, x, -1)) / staff["unit"]
            limit = (line_y(following, x, 0) - line_y(staff, x, -1)) / staff["unit"] if following else 12
            if 1.2 < below < min(limit - 1, 12):
                near.append((below, word))
        lines: list[list] = []
        for item in sorted(near, key=lambda p: p[0]):
            if not lines or item[0] - float(np.mean([p[0] for p in lines[-1]])) > 1.6:
                lines.append([])
            lines[-1].append(item)
        for line in lines:
            # Solo dove si riconosce già del testo: una riga di accordi o di diteggiature non lo è
            sung = [b for b, w in line if len(LATIN.findall(w["text"])) >= 2 and not parse_chord(w["text"])]
            row = (staff, float(np.median(sung or [b for b, _ in line])), [w for _, w in line])
            if len(sung) >= 3:
                sure.append(row)
            elif sung or any(_LONE_O.match(w["text"]) for _, w in line):
                unsure.append(row)
    if not sure:  # pagina con poco testo: bastano due parole
        sure = [r for r in unsure if sum(len(LATIN.findall(w["text"])) >= 2 and not parse_chord(w["text"]) for w in r[2]) >= 2]
    # Con poche parole la riga vale solo se sta alla distanza delle altre della pagina
    known = [r for _, r, _ in sure]
    for staff, row, line in unsure:
        if any(line is other for _, _, other in sure):
            continue
        usual = min(known, key=lambda r: abs(r - row), default=None)
        if usual is not None and abs(usual - row) < 1:
            sure.append((staff, usual, line))
    return sure


def _complete_lyrics(image: np.ndarray, gray: np.ndarray, systems: list[dict], words: list[dict]) -> list[dict]:
    """Corregge gli zeri che sono «O» e rilegge da vicino le sillabe isolate che l'OCR ha saltato."""
    staves = [s for row in systems for s in row["staves"]]
    ink = (_ink(gray) > 0.35).astype(np.uint8)
    rows = [(staff, row, line, _marks(ink, staff, row)) for staff, row, line in _lyric_rows(staves, words)]
    heights = [(m[3] - m[1]) / staff["unit"] for staff, _, _, marks in rows for m in marks]
    if not heights:
        return words
    small = float(np.percentile(heights, 30))  # altezza delle lettere come a, e, n

    def letter(text: str, height: float) -> str:
        return _LONE_O.sub("O" if height > 1.17 * small else "o", text)

    usual = float(np.median([w["h"] / staff["unit"] for staff, _, line, _ in rows for w in line]))
    fixed, added, replaced = {}, [], set()
    for staff, row, line, marks in rows:
        unit = staff["unit"]
        doubtful = []
        for word in line:
            inside = [m for m in marks if word["x0"] - 0.3 * unit < (m[0] + m[2]) / 2 < word["x1"] + 0.3 * unit]
            # Il segno deve stare sulla riga: una semibreve sotto il pentagramma somiglia a uno zero
            off = abs((word["y"] - line_y(staff, word["x0"], -1)) / unit - row)
            if inside and off < 1 and _LONE_O.match(word["text"]) and _is_ring(ink, inside[0]):
                fixed[id(word)] = {**word, "text": letter(word["text"], (inside[0][3] - inside[0][1]) / unit)}
            elif len(inside) == 1 and _is_ring(ink, inside[0]) and len(word["text"]) > 1 and word["h"] > 1.5 * usual * unit:
                doubtful.append(word)  # più lettere in un segno solo: l'OCR ci ha unito la nota che sta sopra
        groups: list[list[float]] = []
        for m in marks:
            if groups and m[0] - groups[-1][2] < 0.6 * unit:
                last = groups[-1]
                groups[-1] = [last[0], min(last[1], m[1]), max(last[2], m[2]), max(last[3], m[3])]
            else:
                groups.append(list(m))
        for x0, y0, x1, y1 in groups:
            over = [w for w in line if w["x0"] - 0.3 * unit < x1 and x0 < w["x1"] + 0.3 * unit]
            taken = any(not any(w is d for d in doubtful) for w in over)
            sung = any(x0 - 2.5 * unit < x < x1 + 2.5 * unit for x, _ in staff["heads"])
            if taken or not sung or x1 - x0 > 8 * unit:
                continue
            pad = 0.4 * unit
            crop = image[int(max(0, y0 - pad)) : int(y1 + pad) + 1, int(max(0, x0 - pad)) : int(x1 + pad) + 1]
            out = _get_ocr()(crop, use_det=False, use_cls=False, use_rec=True, return_word_box=False)
            text, score = (out.txts or [""])[0].strip(), float((out.scores or [0])[0])
            # Su un anello da solo l'OCR è spesso incerto, ma la forma basta
            if _is_ring(ink, [x0, y0, x1, y1]) and (_LONE_O.match(text) or score < 0.8 or not LATIN.match(text)):
                text, score = letter("O", (y1 - y0) / unit), max(score, 0.5)
            if score < 0.5 or not LATIN.match(text):
                continue
            replaced |= {id(w) for w in over}
            added.append(
                {"text": text, "score": round(score, 2), "row": line[0]["row"], "x0": round(x0, 1), "x1": round(x1, 1), "y": round((y0 + y1) / 2, 1), "h": round(y1 - y0, 1)}
            )
    return [fixed.get(id(w), w) for w in words if id(w) not in replaced] + added


def _is_ring(ink: np.ndarray, mark: list[float]) -> bool:
    """Un anello tondo e aperto come la O; la testa di una nota è schiacciata, la e e la a hanno un foro piccolo."""
    x0, y0, x1, y1 = (int(v) for v in mark)
    width, height = x1 - x0, y1 - y0
    if not 0.65 * height < width < 1.25 * height:
        return False
    contours, tree = cv2.findContours(ink[y0:y1, x0:x1], cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = [cv2.contourArea(c) for c, links in zip(contours, tree[0] if tree is not None else []) if links[3] >= 0]
    return max(holes, default=0) > 0.24 * width * height


def _tempo(words: list[dict], first_staff: dict) -> float | None:
    """'♩ = 68' in cima alla pagina, anche se l'OCR lo ha letto in più pezzi."""
    unit = first_staff["unit"]
    limit = min(g[1][0] for g in first_staff["grid"]) + 2 * unit
    top = sorted((w for w in words if w["y"] < limit), key=lambda w: w["x0"])
    for sign in (w for w in top if re.search("[=＝]", w["text"])):
        row = [w for w in top if abs(w["y"] - sign["y"]) < 1.2 * unit and sign["x0"] <= w["x0"] < sign["x1"] + 5 * unit]
        match = re.search(r"[=＝]\s*(?:ca?\.?\s*)?(\d{2,3})\b", " ".join(w["text"] for w in row))
        if match and 20 <= int(match[1]) <= 300:
            return float(match[1])
    return None


def read_page(path: Path) -> dict:
    """Tutto quello che si legge su una pagina."""
    with _lock:
        image = cv2.imread(str(path))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        systems = _read_staves(path, image, gray)
        for row in systems:
            for staff in row["staves"]:
                staff["contrast"] = round(_staff_contrast(gray, staff), 3)
        words, chords, tempo = _read_text(image, gray, systems, _trusted_text(path))
        tops = [row["staves"][0] for row in systems]
        bands = [
            (int(min(g[1][0] for g in t["grid"]) - 13 * t["unit"]), int(max(g[1][0] for g in t["grid"]) + t["unit"])) for t in tops
        ]
        signs = find_signs(_ink(gray), bands, float(np.median([t["unit"] for t in tops])))
    return {
        "width": image.shape[1],
        "height": image.shape[0],
        "systems": systems,
        "words": words,
        "chords": chords,
        "tempo": tempo,
        "signs": signs,
    }


def read_pages(paths: list[Path], progress: Callable[[int, int], None] = lambda done, total: None) -> list[dict]:
    pages = []
    for i, path in enumerate(paths):
        progress(i, len(paths))
        pages.append(read_page(path))
    progress(len(paths), len(paths))
    return pages
