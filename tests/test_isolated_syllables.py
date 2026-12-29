"""Sillabe isolate lette dall'immagine: un rigo disegnato qui, con i modelli di RapidOCR inclusi nel pacchetto."""

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from image2musicxml import reader

UNIT = 14
SUNG = [("O", 150), ("can", 330), ("to", 470), ("O", 640), ("O", 800), ("la", 960), ("sera", 1100), ("O", 1300)]


def sheet(kind, texts=SUNG, below=2.4):
    """Un sistema con le sillabe date, note vuote sotto il rigo e un accordo sopra."""
    image = Image.new("RGB", (1500, 370), "white")
    pen = ImageDraw.Draw(image)
    lyric, chord = ImageFont.load_default(32), ImageFont.load_default(34)
    systems = []
    for top in (150,):
        lines = [top + UNIT * i for i in range(5)]
        for y in lines:
            pen.line([(60, y), (1440, y)], fill="black", width=2)
        pen.text((150, top - 60), "Am", font=chord, fill="black", anchor="mm")
        heads = []
        for text, x in texts:
            pen.ellipse([x - 10, lines[-1] - 7, x + 10, lines[-1] + 7], outline="black", width=3)
            pen.text((x, lines[-1] + below * UNIT), text, font=lyric, fill="black", anchor="mm")
            heads.append([float(x), float(lines[-1])])
        grid = [[60.0, [float(y) for y in lines]], [1440.0, [float(y) for y in lines]]]
        systems.append({"staves": [{"grand": False, "grid": grid, "unit": float(UNIT), "heads": heads, "tokens": []}]})
    pixels = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    if kind == "foto":
        light = np.linspace(0.7, 1, pixels.shape[1])[None, :, None]
        noise = np.random.default_rng(0).normal(0, 4, pixels.shape)
        pixels = np.clip(cv2.GaussianBlur(pixels, (0, 0), 1.2) * light + noise, 0, 255).astype(np.uint8)
    return pixels, systems


def read(monkeypatch, kind, *args):
    """Le sillabe lette, quelle dell'OCR da solo, e se gli accordi sono rimasti gli stessi."""
    image, systems = sheet(kind, *args)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found = reader._page_words(image, systems)
    monkeypatch.setattr(reader, "_page_words", lambda *_: found)
    words, chords, _ = reader._read_text(image, gray, systems, None)
    monkeypatch.setattr(reader, "_complete_lyrics", lambda image, gray, systems, words: words)
    plain, plain_chords, _ = reader._read_text(image, gray, systems, None)
    bottom = systems[0]["staves"][0]["grid"][0][1][-1]

    def sung(words):
        return "".join(w["text"] for w in sorted(words, key=lambda w: w["x0"]) if 1.2 < (w["y"] - bottom) / UNIT < 4)

    assert chords == plain_chords
    return sung(words), sung(plain), [c["text"] for c in chords]


@pytest.mark.parametrize("kind", ["scansione", "foto"])
def test_isolated_o_is_read(monkeypatch, kind):
    text, plain, chords = read(monkeypatch, kind)
    assert plain.count("O") < 4  # l'OCR da solo ne perde: è il difetto da correggere
    assert text == "OcantoOOlaseraO"
    if kind == "scansione":  # sulla foto finta l'OCR perde «Am» già da solo; read() controlla che nulla cambi
        assert chords == ["Am"]


def test_small_o_stays_small(monkeypatch):
    text, _, _ = read(monkeypatch, "scansione", [(t.lower() if x == 640 else t, x) for t, x in SUNG])
    assert text == "OcantooOlaseraO"


def test_row_of_zeros_is_not_text(monkeypatch):
    """Le corde a vuoto (0) sotto un pentagramma senza parole restano numeri."""
    text, plain, _ = read(monkeypatch, "scansione", [("0", x) for _, x in SUNG])
    assert text == plain
