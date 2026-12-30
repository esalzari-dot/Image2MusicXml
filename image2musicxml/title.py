"""Il titolo del brano, cercato fra le parole scritte sopra il primo pentagramma."""

from __future__ import annotations

import re

from .reader import LATIN, parse_chord

# Righe che possono essere scritte in grande ma non sono il titolo: autori, diritti, andamento
_CREDITS = re.compile(
    r"\b(music|words|lyrics|text|arranged|arrangement|composed|written|transcribed) (and \w+ )?(by|di)\b"
    r"|^(musica|testo|parole|armonizzazione|arrangiamento|trascrizione|elaborazione)( e \w+)?( ?:| di\b| d[ae]\b)"
    r"|\b(arr|trascr)\.|©|\(c\)|copyright|all rights|tutti i diritti|www\.|https?:|\.(com|org|net|it)\b",
    re.I,
)
_PACE = re.compile(
    r"^(grave|largo|larghetto|lento|adagio|adagietto|andante|andantino|moderato|allegretto|allegro|vivace|presto|prestissimo|"
    r"slowly|moderately|intro|strofa|ritornello|verse|chorus|voce|voice|pianoforte|piano|chitarra|guitar|soprano|coro)"
    r"( (ma|con|e|non|molto|poco|assai|mosso|maestoso|cantabile|moderato|troppo|tanto|brio|moto|espressivo)\b.*)?[.:]?$",
    re.I,
)


def _lines(words: list[dict]) -> list[list[dict]]:
    """Le parole della stessa riga e della stessa grandezza, anche se la pagina è un po' storta."""
    lines: list[list[dict]] = []
    for word in sorted(words, key=lambda w: w["x0"]):
        for line in lines:
            last = line[-1]
            small, large = sorted((last["h"], word["h"]))
            if small > 0.65 * large and abs(last["y"] - word["y"]) < 0.4 * large and word["x0"] - last["x1"] < 1.5 * large:
                line.append(word)
                break
        else:
            lines.append([word])
    return lines


def find_title(pages: list[dict]) -> str:
    """La scritta più grande in cima alla prima pagina; stringa vuota se nessuna sembra un titolo."""
    if not pages or not pages[0]["systems"]:
        return ""
    page = pages[0]
    first = page["systems"][0]["staves"][0]
    unit, top = first["unit"], min(g[1][0] for g in first["grid"])
    found = []
    for line in _lines([w for w in page["words"] if w["y"] < top - unit and w["score"] >= 0.6]):
        text = re.sub(r"\s+", " ", " ".join(w["text"] for w in line)).strip(" -–—_|•*")
        size = sorted(w["h"] for w in line)[len(line) // 2]
        # Il titolo è più grande di accordi, autori e testo, che stanno sotto i 3 spazi del pentagramma
        if size < 3.2 * unit or len(LATIN.findall(text)) < 2 or parse_chord(text) or "=" in text:
            continue
        if _CREDITS.search(text) or _PACE.match(text):
            continue
        y = sum(w["y"] for w in line) / len(line)
        found.append({"text": text, "size": size, "y": y, "x0": line[0]["x0"], "x1": line[-1]["x1"]})
    if not found:
        return ""
    best = max(found, key=lambda f: f["size"])
    # Un titolo lungo può andare a capo: si uniscono le righe vicine della stessa grandezza
    title = [best]
    for line in sorted(found, key=lambda f: abs(f["y"] - best["y"])):
        close = any(0.5 * best["size"] < abs(line["y"] - t["y"]) < 1.6 * best["size"] for t in title)
        if line is not best and close and line["size"] > 0.85 * best["size"] and line["x0"] < best["x1"] and best["x0"] < line["x1"]:
            title.append(line)
    return " ".join(t["text"] for t in sorted(title, key=lambda t: t["y"]))[:200]
