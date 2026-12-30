"""Dalle pagine lette ai file finali, applicando le scelte dell'utente."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .midi import write_midi
from .mscz import write_mscz
from .musicxml import write_musicxml
from .reader import parse_chord
from .score import Score, build_score, chord_label, lyric_notes, lyrics_to_text, text_to_lyrics
from .tab import TUNINGS, make_tab, shift_octaves
from .title import find_title


NAVIGATION = ("segno", "to_coda", "jump", "coda", "fine")


@dataclass
class Choices:
    title: str | None = None  # None = come letto
    tempo: float | None = None
    parts: list[dict] = field(default_factory=list)  # nome, programma, ottava per ogni parte
    lyrics: list[dict] = field(default_factory=list)  # riga di sistema, strofa, testo
    chords: list[str | None] = field(default_factory=list)  # nomi corretti, None = togli
    navigation: dict | None = None  # battute (da 1) di segno, to_coda, jump, coda, fine; None = come letto
    tab_part: int | None = None
    tuning: str = "standard"
    capo: int = 0


def choices_from(body: dict) -> Choices:
    """Le scelte arrivate dall'interfaccia, ricondotte a valori sensati; ValueError se non si capiscono."""
    tuning, tab_part = body.get("tuning", "standard"), body.get("tab_part")
    if tuning not in TUNINGS:
        raise ValueError("accordatura sconosciuta")
    return Choices(
        title=None if body.get("title") is None else str(body["title"])[:200],
        tempo=min(400.0, max(10.0, float(body["tempo"]))) if body.get("tempo") else None,
        parts=body.get("parts", []),
        lyrics=body.get("lyrics", []),
        chords=body.get("chords", []),
        navigation={k: int(v) for k, v in body["navigation"].items() if k in NAVIGATION and v} if "navigation" in body else None,
        tab_part=None if tab_part is None else int(tab_part),
        tuning=tuning,
        capo=min(12, max(0, int(body.get("capo") or 0))),
    )


def overview(pages: list[dict]) -> dict:
    """Quello che l'interfaccia mostra appena finita la lettura."""
    return describe(build_score(pages, find_title(pages))) | {
        "pages": [{"width": p["width"], "height": p["height"]} for p in pages],
        "tunings": {key: name for key, (name, _) in TUNINGS.items()},
    }


def systems_of(score: Score) -> list[tuple[int, int]]:
    """(prima battuta, quante) di ogni sistema."""
    result: list[list[int]] = []
    for number, info in enumerate(score.info):
        if not number or info.system != score.info[number - 1].system:
            result.append([number, 0])
        result[-1][1] += 1
    return [tuple(r) for r in result]


def describe(score: Score) -> dict:
    """Riassunto per l'interfaccia: tutto quello che si può controllare o correggere."""
    lyrics = []
    # Una riga anche dove non è stato letto niente, così il testo si può sempre scrivere a mano
    for part_no in score.lyrics_parts or ([0] if score.parts else []):
        for first, count in systems_of(score):
            notes = lyric_notes(score, part_no, first, count)
            for verse in sorted({v for n in notes for v in n.lyrics} | ({1} if notes else set())):
                text = lyrics_to_text(notes, verse)
                lyrics.append({"part": part_no, "first": first, "count": count, "verse": verse, "text": text, "notes": len(notes)})
    return {
        "title": score.title,
        "tempo": score.tempo,
        "tempo_found": score.tempo_found,
        "measures": [{"box": i.box, "time": i.time} for i in score.info],
        "parts": [
            {
                "name": p.name,
                "program": p.program,
                "octave": p.transpose // 12,
                "notes": sum(len(e.notes) for m in p.measures for e in m),
                "low": min((n.midi for m in p.measures for e in m for n in e.notes), default=None),
            }
            for p in score.parts
        ],
        "chords": [
            {"measure": c.measure + 1, "beat": f"{float(c.beat) + 1:g}", "name": chord_label(c.chord, score.italian), "diagram": c.diagram}
            for c in score.chords
        ],
        "lyrics": lyrics,
        "navigation": {key: number + 1 for key, number in score.navigation.items()},
        "warnings": score.warnings,
    }


def _set_navigation(score: Score, wanted: dict[str, int]) -> None:
    """I ritorni scritti a mano; quelli che non portano da nessuna parte vengono segnalati e ignorati."""
    nav = {key: number - 1 for key, number in wanted.items()}
    if any(not 0 <= n < len(score.info) for n in nav.values()):
        score.warn(None, f"Segno e coda: le battute vanno da 1 a {len(score.info)}. Ho lasciato quelle lette")
        return
    score.navigation = nav
    if not nav:
        return
    if "jump" not in nav:
        score.warn(None, "Segno e coda: manca la battuta in cui si torna indietro (D.S. o D.C.)")
        score.navigation = {}
    elif nav.get("segno", 0) > nav["jump"]:
        score.warn(nav["jump"], "Il segno viene dopo il D.S.: controlla le battute")
        score.navigation = {}
    elif ("coda" in nav) != ("to_coda" in nav) or ("coda" in nav and nav["coda"] <= nav["to_coda"]):
        score.warn(nav["jump"], "Per la coda servono sia la battuta da cui si salta sia quella, più avanti, in cui comincia")
        score.navigation = {k: v for k, v in nav.items() if k not in ("coda", "to_coda")}


def apply_choices(pages: list[dict], choices: Choices) -> Score:
    score = build_score(pages, find_title(pages) if choices.title is None else choices.title)
    if choices.tempo:
        score.tempo, score.tempo_found = choices.tempo, True
    for part, wanted in zip(score.parts, choices.parts):
        part.name = wanted.get("name") or part.name
        part.program = int(wanted.get("program", part.program))
        part.transpose = 12 * int(wanted.get("octave", part.transpose // 12))
    for line in choices.lyrics:
        part_no = int(line.get("part", score.lyrics_part or 0))
        if not 0 <= part_no < len(score.parts):
            raise ValueError("il testo indica un pentagramma che non esiste")
        notes = lyric_notes(score, part_no, int(line["first"]), int(line["count"]))
        extra = text_to_lyrics(notes, int(line["verse"]), line["text"])
        if extra:
            score.warn(int(line["first"]), f"Testo: {extra} sillabe in più rispetto alle note")
    if choices.navigation is not None:
        _set_navigation(score, choices.navigation)
    if choices.chords:
        kept = []
        for symbol, name in zip(score.chords, choices.chords):
            if name is None:
                continue
            if name.strip() and name.strip() != chord_label(symbol.chord, score.italian):
                chord = parse_chord(name)
                if chord is None:
                    score.warn(symbol.measure, f"«{name}» non è un accordo che conosco: ho lasciato quello letto")
                else:
                    symbol.chord = chord
            kept.append(symbol)
        score.chords = kept
    for part in score.parts:
        if part.transpose:
            shift_octaves(part, part.transpose)
            swap = {("G2", -12): "G2_8vb", ("G2", 12): "G2_8va", ("F4", -12): "F4_8vb", ("F4", 12): "F4_8va",
                    ("G2_8vb", 12): "G2", ("F4_8vb", 12): "F4", ("G2_8va", -12): "G2"}  # fmt: skip
            # La chiave cambia insieme al suono, così le note restano sulle stesse righe
            part.clefs = {m: swap.get((c, part.transpose), c) for m, c in part.clefs.items()}
    if choices.tab_part is not None and 0 <= choices.tab_part < len(score.parts):
        tab = make_tab(score, choices.tab_part, choices.tuning, choices.capo)
        # Un doppio rigo resta unito: la tablatura va sotto entrambi
        after = choices.tab_part + (2 if score.parts[choices.tab_part].brace_with_next else 1)
        score.parts.insert(after, tab)
    return score


def write_all(score: Score, folder: Path, name: str = "spartito") -> dict[str, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    writers = {"mid": write_midi, "mscz": write_mscz, "musicxml": write_musicxml}
    files = {}
    for suffix, write in writers.items():
        files[suffix] = folder / f"{name}.{suffix}"
        write(score, files[suffix])
    return files
