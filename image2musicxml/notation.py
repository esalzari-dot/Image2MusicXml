"""Cose comuni ai due formati di notazione (MuseScore e MusicXML)."""

from __future__ import annotations

from fractions import Fraction as F

from .score import Event, Part, Score

TYPES = {
    F(8): "breve", F(4): "whole", F(2): "half", F(1): "quarter", F(1, 2): "eighth", F(1, 4): "16th",
    F(1, 8): "32nd", F(1, 16): "64th", F(1, 32): "128th",
}  # fmt: skip


def tuplet_groups(events: list[Event]) -> dict[int, tuple[bool, bool, F]]:
    """Per ogni nota di un gruppo irregolare: (apre, chiude, valore di riferimento)."""
    result: dict[int, tuple[bool, bool, F]] = {}
    group: list[Event] = []
    for event in events:
        if event.grace or event.actual == 1:
            continue
        group.append(event)
        total = sum((e.dur for e in group), F(0))
        if total.denominator & (total.denominator - 1):
            continue
        base = total / event.normal
        for i, e in enumerate(group):
            result[id(e)] = (i == 0, i == len(group) - 1, base)
        group = []
    return result


def voices(events: list[Event]) -> list[list[Event]]:
    numbers = sorted({e.voice for e in events})
    return [sorted([e for e in events if e.voice == v], key=lambda e: (e.onset, not e.grace)) for v in numbers][:4]


def ties(score: Score, part: Part) -> dict[int, tuple[str, int, F, int]]:
    """Legature di valore già abbinate: id(nota) -> estremi (battuta, inizio, voce) dell'altra nota."""
    result: dict[int, dict] = {}
    waiting: dict[int, tuple[int, F, int, object]] = {}
    for m, events in enumerate(part.measures):
        for event in sorted(events, key=lambda e: (e.onset, e.voice)):
            for note in event.notes:
                here = (m, event.onset, event.voice)
                if note.tie_stop and note.midi in waiting:
                    before, other = waiting.pop(note.midi)
                    result.setdefault(id(other), {})["next"] = here
                    result.setdefault(id(note), {})["prev"] = before
                if note.tie_start:
                    waiting[note.midi] = (here, note)
    return result


def chord_kind(kind: str) -> str:
    """Il 'kind' di MusicXML; il testo stampato resta comunque quello originale."""
    plain = kind.replace("min", "m").replace("-", "m").replace("(", "").replace(")", "").replace("Δ", "maj7").replace("M7", "maj7")
    return {
        "": "major", "m": "minor", "7": "dominant", "maj7": "major-seventh", "m7": "minor-seventh",
        "dim": "diminished", "°": "diminished", "dim7": "diminished-seventh", "°7": "diminished-seventh",
        "ø": "half-diminished", "m7b5": "half-diminished", "aug": "augmented", "+": "augmented",
        "sus4": "suspended-fourth", "sus": "suspended-fourth", "sus2": "suspended-second", "6": "major-sixth",
        "m6": "minor-sixth", "9": "dominant-ninth", "maj9": "major-ninth", "m9": "minor-ninth",
        "11": "dominant-11th", "13": "dominant-13th", "5": "power", "mmaj7": "major-minor",
    }.get(plain, "other")  # fmt: skip
