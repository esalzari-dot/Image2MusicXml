"""Diteggiatura: sceglie corda e tasto per ogni nota."""

from __future__ import annotations

import copy
import itertools
from fractions import Fraction as F

from .score import ChordSymbol, Part, Score

TUNINGS = {
    "standard": ("Standard (Mi La Re Sol Si Mi)", (40, 45, 50, 55, 59, 64)),
    "drop-d": ("Drop D (Re La Re Sol Si Mi)", (38, 45, 50, 55, 59, 64)),
    "dadgad": ("DADGAD", (38, 45, 50, 55, 57, 62)),
    "open-g": ("Open G (Re Sol Re Sol Si Re)", (38, 43, 50, 55, 59, 62)),
    "mezzo-tono-sotto": ("Mezzo tono sotto", (39, 44, 49, 54, 58, 63)),
    "basso": ("Basso 4 corde (Mi La Re Sol)", (28, 33, 38, 43)),
}
MAX_FRET = 19
BEAM = 80


def _options(pitches: list[int], tuning: tuple[int, ...]) -> list[tuple[tuple[int, int], ...]]:
    """Tutti i modi di suonare insieme queste note: una corda diversa per ciascuna, mano raggiungibile."""
    places = [[(s, p - open_) for s, open_ in enumerate(tuning) if 0 <= p - open_ <= MAX_FRET] for p in pitches]
    found = []
    for choice in itertools.product(*places):
        if len({s for s, _ in choice}) < len(choice):
            continue
        fretted = [f for _, f in choice if f]
        if fretted and max(fretted) - min(fretted) > 4:
            continue
        found.append(choice)
    return found


def _chord_shape(chord: ChordSymbol | None) -> dict[int, int]:
    if chord is None or not chord.diagram:
        return {}
    offset = chord.diagram.get("first_fret", 1) - 1
    shape = {s: 0 for s in chord.diagram["open"]}
    shape.update({s: f + offset for s, f in chord.diagram["dots"]})
    barre = chord.diagram.get("barre")
    if barre:
        for s in range(barre[0], barre[1] + 1):
            shape[s] = max(shape.get(s, 0), barre[2] + offset)
    return shape


def finger(score: Score, part: Part, capo: int = 0) -> list[int]:
    """Riempie string/fret delle note di part. Restituisce le battute con note non suonabili."""
    tuning = tuple(t + capo for t in part.tuning)
    steps = []  # (inizio assoluto, note, durate)
    start = F(0)
    problems = []
    for number, events in enumerate(part.measures):
        chords = [c for c in score.chords if c.measure <= number]
        for onset, group in itertools.groupby(sorted(events, key=lambda e: (e.onset, not e.grace)), lambda e: (e.onset, not e.grace)):
            notes = [(n, e.dur) for e in group for n in e.notes]
            if not notes:
                continue
            active = [c for c in chords if (c.measure, c.beat) <= (number, onset[0])]
            shape = _chord_shape(active[-1]) if active else {}
            steps.append((start + onset[0], number, sorted(notes, key=lambda p: p[0].midi), shape))
        start += score.info[number].length

    # Ricerca a fascio: stato = (costo, posizione della mano, corde ancora occupate, scelte)
    states: list[tuple[float, float, dict, tuple]] = [(0.0, 1.0, {}, ())]
    for at, number, notes, shape in steps:
        playable = [(n, d) for n, d in notes if any(0 <= n.midi - o <= MAX_FRET for o in tuning)]
        options = _options([n.midi for n, _ in playable], tuning)
        while not options and len(playable) > 1:
            playable = playable[:-1]
            options = _options([n.midi for n, _ in playable], tuning)
        if len(playable) < len(notes):
            problems.append(number)
        for n, _ in notes:
            n.string = n.fret = None
        if not playable:
            states = [(c, h, held, chosen + ((),)) for c, h, held, chosen in states]
            continue
        following = []
        for cost, hand, held, chosen in states:
            held = {s: v for s, v in held.items() if v[0] > at}
            for option in options:
                price = 0.0
                busy = dict(held)
                fretted = [f for _, f in option if f]
                for (note, dur), (s, f) in zip(playable, option):
                    if s in held:
                        end, fret = held[s]
                        # Interrompere una nota che deve continuare è peggio che spostare la mano
                        price += 0 if note.tie_stop and fret == f else 6
                    if note.tie_stop:
                        previous = held.get(s) or (None, None)
                        last = chosen[-1] if chosen else ()
                        price += 0 if previous[1] == f or (s, f) in last else 5
                    if shape:
                        price += -1.5 if shape.get(s) == f else 0.3
                    price += 0.12 * f
                    busy[s] = (at + dur, f)
                position = hand
                if fretted:
                    low, high = min(fretted), max(fretted)
                    position = min(max(hand, high - 3), low)
                    price += 1.0 * abs(position - hand) + 0.4 * (high - low)
                    still = [f for e, f in held.values() if f]
                    if still and max(still + [high]) - min(still + [low]) > 4:
                        price += 5
                following.append((cost + price, position, busy, chosen + (option,)))
        following.sort(key=lambda s: s[0])
        # Tiene stati davvero diversi, non ottanta varianti del passato
        states, seen = [], set()
        for state in following:
            key = (state[1], tuple(sorted((s, v[1], v[0]) for s, v in state[2].items())))
            if key not in seen:
                seen.add(key)
                states.append(state)
            if len(states) >= BEAM:
                break
    best = min(states, key=lambda s: s[0])[3]
    for (_, _, notes, _), option in zip(steps, best):
        placed = [n for n, _ in notes if any(0 <= n.midi - o <= MAX_FRET for o in tuning)]
        for note, (s, f) in zip(placed, option):
            note.string, note.fret = s, f
    return sorted(set(problems))


def make_tab(score: Score, part_no: int, tuning: str = "standard", capo: int = 0) -> Part:
    """Crea la parte in tablatura del pentagramma scelto."""
    source = score.parts[part_no]
    strings = TUNINGS[tuning][1]
    tab = Part(
        name=f"{source.name} (TAB)",
        measures=copy.deepcopy(source.measures),
        clefs={0: "TAB"},
        program=33 if tuning == "basso" else 25,
        tab=True,
        tuning=strings,
        capo=capo,
        silent=True,  # suona già il pentagramma da cui deriva
        transpose=0,
    )
    for events in tab.measures:
        for event in events:
            event.lyrics = {}
            event.hidden = event.hidden or not event.notes and event.voice > 0
    problems = finger(score, tab, capo)
    if problems:
        numbers = ", ".join(str(n + 1) for n in problems[:12]) + ("…" if len(problems) > 12 else "")
        score.warn(
            problems[0],
            f"Tablatura: con questa accordatura alcune note di «{source.name}» non si possono suonare "
            f"e mancano dalla TAB (battute {numbers}). Prova un'altra ottava o accordatura.",
        )
    missing = {id(n) for events in tab.measures for e in events for n in e.notes if n.string is None}
    for events in tab.measures:
        for event in events:
            event.notes = [n for n in event.notes if id(n) not in missing]
    return tab


def shift_octaves(part: Part, semitones: int) -> None:
    """Porta la parte al suono reale (es. chitarra scritta un'ottava sopra)."""
    for events in part.measures:
        for event in events:
            for note in event.notes:
                note.octave += semitones // 12
