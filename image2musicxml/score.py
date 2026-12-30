"""Ricostruisce lo spartito dai simboli letti: parti, battute, voci, legature, testo, accordi."""

from __future__ import annotations

import itertools
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from fractions import Fraction as F

from .diagrams import lowest_pitch
from .reader import LATIN, SEMITONES, line_y, matches_diagram, parse_chord, phrases

STEPS = "CDEFGAB"
LIFT = {"#": 1, "##": 2, "b": -1, "bb": -2}
ELISION = "\u203f"


@dataclass
class Note:
    step: str
    octave: int  # suono reale, non scrittura
    alter: int = 0
    tie_start: bool = False
    tie_stop: bool = False
    string: int | None = None  # 0 = corda più grave
    fret: int | None = None

    @property
    def midi(self) -> int:
        return SEMITONES[self.step] + self.alter + 12 * (self.octave + 1)


@dataclass
class Event:
    onset: F  # in quarti dall'inizio della battuta
    dur: F
    base: F  # valore scritto senza punti né terzine, in quarti
    dots: int = 0
    actual: int = 1
    normal: int = 1
    notes: list[Note] = field(default_factory=list)  # vuota = pausa
    voice: int = 0
    grace: bool = False
    hidden: bool = False
    x: float | None = None
    lyrics: dict[int, tuple[str, str]] = field(default_factory=dict)  # strofa -> (posizione, sillaba)

    @property
    def is_attack(self) -> bool:
        return bool(self.notes) and not self.grace and not all(n.tie_stop for n in self.notes)


@dataclass
class MeasureInfo:
    length: F = F(4)
    time: tuple[int, int] = (4, 4)
    show_time: bool = False
    key: int = 0
    show_key: bool = False
    repeat_start: bool = False
    repeat_end: bool = False
    volta: int = 0
    system: int = 0
    box: list[float] | None = None  # pagina, x0, y0, x1, y1


@dataclass
class Part:
    name: str
    measures: list[list[Event]] = field(default_factory=list)
    clefs: dict[int, str] = field(default_factory=dict)
    program: int = 0
    brace_with_next: bool = False
    tab: bool = False
    tuning: tuple[int, ...] = ()
    capo: int = 0
    silent: bool = False
    transpose: int = 0


@dataclass
class ChordSymbol:
    measure: int
    beat: F
    chord: dict | None
    diagram: dict | None = None
    text: str = ""


@dataclass
class Score:
    title: str = ""
    tempo: float = 100.0
    tempo_found: bool = False
    info: list[MeasureInfo] = field(default_factory=list)
    parts: list[Part] = field(default_factory=list)
    chords: list[ChordSymbol] = field(default_factory=list)
    lyrics_parts: list[int] = field(default_factory=list)
    # Battute di segno, to_coda, jump (D.S. o D.C.), coda, fine: si salta alla fine di jump e di to_coda
    navigation: dict[str, int] = field(default_factory=dict)
    italian: bool = False  # accordi scritti Do, Re, Mi: i nomi restano così
    warnings: list[dict] = field(default_factory=list)

    @property
    def lyrics_part(self) -> int | None:
        return self.lyrics_parts[0] if self.lyrics_parts else None

    def warn(self, measure: int | None, text: str) -> None:
        self.warnings.append({"measure": None if measure is None else measure + 1, "text": text})


# --- dai simboli alle battute ---------------------------------------------------------------


def _duration(rhythm: str) -> tuple[F, F, int, int, int, bool]:
    """'note_12.' -> (durata, valore base, punti, terzina attuali, terzina normali, abbellimento)."""
    kern = rhythm.split("_", 1)[1]
    grace = "G" in kern
    dots = kern.count(".")
    number = int(re.match(r"\d+", kern)[0])
    if number == 0:
        base, actual, normal = F(8), 1, 1
    else:
        power = 1
        while power * 2 <= number:
            power *= 2
        ratio = F(number, power)
        base, actual, normal = F(4, power), ratio.numerator, ratio.denominator
    dur = base * (2 - F(1, 2**dots)) * normal / actual
    return (F(0) if grace else dur), base, dots, actual, normal, grace


@dataclass
class _Measure:
    groups: list[list[list]] = field(default_factory=list)
    clefs: list[tuple[int, str]] = field(default_factory=list)  # mano, chiave
    key: int | None = None
    time: tuple[int, int] | None = None
    repeat_start: bool = False
    repeat_end: bool = False
    volta: str = ""
    rests: int = 0  # pausa di più battute


def _hand(token: list) -> int:
    return 1 if str(token[5]).startswith("lower") else 0


def _split_measures(tokens: list[list]) -> list[_Measure]:
    result = [_Measure()]
    joined = False
    for token in tokens:
        rhythm = token[0]
        current = result[-1]
        if rhythm == "chord":
            joined = True
            continue
        if rhythm.startswith(("note_", "rest_", "measureRest")):
            if re.fullmatch(r"rest_\d+m", rhythm):
                current.rests = int(rhythm[5:-1])
            elif joined and current.groups:
                current.groups[-1].append(token)
            else:
                current.groups.append([token])
        elif rhythm.startswith("clef"):
            current.clefs.append((_hand(token), rhythm[5:]))
        elif rhythm.startswith("keySignature"):
            current.key = int(rhythm.split("_")[1])
        elif rhythm.startswith("timeSignature"):
            match = re.search(r"(\d*)/(\d+)", rhythm)
            if match:
                current.time = (int(match[1] or 0), int(match[2]))
        elif rhythm.startswith("octaveShift"):
            current.groups.append([token])
        elif rhythm.startswith("volta"):
            if rhythm == "voltaStart":
                current.volta = "start"
        elif "barline" in rhythm or rhythm.startswith("repeat"):
            empty = not current.groups and not current.rests
            if rhythm == "repeatStart":
                if empty:
                    current.repeat_start = True
                else:
                    result.append(_Measure(repeat_start=True))
            else:
                target = current
                if empty and len(result) > 1:
                    target = result[-2]  # segno ripetuto a inizio riga: vale per la battuta prima
                if rhythm.startswith("repeatEnd"):
                    target.repeat_end = True
                if target is current and not empty:
                    result.append(_Measure())
                if rhythm == "repeatEndStart":
                    result[-1].repeat_start = True
        joined = False
    if not result[-1].groups and not result[-1].rests:
        tail = result.pop()
        if result and tail.volta:
            result[-1].volta = result[-1].volta or tail.volta
    expanded = []
    for m in result:
        expanded.append(m)
        expanded.extend(_Measure() for _ in range(m.rests - 1))
    return expanded


class _StaffReader:
    """Tiene chiavi e segni di ottava, che restano validi da una battuta all'altra."""

    def __init__(self) -> None:
        self.clef_octave = {0: 0, 1: 0}
        self.shift = {0: 0, 1: 0}
        self.repaired = False  # l'ultima battuta è stata aggiustata togliendo un punto di troppo

    def events(self, measure: _Measure, nominal: F) -> tuple[dict[int, list[Event]], F]:
        for hand, clef in measure.clefs:
            self.clef_octave[hand] = -1 if clef.endswith("8vb") else 1 if clef.endswith("8va") else 0
        self.repaired = False
        tokens = [t for group in measure.groups for t in group]
        if tokens and all(t[0].startswith(("rest", "measureRest")) for t in tokens):
            # Solo pause: è la pausa di tutta la battuta, qualunque valore il modello le abbia dato
            hands: dict[int, list[Event]] = {0: [], 1: []}
            for hand in {_hand(t) for t in tokens}:
                hands[hand].append(Event(F(0), nominal, F(4), x=next(t[6] for t in tokens if _hand(t) == hand)))
            return hands, nominal
        before = dict(self.shift)
        result = self._best_layout(measure, nominal)
        if result[1] > nominal:
            after, self.shift = self.shift, dict(before)
            held = self._held_layout(measure, nominal)
            if held:
                return held
            self.shift = after
            for repaired in _completed_triplets(measure):
                saved = dict(self.shift)
                again = self._best_layout(repaired, nominal)
                if again[1] == nominal:
                    return again
                self.shift = saved
            undotted = []
            for repaired in _without_a_dot(measure):
                self.shift = dict(before)
                again = self._best_layout(repaired, nominal)
                if again[1] == nominal:
                    undotted.append((again, dict(self.shift)))
            self.shift = after
            if len(undotted) == 1:
                self.repaired = True
                again, self.shift = undotted[0]
                return again
        return result

    def _held_layout(self, measure: _Measure, nominal: F) -> tuple[dict[int, list[Event]], F] | None:
        """Una nota che dura tutta la battuta e, sotto, altre note che entrano dopo: finiscono insieme alla battuta."""
        groups = measure.groups
        if len(groups) < 2 or any("_" not in t[0] or _duration(t[0])[0] != nominal for t in groups[0]):
            return None
        first, _ = self._layout(replace(measure, groups=groups[:1]), nominal, "ends")
        rest, length = self._best_layout(replace(measure, groups=groups[1:]), nominal)
        if not 0 < length <= nominal:
            return None
        for hand, events in rest.items():
            for event in events:
                event.onset += nominal - length
            first[hand] += events
        return first, nominal

    def _best_layout(self, measure: _Measure, nominal: F) -> tuple[dict[int, list[Event]], F]:
        # Con più voci la nota dopo può partire quando finisce la più corta ancora in corso,
        # oppure subito dopo la più corta del gruppo: si tiene la lettura che riempie la battuta.
        readings = []
        for rule in ("ends", "shortest"):
            saved = dict(self.shift)
            result = self._layout(measure, nominal, rule)
            readings.append((abs(result[1] - nominal), len(readings), result, dict(self.shift)))
            self.shift = saved
        _, _, result, self.shift = min(readings, key=lambda r: r[:2])
        return result

    def _layout(self, measure: _Measure, nominal: F, rule: str) -> tuple[dict[int, list[Event]], F]:
        hands: dict[int, list[Event]] = {0: [], 1: []}
        now = F(0)
        ends: list[F] = []
        for group in measure.groups:
            if group[0][0].startswith("octaveShift"):
                kind = group[0][0]
                self.shift[_hand(group[0])] = {"octaveShift_8va": 1, "octaveShift_8vb": -1}.get(kind, 0)
                continue
            merged: dict[tuple, Event] = {}
            for token in group:
                rhythm, pitch = token[0], token[1]
                hand = _hand(token)
                if rhythm == "measureRest":
                    values = (nominal, F(4), 0, 1, 1, False)
                else:
                    values = _duration(rhythm)
                    alone = len(measure.groups) == 1 and len([t for t in group if _hand(t) == hand]) == 1
                    if rhythm == "rest_1" and alone:
                        values = (nominal, F(4), 0, 1, 1, False)
                dur, base, dots, actual, normal, grace = values
                is_note = rhythm.startswith("note")
                if is_note and not re.fullmatch(r"[A-G]\d", str(pitch)):
                    continue  # testa di nota senza altezza leggibile
                key = (hand, dur, base, dots, actual, grace, is_note)
                event = merged.get(key)
                if event is None:
                    event = Event(now, dur, base, dots, actual, normal, grace=grace, x=token[6])
                    merged[key] = event
                    hands[hand].append(event)
                if is_note:
                    octave = int(pitch[1]) + self.clef_octave[hand] + self.shift[hand]
                    slur = str(token[4])
                    note = Note(pitch[0], octave, LIFT.get(token[2], 0), "slurStart" in slur, "slurStop" in slur)
                    if all(n.midi != note.midi for n in event.notes):
                        event.notes.append(note)
            for event in merged.values():
                event.notes.sort(key=lambda n: n.midi)
            durations = [e.dur for e in merged.values() if not e.grace]
            if not durations:
                continue
            ends = [e for e in ends if e > now] + [now + d for d in durations]
            now = min(ends) if rule == "ends" else now + min(durations)
        total = max([e.onset + e.dur for events in hands.values() for e in events] or [F(0)])
        return hands, total


def _without_a_dot(measure: _Measure):
    """Battute in cui una nota perde il punto: spesso era un respiro o una macchia."""
    for place, group in enumerate(measure.groups):
        for rhythm in {t[0] for t in group if t[0].startswith("note") and t[0].endswith(".")}:
            groups = list(measure.groups)
            groups[place] = [[t[0][:-1], *t[1:]] if t[0] == rhythm else t for t in group]
            yield replace(measure, groups=groups)


def _completed_triplets(measure: _Measure):
    """Battute corrette in cui la nota accanto a una terzina incompleta è anch'essa di terzina.

    Capita quando il 3 è lontano dalla testa: semiminima + croma di terzina letta come semiminima normale.
    """
    swap = {"4": "6", "8": "12"}
    for hand in (0, 1):
        own = [i for i, g in enumerate(measure.groups) if any(_hand(t) == hand and "_" in t[0] for t in g)]
        kinds = [{t[0].split("_")[1] for t in measure.groups[i] if _hand(t) == hand and "_" in t[0]} for i in own]
        for place, kind in enumerate(kinds):
            beside = kinds[max(0, place - 1) : place] + kinds[place + 1 : place + 2]
            if not kind & set(swap) or not any(k & {"6", "12", "24"} for k in beside):
                continue
            groups = list(measure.groups)
            groups[own[place]] = [
                [re.sub(r"_(4|8)$", lambda m: "_" + swap[m[1]], t[0]), *t[1:]] if _hand(t) == hand else t for t in groups[own[place]]
            ]
            yield replace(measure, groups=groups)


def _assign_voices(events: list[Event]) -> None:
    """La prima voce libera, partendo dalle note più corte: quelle lunghe finiscono nella seconda."""
    free: list[F] = []
    for onset, group in itertools.groupby(sorted(events, key=lambda e: (e.onset, not e.grace, e.dur)), lambda e: e.onset):
        used = set()
        for event in group:
            if event.grace:
                continue
            voice = next((v for v, end in enumerate(free) if end <= onset and v not in used), None)
            if voice is None:
                free.append(F(0))
                voice = len(free) - 1
            used.add(voice)
            event.voice = voice
            free[voice] = onset + event.dur


# --- dai sistemi alle parti -------------------------------------------------------------------


def _is_phantom(staff: dict, usual_contrast: float) -> bool:
    notes = [t for t in staff["tokens"] if t[0].startswith("note")]
    pitched = [t for t in notes if re.fullmatch(r"[A-G]\d", str(t[1]))]
    if staff.get("contrast", 1) < 0.35 * usual_contrast:
        return True
    return bool(notes) and not pitched


def _signature(staff: dict) -> dict:
    clefs = [t[0][5:] for t in staff["tokens"] if t[0].startswith("clef")]
    pitches = [STEPS.index(t[1][0]) + 7 * int(t[1][1]) for t in staff["tokens"] if re.fullmatch(r"[A-G]\d", str(t[1]))]
    return {
        "grand": staff["grand"],
        "clef": clefs[0] if clefs else "",
        "label": staff.get("label", ""),
        "pitch": sum(pitches) / len(pitches) if pitches else None,
    }


def _words_of(label: str) -> list[str]:
    """'B. Clarinet in Bb' -> ['b', 'clarinet']"""
    return re.findall(r"[^\W\d_]+", re.sub(r"\bin\s+[A-G].*$", "", label).lower())


def _same_name(short: str, full: str) -> bool | None:
    """L'abbreviazione corrisponde al nome per esteso? None se uno dei due manca."""

    def fits(a: str, b: str) -> bool:
        letters = iter(b)
        return a[0] == b[0] and all(c in letters for c in a)

    a, b = _words_of(short), _words_of(full)
    if not a or not b:
        return None
    if len(a) == len(b):
        return all(map(fits, a, b))
    return len("".join(a)) >= 3 and fits("".join(a), "".join(b))  # 'Cbsn.' e 'Contra Bassoon'


def _all_slots(systems: list, layout: list[dict], full: int) -> list[tuple[int, ...]]:
    """A quali parti corrispondono i pentagrammi di ogni sistema, anche quando ne mostra di meno.

    I sistemi consecutivi fatti allo stesso modo si decidono insieme: le voci non si scambiano a ogni riga.
    """
    signatures = [[_signature(s) for s in staves] for _, staves in systems]

    def cost(own: list[dict], slots: tuple[int, ...]) -> float:
        total = 0.0
        for a, slot in zip(own, slots):
            b = layout[slot]
            total += 100 * (a["grand"] != b["grand"]) + 5 * (a["clef"] != b["clef"])
            if a["pitch"] is not None and b["pitch"] is not None:
                total += abs(a["pitch"] - b["pitch"]) / 7
            total += {True: -20, False: 20, None: 0}[_same_name(a["label"], b["label"])]
            total -= 0.01 * slot
        # Di solito tace un blocco di strumenti vicini, non uno qua e uno là
        return total + 0.5 * sum(b - a > 1 for a, b in zip(slots, slots[1:]))

    def silent_after(number: int) -> set[int]:
        """Parti che nel sistema completo dopo questi cominciano con una pausa: probabilmente tacevano già prima."""
        if number >= len(systems) or len(systems[number][1]) != full:
            return set()
        starts = [next((t[0] for t in staff["tokens"] if t[0].startswith(("note", "rest", "measureRest"))), "") for staff in systems[number][1]]
        return {slot for slot, start in enumerate(starts) if start.startswith(("rest", "measureRest"))}

    result: list[tuple[int, ...]] = []
    for _, run in itertools.groupby(signatures, key=lambda own: [s["grand"] for s in own]):
        alike = list(run)
        silent = silent_after(len(result) + len(alike))
        options = itertools.combinations(range(len(layout)), len(alike[0]))
        result += [min(options, key=lambda slots: sum(cost(own, slots) for own in alike) + 2 * len(alike) * len(silent & set(slots)))] * len(alike)
    return result


def _close_octave_shifts(staff: dict, page: dict) -> list[list]:
    """Un 8va di cui non si è letta la fine si ferma dove c'è scritto «loco»."""
    result: list[list] = []
    waiting = None  # il segno di 8va ancora aperto
    for token in staff["tokens"]:
        if token[0] == "octaveShiftStop":
            waiting = None
        elif token[0].startswith("octaveShift"):
            waiting = token
        elif waiting and token[6] is not None and waiting[6] is not None and token[0].startswith(("note", "rest")):
            size = staff["unit"]
            ends = [
                w["x0"] for w in page["words"]
                if w["text"].strip(" .").lower() == "loco" and abs(w["y"] - (waiting[7] or w["y"])) < 3 * size and w["x0"] > waiting[6]
            ]  # fmt: skip
            if ends and token[6] > min(ends) - 0.5 * size:
                stop = ["octaveShiftStop", *waiting[1:]]
                # Non in mezzo a un accordo: il segno va prima del gruppo
                at = len(result)
                while at >= 2 and result[at - 1][0] == "chord":
                    at -= 2
                result.insert(at, stop)
                waiting = None
        result.append(token)
    return result


# Quanto un pentagramma scritto con altre alterazioni suona sotto (semitoni, gradi), secondo la differenza di chiave
_SOUNDS = {2: (-2, -1), 1: (-7, -4), -1: (-5, -3), 3: (-9, -5), -3: (-3, -2)}
_TRANSPOSING = re.compile(
    r"\bin\s+[A-G]|clarin|horn|\bcorn[oi]\b|sax|trumpet|tromb[ae]\b|cornet|alto flute|flauto contralto|corno inglese", re.I
)
_OCTAVE_LOWER = re.compile(r"\bb(ass|asso)?\.? cl|clarin\w* basso|tenor sax|sax\w* tenore|bari", re.I)


def _transpositions(systems: list, all_slots: list, layout: list[dict]) -> dict[int, tuple[int, int]]:
    """Pentagrammi di strumenti traspositori: slot -> (semitoni, gradi) da aggiungere per avere i suoni reali.

    Servono sia il nome sia un'armatura diversa dagli altri: una chiave letta male da sola non basta.
    """
    named = {slot for slot, s in enumerate(layout) if _TRANSPOSING.search(s["label"])}
    differences: dict[int, Counter] = {}
    for (_, staves), slots in zip(systems, all_slots):
        keys = {slot: next((int(t[0].split("_")[1]) for t in s["tokens"] if t[0].startswith("keySignature")), None) for slot, s in zip(slots, staves)}
        usual = Counter(k for slot, k in keys.items() if k is not None and slot not in named)
        if not usual:
            continue
        for slot in named & set(keys):
            if keys[slot] is not None:
                differences.setdefault(slot, Counter())[keys[slot] - usual.most_common(1)[0][0]] += 1
    result = {}
    for slot, counts in differences.items():
        shift = _SOUNDS.get(counts.most_common(1)[0][0])
        if shift:
            lower = bool(_OCTAVE_LOWER.search(layout[slot]["label"]))
            result[slot] = (shift[0] - 12 * lower, shift[1] - 7 * lower)
    return result


def _to_sounding(part: Part, semitones: int, degrees: int) -> None:
    for note in (n for events in part.measures for e in events for n in e.notes):
        midi = note.midi + semitones
        place = STEPS.index(note.step) + 7 * note.octave + degrees
        note.step, note.octave = STEPS[place % 7], place // 7
        note.alter = 0
        note.alter = midi - note.midi
    if semitones <= -12:
        part.clefs = {m: "G2_8vb" if c == "G2" else c for m, c in part.clefs.items()}


def _align_heads(staff: dict, events: list[tuple[Event, str]]) -> None:
    """Corregge la posizione orizzontale delle note usando le teste trovate nell'immagine.

    Le posizioni dei simboli vengono dall'attenzione del modello e sono approssimative;
    le teste sono precise ma senza ordine musicale. Si abbinano mantenendo l'ordine.
    """
    unit = staff["unit"]
    columns: list[list[list[float]]] = []
    for head in sorted(staff["heads"]):
        if columns and head[0] - columns[-1][-1][0] < 0.6 * unit:
            columns[-1].append(head)
        else:
            columns.append([head])
    targets = [(e, top) for e, top in events if e.notes and not e.grace]
    onsets: list[list] = []
    for event, key in targets:
        if onsets and onsets[-1][0] == key:
            onsets[-1][1].append(event)
        else:
            onsets.append([key, [event]])
    if not onsets or not columns:
        return
    grand = len(staff["grid"][0][1]) > 5
    clef = {"G2": 30, "G2_8vb": 30, "F4": 18, "C3": 24, "C4": 22}.get(_signature(staff)["clef"], 30)

    def height(event: Event) -> float | None:
        if grand:
            return None
        octave_shift = -1 if _signature(staff)["clef"].endswith("8vb") else 0
        note = event.notes[-1]
        return STEPS.index(note.step) + 7 * (note.octave - octave_shift) - clef  # 0 = riga in basso

    skip_onset, skip_column = 2.5, 1.0
    n, m = len(onsets), len(columns)
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        for j in range(m + 1):
            if i == j == 0:
                continue
            options = []
            if i:
                options.append((best[i - 1][j] + skip_onset, 1))
            if j:
                options.append((best[i][j - 1] + skip_column, 2))
            if i and j:
                group, column = onsets[i - 1][1], columns[j - 1]
                x = column[0][0]
                guess = next((e.x for e in group if e.x is not None), x)
                price = min(1.0, abs(guess - x) / (8 * unit))
                heights = [h for h in (height(e) for e in group) if h is not None]
                if heights:
                    seen = [(line_y(staff, x, -1) - y) / (unit / 2) for _, y in column]
                    price += min(3.0, min(abs(h - s) for h in heights for s in seen))
                options.append((best[i - 1][j - 1] + price, 3))
            best[i][j], back[i][j] = min(options)
    i, j = n, m
    placed: dict[int, float] = {}
    while i or j:
        move = back[i][j]
        if move == 3:
            i, j = i - 1, j - 1
            placed[i] = columns[j][0][0]
        elif move == 1:
            i -= 1
        else:
            j -= 1
    known = sorted(placed)
    for i, (_, group) in enumerate(onsets):
        if i in placed:
            x = placed[i]
        else:
            left = [k for k in known if k < i]
            right = [k for k in known if k > i]
            if not left or not right:
                continue
            a, b = left[-1], right[0]
            x = placed[a] + (placed[b] - placed[a]) * (i - a) / (b - a)
        for event in group:
            event.x = x


def _fit_ties(part: Part) -> None:
    """Le legature fra note uguali e consecutive sono di valore; le altre sono di frase."""
    for events in part.measures:
        for e in events:
            if e.grace:
                for n in e.notes:
                    n.tie_start = n.tie_stop = False
    flat = [(m, e) for m, events in enumerate(part.measures) for e in events if e.notes and not e.grace]
    flat.sort(key=lambda p: (p[0], p[1].onset))
    open_notes: list[tuple[int, F, Note, bool]] = []  # battuta, fine, nota, legata
    lengths: dict[int, F] = {}
    for m, e in flat:
        group_start = any(n.tie_start for n in e.notes)
        group_stop = any(n.tie_stop for n in e.notes)
        for n in e.notes:
            n.tie_stop = False
        still = []
        for om, end, note, wants in open_notes:
            length = lengths.get(om)
            position = end if om == m else (end - length if length is not None and om == m - 1 else None)
            if position is None or position < e.onset:
                continue
            target = next((n for n in e.notes if n.midi == note.midi), None)
            if position == e.onset and wants and group_stop and target is not None:
                note.tie_start = True
                target.tie_stop = True
            elif position > e.onset:
                still.append((om, end, note, wants))
        open_notes = still
        for n in e.notes:
            n.tie_start = False
            open_notes.append((m, e.onset + e.dur, n, group_start))
        lengths.setdefault(m, max(x.onset + x.dur for x in part.measures[m]))


def _nominal(time: tuple[int, int]) -> F:
    return F(time[0] * 4, time[1])


def build_score(pages: list[dict], title: str = "") -> Score:
    """Mette insieme tutte le pagine in un unico spartito."""
    score = Score(title=title)
    tempos = [p["tempo"] for p in pages if p.get("tempo")]
    if tempos:
        score.tempo, score.tempo_found = tempos[0], True

    contrasts = sorted(s.get("contrast", 1) for p in pages for r in p["systems"] for s in r["staves"])
    usual = contrasts[len(contrasts) // 2] if contrasts else 1
    systems = []
    for page_no, page in enumerate(pages):
        for row in page["systems"]:
            staves = [{**s, "tokens": _close_octave_shifts(s, page)} for s in row["staves"] if not _is_phantom(s, usual)]
            if staves:
                systems.append((page_no, staves))
    if not systems:
        score.warn(None, "Non ho trovato pentagrammi leggibili")
        return score

    # Le parti sono quelle del sistema più completo
    biggest = max(systems, key=lambda s: (len(s[1]), sum(len(x["tokens"]) for x in s[1])))[1]
    layout = [_signature(s) for s in biggest]
    full = len(layout)
    for slot, signature in enumerate(layout):
        # Il nome per esteso di solito c'è solo sulla prima pagina
        names = [staves[slot].get("label", "") for _, staves in systems if len(staves) == full]
        signature["label"] = max(names, key=lambda name: len("".join(_words_of(name))))
    # Un pianoforte che compare solo in altri sistemi è una parte in più: altrimenti perderebbe la mano sinistra
    pianos = max(([s for s in staves if s["grand"]] for _, staves in systems), key=len)
    layout += [_signature(s) for s in pianos[sum(s["grand"] for s in layout) :]]
    offsets = []  # prima parte di ogni pentagramma (un doppio rigo vale due parti)
    for signature in layout:
        offsets.append(len(score.parts))
        if signature["grand"]:
            score.parts.append(Part("Pianoforte", brace_with_next=True))
            score.parts.append(Part("Pianoforte (mano sinistra)"))
        else:
            score.parts.append(Part("Strumento"))

    readers = [_StaffReader() for _ in layout]
    time: tuple[int, int] | None = None
    key = 0
    volta = 0
    last_volta = -9
    placed_systems = []
    guessed = _guess_time(systems)
    all_slots = _all_slots(systems, layout, full)
    transposing = _transpositions(systems, all_slots, layout)
    seen: set[int] = set()
    for system_no, (page_no, staves) in enumerate(systems):
        slots = all_slots[system_no]
        split = {slot: _split_measures(staff["tokens"]) for slot, staff in zip(slots, staves)}
        counts = Counter(len(m) for m in split.values())
        count = max(counts, key=lambda c: (counts[c], c))
        first = len(score.info)
        for reader in readers:
            reader.shift = {0: 0, 1: 0}  # un 8va che continua viene riscritto a ogni riga
        begins = any(t[0].startswith("timeSignature") for s in staves for t in s["tokens"][:12])
        if first and begins and not seen & set(slots):
            score.warn(first, "Da qui suonano solo strumenti che prima non c'erano: se è un altro brano, convertilo da solo")
        seen |= set(slots)
        if len(counts) > 1:
            count = max(counts)
            score.warn(first, "I pentagrammi di questo sistema hanno un numero di battute diverso: controlla le stanghette")
        aligned: dict[int, list] = {slot: [] for slot in slots}
        bars = _bar_positions(staves, count)
        for i in range(count):
            here = [m[i] for m in split.values() if i < len(m)]
            info = MeasureInfo(system=system_no)
            times = [m.time for m in here if m.time]
            if times:
                beats, unit = Counter(times).most_common(1)[0][0]
                new = (beats or (guessed[0] if guessed[1] == unit else unit), unit)
                info.show_time = new != time
                time = new
            elif time is None:
                time = guessed
                info.show_time = True
                score.warn(first, f"Tempo della battuta non leggibile: ho supposto {time[0]}/{time[1]}")
            own = [m[i] for slot, m in split.items() if i < len(m) and slot not in transposing]
            keys = [m.key for m in own or here if m.key is not None]
            if keys:
                new_key = Counter(keys).most_common(1)[0][0]
                info.show_key = new_key != key or not score.info
                key = new_key
            info.time, info.key = time, key
            info.repeat_start = any(m.repeat_start for m in here)
            info.repeat_end = any(m.repeat_end for m in here)
            number = len(score.info)
            if any(m.volta == "start" for m in here):
                volta = volta + 1 if last_volta == number - 1 else 1
                info.volta, last_volta = volta, number
            elif last_volta == number - 1 and score.info and not score.info[-1].repeat_end and volta == 1:
                info.volta, last_volta = volta, number  # la prima volta dura fino al ritornello
            nominal = _nominal(time)
            totals = []
            for part in score.parts:
                part.measures.append([])
            for slot, measures in split.items():
                measure = measures[i] if i < len(measures) else _Measure()
                hands, total = readers[slot].events(measure, nominal)
                if readers[slot].repaired:
                    score.warn(number, "Ho tolto il punto a una nota, perché la battuta era troppo lunga: controllala")
                if measure.groups:
                    totals.append(total)
                for hand, events in hands.items():
                    if hand and not layout[slot]["grand"]:
                        continue
                    index = offsets[slot] + hand
                    score.parts[index].measures[-1] = events
                    _assign_voices(events)
                    aligned[slot].extend((e, (i, e.onset)) for e in events)
                for hand, clef in measure.clefs:
                    if hand and not layout[slot]["grand"]:
                        continue
                    part = score.parts[offsets[slot] + hand]
                    current = part.clefs[max(part.clefs)] if part.clefs else None
                    if clef != current:
                        part.clefs[number] = clef
            info.length = _measure_length(score, number, nominal, totals)
            top, bottom = staves[0], staves[-1]
            x0, x1 = bars[i], bars[i + 1]
            info.box = [page_no, x0, line_y(top, x0, 0) - 6 * top["unit"], x1, line_y(bottom, x1, -1) + 6 * bottom["unit"]]
            score.info.append(info)
        for slot, staff in zip(slots, staves):
            ordered = sorted(aligned[slot], key=lambda p: p[1])
            _align_heads(staff, ordered)
        placed_systems.append((page_no, staves, slots, first, count))

    for slot, shift in transposing.items():
        _to_sounding(score.parts[offsets[slot]], *shift)
    if transposing:
        names = list(dict.fromkeys(layout[slot]["label"] for slot in sorted(transposing)))
        score.warn(None, f"Strumenti traspositori riportati in suoni reali: {', '.join(names)}")
    for part in score.parts:
        # Se la parte compare solo più avanti, la sua chiave vale dall'inizio
        if 0 not in part.clefs:
            first_shown = min(part.clefs, default=None)
            part.clefs[0] = "G2" if first_shown is None else part.clefs.pop(first_shown)
        _pad(part, score.info)
        _fit_ties(part)
    used = _find_navigation(score, pages, placed_systems)
    _place_lyrics(score, pages, placed_systems, offsets, used)
    _place_chords(score, pages, placed_systems, offsets)
    _name_parts(score, layout, offsets)
    return score


def _guess_time(systems: list) -> tuple[int, int]:
    """Il tempo più plausibile guardando quanto durano le battute."""
    totals: Counter = Counter()
    for _, staves in systems:
        for staff in staves:
            reader = _StaffReader()
            for measure in _split_measures(staff["tokens"]):
                if len(measure.groups) > 1:
                    totals[reader.events(measure, F(4))[1]] += 1
    if not totals:
        return (4, 4)
    length = totals.most_common(1)[0][0]
    for unit in (4, 8, 16):
        beats = length * unit / 4
        if beats.denominator == 1 and 0 < beats <= 16:
            return (int(beats), unit)
    return (4, 4)


def _bar_positions(staves: list[dict], count: int) -> list[float]:
    x0, x1 = staves[0]["grid"][0][0], staves[0]["grid"][-1][0]
    best = None
    for staff in staves:
        found = [t[6] for t in staff["tokens"] if ("barline" in t[0] or t[0].startswith("repeat")) and t[6] is not None]
        inner = [x for x in found if x0 + 3 * staff["unit"] < x < x1 - 3 * staff["unit"]]
        if len(inner) == count - 1 and inner == sorted(inner):
            best = inner
            break
    if best is None:
        best = [x0 + (x1 - x0) * i / count for i in range(1, count)]
    return [x0, *best, x1]


def _measure_length(score: Score, number: int, nominal: F, totals: list[F]) -> F:
    """Una battuta che non torna viene segnalata; nessuna nota viene mai buttata via."""
    if not totals or all(t == nominal for t in totals):
        return nominal
    longest = max(totals)
    if longest > nominal:
        score.warn(number, f"Dura {_beats(longest)} quarti invece di {_beats(nominal)}: controlla i valori delle note")
        return longest
    if longest < nominal and number == 0:
        return longest  # battuta in levare
    if longest < nominal and len(set(totals)) == 1 and score.info and (score.info[-1].repeat_end or longest + score.info[0].length == nominal):
        return longest
    if longest < nominal:
        score.warn(number, f"Dura {_beats(longest)} quarti invece di {_beats(nominal)}: può mancare qualcosa, ho aggiunto una pausa")
    else:
        score.warn(number, "In un pentagramma le note non riempiono la battuta: ho aggiunto una pausa")
    return nominal


def _beats(value: F) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{float(value):.2f}".rstrip("0").replace(".", ",")


def rest_pieces(length: F) -> list[tuple[F, F, int]]:
    """Divide una durata in pause scrivibili: (durata, valore base, punti)."""
    pieces = []
    for base in (F(4), F(2), F(1), F(1, 2), F(1, 4), F(1, 8), F(1, 16), F(1, 32)):
        while length >= base:
            pieces.append((base, base, 0))
            length -= base
    return pieces


def _close_tuplets(events: list[Event]) -> list[Event]:
    """Completa con una pausa un gruppo irregolare rimasto a metà, altrimenti non è scrivibile."""
    result: list[Event] = []
    pending: list[Event] = []

    def total() -> F:
        return sum((e.dur for e in pending), F(0))

    def complete() -> None:
        value = total()
        if value and value.denominator & (value.denominator - 1):
            last = pending[-1]
            unit = last.base * last.normal / last.actual
            for _ in range(8):
                value = total()
                if not value.denominator & (value.denominator - 1):
                    break
                onset = pending[-1].onset + pending[-1].dur
                rest = Event(onset, unit, last.base, 0, last.actual, last.normal, voice=last.voice)
                pending.append(rest)
                result.append(rest)

    for event in events:
        if event.grace:
            result.append(event)
            continue
        if pending and (event.actual != pending[-1].actual or event.onset != pending[-1].onset + pending[-1].dur):
            complete()
            pending = []
        if event.actual != 1:
            pending.append(event)
        result.append(event)
        if pending and not total().denominator & (total().denominator - 1):
            pending = []
    if pending:
        complete()
    return result


def _pad(part: Part, info: list[MeasureInfo]) -> None:
    """Riempie di pause ogni voce, in modo che ogni battuta sia completa."""
    for number, events in enumerate(part.measures):
        length = info[number].length
        voices = sorted({e.voice for e in events}) or [0]
        result: list[Event] = []
        for voice in voices:
            own = _close_tuplets(sorted([e for e in events if e.voice == voice], key=lambda e: (e.onset, not e.grace)))
            now = F(0)
            for event in own:
                if event.onset > now:
                    result += _rests(now, event.onset, voice)
                result.append(event)
                now = max(now, event.onset + event.dur)
            if now < length:
                result += _rests(now, length, voice)
            info[number].length = max(length, now)
        part.measures[number] = result


def _rests(start: F, end: F, voice: int) -> list[Event]:
    result = []
    for dur, base, dots in reversed(rest_pieces(end - start)):
        result.append(Event(start, dur, base, dots, voice=voice, hidden=voice > 0))
        start += dur
    return result


# --- testo --------------------------------------------------------------------------------------

_NOT_LYRICS = re.compile(
    r"^(©|\d+|[mpf]{1,4}[^\w]*|8v[ab]|loco|s?fz|cresc\.?|dim\.?|rit\.?|rall\.?|a tempo|(?-i:[A-Z])\.|L\.? ?H\.?|R\.? ?H\.?|all|rights|reserved\.?|"
    r"copyright|international|secured\.?|srl|D\.?[CS]\.?|fine|coda|=.*|.*=\s*\d+)$",
    re.I,
)


def _join_elisions(words: list[dict]) -> list[dict]:
    """'è' '_' 'il' -> 'è_il': nei PDF l'archetto fra due vocali cantate sulla stessa nota è una parola a sé."""
    out: list[dict] = []
    waiting = False
    for word in sorted(words, key=lambda w: w["x0"]):
        last = out[-1] if out else None
        size = word["h"]
        if word["text"].strip() == "_":
            # Più lungo o lontano dalle lettere è una linea di prolungamento
            waiting = bool(last) and word["x1"] - word["x0"] < size and word["x0"] - last["x1"] < 0.3 * size and bool(LATIN.search(last["text"][-1:]))
        elif waiting and word["x0"] - last["x1"] < 0.8 * size and LATIN.match(word["text"]):
            out[-1] = {**last, "text": f"{last['text']}_{word['text']}", "x1": word["x1"]}
            waiting = False
        else:
            out.append(word)
            waiting = False
    return out


def _syllables(words: list[dict]) -> list[dict]:
    """Divide una riga di testo in sillabe con la loro posizione."""
    out: list[dict] = []
    hyphen = False
    for word in _join_elisions(words):
        text = word["text"].replace("—", "-").replace("–", "-").replace("·", "-")
        step = (word["x1"] - word["x0"]) / max(1, len(text))
        core = text.rstrip("_ ")
        start = None
        buffer = ""
        for i, char in enumerate(core + " "):
            if char in "- ":
                if buffer:
                    left, right = word["x0"] + step * start, word["x0"] + step * i
                    out.append({"text": buffer.replace("_", ELISION), "x": (left + right) / 2, "x0": left, "x1": right, "after": hyphen, "before": False})
                    hyphen = False
                    buffer = ""
                if char == "-":
                    if out:
                        out[-1]["before"] = True
                    hyphen = True
                start = None
            else:
                if start is None:
                    start = i
                buffer += char
    return [s for s in out if re.search(r"[^\W\d_]", s["text"])]


_VOWELS = "aeiouàèéìíòóùú"


def hyphenate(word: str) -> list[str]:
    """Sillabazione italiana: basta a dividere una parola stampata senza trattini."""
    low = word.lower()
    cuts = []
    i = 0
    while i < len(low):
        if low[i] not in _VOWELS:
            i += 1
            continue
        j = i + 1
        while j < len(low) and low[j] not in _VOWELS:
            j += 1
        cluster = low[i + 1 : j]
        if j >= len(low):
            break
        if not cluster:
            # Iato solo fra vocali forti; con i/u non accentate è un dittongo
            if low[i] in "aeoàèéòó" and low[j] in "aeoàèéòó" or low[i] in "ìíùú":
                cuts.append(j)
        elif len(cluster) == 1 or cluster in ("ch", "gh", "gn", "gl", "sc") or cluster[0] == "s" and cluster[1:2] != "s":
            cuts.append(i + 1)
        elif cluster[0] not in "lmnrs" and cluster[1] in "lr" and cluster[0] != cluster[1]:
            cuts.append(i + 1)
        else:
            cuts.append(i + 2)
        i = j
    pieces, last = [], 0
    for cut in cuts:
        pieces.append(word[last:cut])
        last = cut
    return pieces + [word[last:]]


def _split_wide_words(syllables: list[dict], notes: list[Event], unit: float) -> list[dict]:
    """Una parola intera stampata sotto più note va sillabata: i trattini erano troppo stretti per l'OCR."""
    result = []
    for syllable in syllables:
        under = [n for n in notes if n.x is not None and syllable["x0"] - 0.7 * unit <= n.x <= syllable["x1"] - 0.3 * unit]
        pieces = hyphenate(syllable["text"])
        if len(under) < 2 or len(pieces) < 2:
            result.append(syllable)
            continue
        while len(pieces) > len(under):
            pieces[-2:] = [pieces[-2] + pieces[-1]]
        width = syllable["x1"] - syllable["x0"]
        total, at = len(syllable["text"]), 0
        for i, piece in enumerate(pieces):
            x0 = syllable["x0"] + width * at / total
            x1 = x0 + width * len(piece) / total
            result.append(
                {
                    "text": piece,
                    "x": (x0 + x1) / 2,
                    "x0": x0,
                    "x1": x1,
                    "after": syllable["after"] if i == 0 else True,
                    "before": syllable["before"] if i == len(pieces) - 1 else True,
                }
            )
            at += len(piece)
    return result


def _position(syllable: dict) -> str:
    return {(False, False): "single", (False, True): "begin", (True, True): "middle", (True, False): "end"}[
        (syllable["after"], syllable["before"])
    ]


def _match(syllables: list[dict], notes: list[Event], unit: float) -> None:
    """Assegna ogni sillaba a una nota, nell'ordine, scegliendo le più vicine."""
    n, m = len(syllables), len(notes)
    if not n or not m:
        return
    while len(syllables) > m:  # più sillabe che note: si uniscono le più vicine fra loro
        i = min(range(len(syllables) - 1), key=lambda k: syllables[k + 1]["x"] - syllables[k]["x"])
        left, right = syllables[i], syllables.pop(i + 1)
        left["text"] += ("" if left["before"] else " ") + right["text"]
        left.update(x=(left["x0"] + right["x1"]) / 2, x1=right["x1"], before=right["before"])
    n = len(syllables)
    infinity = float("inf")
    cost = [[infinity] * (m + 1) for _ in range(n + 1)]
    cost[0] = [0.0] * (m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            x = notes[j - 1].x
            # Le parole lunghe sono centrate sulla nota, quelle legate partono dalla nota
            near = min(abs(syllables[i - 1]["x"] - x), abs(syllables[i - 1]["x0"] + unit / 2 - x)) if x is not None else 4 * unit
            cost[i][j] = min(cost[i][j - 1], cost[i - 1][j - 1] + near)
    j = m
    for i in range(n, 0, -1):
        while j > i and cost[i][j - 1] <= cost[i][j]:
            j -= 1
        syllables[i - 1]["note"] = j - 1
        j -= 1


def _find_navigation(score: Score, pages: list[dict], systems: list) -> set[int]:
    """Segno, coda, D.S. e D.C.; restituisce le parole usate (id), che così non finiscono nel testo cantato."""
    used: set[int] = set()
    marks: dict[str, list[int]] = {k: [] for k in ("segno", "to_coda", "jump", "coda", "fine")}
    ending, from_segno = "", False

    def place(page_no: int, x: float, y: float):
        """Sistema a cui appartiene un segno e indice della battuta che lo contiene."""
        best = None
        for number, staves, _, first, count in systems:
            top, bottom = staves[0], staves[-1]
            if number == page_no and line_y(top, x, 0) - 14 * top["unit"] < y < line_y(bottom, x, -1):
                best = (staves[0]["unit"], first, count)  # l'ultimo che va bene: quello subito sotto il segno
        if best is None:
            return None
        unit, first, count = best
        lefts = [score.info[n].box[1] for n in range(first, first + count)]
        inside = max(0, sum(left <= x for left in lefts) - 1)
        return unit, first, lefts, score.info[first + count - 1].box[3], inside

    def begins_at(page_no: int, x: float, y: float) -> int | None:
        at = place(page_no, x, y)
        if at is None:
            return None
        unit, first, lefts, right, inside = at
        end = lefts[inside + 1] if inside + 1 < len(lefts) else right
        # Vicino alla stanghetta che segue, il segno riguarda la battuta dopo
        return first + inside + (end - x < min(x - lefts[inside], 4 * unit))

    def ends_at(page_no: int, group: list[dict]) -> int | None:
        x0, x1 = group[0]["x0"], group[-1]["x1"]
        at = place(page_no, (x0 + x1) / 2, group[0]["y"])
        if at is None:
            return None
        unit, first, lefts, right, inside = at
        end = lefts[inside + 1] if inside + 1 < len(lefts) else right
        # Una scritta che comincia proprio sulla stanghetta parla della battuta appena finita
        starts_here = abs(x0 - lefts[inside]) < 1.5 * unit and x1 < (lefts[inside] + end) / 2
        return first + inside - (starts_here and first + inside > 0)

    def add(kind: str, number: int | None) -> None:
        if number is not None and 0 <= number < len(score.info):
            marks[kind].append(number)

    for page_no, page in enumerate(pages):
        groups = [(re.sub(r"[^a-zàèéìòù]", "", "".join(w["text"] for w in g).lower()), g) for g in phrases(page["words"])]
        near_text: list[tuple[str, list[dict]]] = []
        for text, group in groups:
            kind = None
            if re.fullmatch(r"(to|alla|a)coda", text):
                kind = "to_coda"
            elif re.fullmatch(r"(ds|dalsegno)(al.*)?", text):
                kind, from_segno = "jump", True
            elif re.fullmatch(r"(dc|dacapo)(al.*)?", text):
                kind = "jump"
            elif text == "fine" and group[0]["text"].startswith("F"):
                kind = "fine"
            elif text == "coda" and group[0]["text"].startswith("C"):
                kind = "coda"
            if kind is None or place(page_no, group[0]["x0"], group[0]["y"]) is None:
                continue
            words = list(group)
            if kind == "jump":
                for other, more in groups:  # "al coda" può stare sulla riga sotto
                    size = group[0]["h"]
                    close = 0 < more[0]["y"] - group[0]["y"] < 2.5 * size and more[0]["x0"] < group[-1]["x1"] + size and more[-1]["x1"] > group[0]["x0"] - size
                    if close and re.fullmatch(r"al(la)?(coda|fine).*", other):
                        text += other
                        words += more
                ending = "coda" if "coda" in text else "fine" if "fine" in text else ending
            used.update(id(w) for w in words)
            near_text.append((kind, group))
            add(kind, begins_at(page_no, group[0]["x0"], group[0]["y"]) if kind == "coda" else ends_at(page_no, group))
        for sign in page.get("signs", []):
            beside = any(
                kind == "to_coda" and abs(g[0]["y"] - sign["y"]) < 2.5 * g[0]["h"]
                and g[0]["x0"] - 3 * g[0]["h"] < sign["x"] < g[-1]["x1"] + 3 * g[0]["h"]
                for kind, g in near_text
            )  # fmt: skip
            if not (sign["kind"] == "coda" and beside):
                add(sign["kind"], begins_at(page_no, sign["x"], sign["y"]))
    if not marks["jump"]:
        return used
    jump = max(marks["jump"])
    nav = {"jump": jump}
    before = [n for n in marks["segno"] if n <= jump]
    if before:
        nav["segno"] = before[0]
    elif from_segno:
        score.warn(jump, "C'è un D.S. ma non trovo il segno 𝄋: scrivi tu a quale battuta si torna")
    if ending != "fine":
        codas = sorted(set(marks["coda"]))
        leave = [n for n in marks["to_coda"] if n < jump]
        if not leave and len(codas) > 1 and codas[0] <= jump:
            leave = [codas[0] - 1]  # due simboli di coda e nessuna scritta: il primo è l'uscita
        if leave:
            nav["to_coda"] = leave[0]
            arrive = [n for n in codas if n > jump] or [n for n in codas if n > leave[0] + 1]
            # Se il simbolo non si legge, la coda è di solito subito dopo il D.S.
            nav["coda"] = arrive[0] if arrive else min(jump + 1, len(score.info) - 1)
        elif ending == "coda":
            score.warn(jump, "C'è un «al coda» ma non trovo il punto da cui saltare: scrivilo tu fra i ritorni")
    if ending == "fine" and marks["fine"]:
        nav["fine"] = marks["fine"][0]
    if "segno" in nav or not from_segno:
        score.navigation = nav
    return used


_NOTICE = re.compile(r"©|\(c\)|copyright", re.I)


def _too_many_words(words: list[dict], staff: dict) -> bool:
    """Una nota legale in fondo alla pagina ha molte più parole di quante se ne possano cantare su quel rigo."""
    columns: list[float] = []  # le note di uno stesso accordo contano una volta sola
    for x, _ in staff["heads"]:
        if not columns or x - columns[-1] > staff["unit"]:
            columns.append(x)
    return sum(len(LATIN.findall(w["text"])) > 1 for w in words) > max(12, 5 * len(columns))


def _place_lyrics(score: Score, pages: list[dict], systems: list, offsets: list[int], used_words: set[int]) -> None:
    rows: dict[int, list] = {}
    for system_no, (page_no, staves, slots, first, count) in enumerate(systems):
        page = pages[page_no]
        boxes = [c["diagram"]["box"] for c in page["chords"] if c["diagram"] and "box" in c["diagram"]]
        # Solo parole vere: l'OCR scambia accordi ribattuti e parentesi per caratteri di altri alfabeti
        words = [
            w for w in page["words"]
            if id(w) not in used_words and (LATIN.search(w["text"]) or w["text"].strip() in ("-", "–", "—", "_"))
            and not any(b[0] - (b[2] - b[0]) < (w["x0"] + w["x1"]) / 2 < b[2] + (b[2] - b[0]) and b[1] - 2 * (b[2] - b[0]) < w["y"] < b[3] for b in boxes)
        ]  # fmt: skip
        for position, (staff, slot) in enumerate(zip(staves, slots)):
            unit = staff["unit"]
            following = staves[position + 1] if position + 1 < len(staves) else None
            near = []
            # Sotto l'ultimo rigo può esserci la nota di copyright: da lì in giù non è più testo cantato
            notices = [w["y"] for w in page["words"] if _NOTICE.match(w["text"]) and w["y"] > line_y(staff, w["x0"], -1)]
            floor = min(notices) - 0.5 * unit if notices and following is None else float("inf")
            for word in words:
                if word["y"] > floor:
                    continue
                x = (word["x0"] + word["x1"]) / 2
                if word["x1"] < staff["grid"][0][0] + 5 * unit and len(LATIN.findall(word["text"])) > 1:
                    continue  # sotto la chiave non ci sono note: è l'8 della chiave di tenore o una macchia
                if not staff["grid"][0][0] - 2 * unit <= x <= staff["grid"][-1][0] + 2 * unit:
                    continue
                below = (word["y"] - line_y(staff, x, -1)) / unit
                limit = (line_y(following, x, 0) - line_y(staff, x, -1)) / unit if following else 11
                if not 0.8 < below < min(limit - 0.3, 14) or _NOT_LYRICS.match(word["text"].strip()):
                    continue
                near.append((below, word))
            if not near:
                continue
            # Le strofe stanno su righe diverse, a distanza circa costante dal pentagramma
            near.sort(key=lambda p: p[0])
            lines: list[list] = [[near[0]]]
            for item in near[1:]:
                if item[0] - sum(p[0] for p in lines[-1]) / len(lines[-1]) > 1.6:
                    lines.append([])
                lines[-1].append(item)
            for line in lines:
                line_words = [w for _, w in line]
                if following is None and _too_many_words(line_words, staff):
                    break
                # Righe di soli accordi, anche se l'OCR ne ha storpiato qualcuno
                names = sum(parse_chord(w["text"]) is not None for w in line_words)
                if names == len(line_words) or (names >= 3 and names >= 0.7 * len(line_words)):
                    continue
                if not any(LATIN.search(w["text"]) for w in line_words):
                    continue
                distance = sum(b for b, _ in line) / len(line)
                rows.setdefault(offsets[slot], []).append((system_no, line_words, first, count, unit, distance))
    if not rows:
        return
    weight = {p: sum(len(LATIN.findall(w["text"])) for _, ws, *_ in r for w in ws) for p, r in rows.items()}
    # Il testo cantato accompagna più sistemi; una scritta lunga in fondo alla pagina sta sotto uno solo
    main = max(weight, key=lambda p: (len({r[0] for r in rows[p]}), weight[p]))
    if weight[main] < 6:
        return

    def usual(part_no: int) -> float:
        distances = sorted(r[5] for r in rows[part_no])
        return distances[len(distances) // 2]

    # Più voci possono avere ciascuna il suo testo, scritto alla stessa distanza dal pentagramma
    score.lyrics_parts = sorted(p for p in rows if p == main or (weight[p] >= 6 and abs(usual(p) - usual(main)) < 2.5))
    for part_no in score.lyrics_parts:
        _sing(score, part_no, rows[part_no])


def _sing(score: Score, part_no: int, rows: list[tuple]) -> None:
    """Mette sotto le note di una parte le righe di testo trovate."""
    verse = 0
    last_system = None
    for system_no, words, first, count, unit, _ in rows:
        verse = verse + 1 if system_no == last_system else 1
        last_system = system_no
        syllables = _syllables(words)
        notes = lyric_notes(score, part_no, first, count)
        syllables = _split_wide_words(syllables, notes, unit)
        _match(syllables, notes, unit)
        used = {s["note"]: s for s in syllables if "note" in s}
        for index, syllable in used.items():
            text = syllable["text"]
            # Un punto prima di una nota senza sillaba è l'inizio della linea di prolungamento
            held = any(n.tie_start for n in notes[index].notes)
            if text.endswith(".") and (held or (index + 1 < len(notes) and index + 1 not in used)):
                text = text.rstrip(".")
            notes[index].lyrics[verse] = (_position(syllable), text)


def lyric_notes(score: Score, part_no: int, first: int, count: int) -> list[Event]:
    """Le note che possono avere una sillaba: quelle attaccate, una per istante."""
    notes = []
    for number in range(first, first + count):
        seen = set()
        for event in sorted(score.parts[part_no].measures[number], key=lambda e: (e.onset, e.voice)):
            if event.is_attack and event.onset not in seen:
                seen.add(event.onset)
                notes.append(event)
    return notes


def lyrics_to_text(notes: list[Event], verse: int) -> str:
    """Testo modificabile: una sillaba per nota, '_' = nota senza sillaba."""
    out = ""
    for event in notes:
        if verse not in event.lyrics:
            out += "_ " if not out.endswith("-") else "_-"
            continue
        kind, text = event.lyrics[verse]
        out += text.replace(" ", "~") + ("-" if kind in ("begin", "middle") else " ")
    return re.sub(r"( _)+ *$", "", out).strip() if out.strip(" _-") else ""


def text_to_lyrics(notes: list[Event], verse: int, text: str) -> int:
    """Inverso di lyrics_to_text. Restituisce quante sillabe sono rimaste senza nota."""
    for event in notes:
        event.lyrics.pop(verse, None)
    pieces = re.findall(r"[^\s-]+-?", text)
    joined = False
    for event, piece in zip(notes, pieces):
        more = piece.endswith("-")
        syllable = piece.rstrip("-").replace("~", " ")
        if syllable == "_":
            joined = joined and more
            continue
        kind = {(False, False): "single", (False, True): "begin", (True, True): "middle", (True, False): "end"}[(joined, more)]
        event.lyrics[verse] = (kind, syllable)
        joined = more
    return max(0, len(pieces) - len(notes))


# --- accordi ------------------------------------------------------------------------------------


def _with_first_fret(chord: dict | None, diagram: dict, words: list[dict]) -> dict:
    """Il diagramma con il tasto da cui parte: quello scritto accanto («5fr») o quello che dà le note dell'accordo."""
    if diagram["open"] or not diagram["dots"] or "box" not in diagram:
        return diagram
    x0, y0, x1, y1 = diagram["box"]
    width = x1 - x0
    written = None
    for word in words:
        match = re.fullmatch(r"(\d{1,2})\s*f[rt]?\.?", word["text"].strip(), re.I)
        if match and -0.1 * width < word["x0"] - x1 < 0.5 * width and y0 - 0.3 * width < word["y"] < y0 + 0.6 * width and 1 < int(match[1]) < 16:
            written = {**diagram, "first_fret": int(match[1])}
    if chord is None:
        return written or diagram

    def explains(candidate: dict) -> bool:
        root = (SEMITONES[(chord["bass"] or chord["root"])[0]] + ({"b": -1, "#": 1}.get(chord["bass"][1:], 0) if chord["bass"] else chord["alter"])) % 12
        return matches_diagram(chord, candidate) and lowest_pitch(candidate) == root

    if written and explains(written):
        return written
    if matches_diagram(chord, diagram):
        return diagram
    return next((c for c in ({**diagram, "first_fret": f} for f in range(2, 13)) if explains(c)), written or diagram)


def _moved(chord: dict, semitones: int) -> dict:
    """Un accordo con le stesse note spostate, da confrontare con un diagramma per chitarra accordata diversamente."""
    names = {v: k for k, v in SEMITONES.items()}

    def move(value: int) -> tuple[str, int]:
        value = (value + semitones) % 12
        return (names[value], 0) if value in names else (names[value - 1], 1)

    root, alter = move(SEMITONES[chord["root"]] + chord["alter"])
    bass = ""
    if chord["bass"]:
        step, sharp = move(SEMITONES[chord["bass"][0]] + {"b": -1, "#": 1}.get(chord["bass"][1:], 0))
        bass = step + "#" * sharp
    return {**chord, "root": root, "alter": alter, "bass": bass}


def _check_diagrams(score: Score) -> None:
    """Confronta nomi e diagrammi; se sono tutti spostati della stessa distanza è l'accordatura, non un errore."""
    pairs = [c for c in score.chords if c.chord and c.diagram]

    def fitting(shift: int) -> int:
        return sum(matches_diagram(_moved(c.chord, shift), c.diagram) for c in pairs)

    shift = 0
    if len(pairs) >= 4 and fitting(0) < 0.3 * len(pairs):
        best = max((1, 2, -1, -2, -3, -4, -5), key=fitting)
        if fitting(best) >= 0.7 * len(pairs):
            shift = best
            how = f"accordata {shift} semiton{'o' if shift == 1 else 'i'} sotto" if shift > 0 else f"con il capotasto al {-shift}° tasto"
            score.warn(None, f"I diagrammi degli accordi sono per una chitarra {how}: li ho lasciati come stampati")
    for symbol in pairs:
        if matches_diagram(_moved(symbol.chord, shift), symbol.diagram):
            continue
        lost = {**symbol.chord, "kind": "°"}
        if not symbol.chord["kind"] and matches_diagram(_moved(lost, shift), symbol.diagram):
            symbol.chord = lost  # il cerchietto di «Bb°» è così piccolo che spesso non si legge
            score.warn(symbol.measure, f"Accordo «{chord_label(lost)}»: il ° l'ho ricavato dal diagramma, controllalo")
        else:
            score.warn(symbol.measure, f"Il diagramma non corrisponde al nome dell'accordo «{symbol.text or chord_label(symbol.chord)}»: controllalo")


def _place_chords(score: Score, pages: list[dict], systems: list, offsets: list[int]) -> None:
    for page_no, page in enumerate(pages):
        rows = [s for s in systems if s[0] == page_no]
        for item in page["chords"]:
            x, y = item["x"], item["y"]
            below = [s for s in rows if line_y(s[1][0], x, 0) + 2 * s[1][0]["unit"] > y]
            if not below:
                continue
            _, staves, slots, first, count = min(below, key=lambda s: line_y(s[1][0], x, 0))
            unit = staves[0]["unit"]
            options = []
            for number in range(first, first + count):
                for part in score.parts:
                    for event in part.measures[number]:
                        if event.x is None or event.grace:
                            continue
                        if not event.notes and event.dur == score.info[number].length:
                            continue  # la pausa intera è al centro della battuta, non all'inizio
                        on_beat = event.onset.denominator == 1
                        penalty = 0 if event.onset == 0 else 0.7 if on_beat else 2.0
                        options.append((abs(event.x - x) / unit + penalty, number, event.onset))
            if options:
                _, number, onset = min(options)
            else:
                box = [score.info[n].box for n in range(first, first + count)]
                number = first + min(range(count), key=lambda k: 0 if box[k][1] <= x <= box[k][3] else 1)
                onset = F(0)
            diagram = item["diagram"] and _with_first_fret(item["chord"], item["diagram"], page["words"])
            score.chords.append(ChordSymbol(number, onset, item["chord"], diagram, item["text"]))
            if item["chord"] is None:
                score.warn(number, "C'è un diagramma di accordo di cui non leggo il nome: scrivilo tu nell'elenco degli accordi")
            elif item.get("unsure"):
                score.warn(number, f"Accordo «{chord_label(item['chord'])}»: il diagramma non si legge e il nome è incerto, controllalo")
    _check_diagrams(score)
    score.chords.sort(key=lambda c: (c.measure, c.beat))
    names = [c.text for c in score.chords if c.chord]
    score.italian = 2 * sum(bool(re.match("do|re|mi|fa|sol|la|si", name, re.I)) for name in names) > len(names)


_ITALIAN_NAMES = dict(zip("CDEFGAB", ("Do", "Re", "Mi", "Fa", "Sol", "La", "Si")))


def chord_label(chord: dict | None, italian: bool = False) -> str:
    if not chord:
        return ""
    alter = {-1: "b", 1: "#"}.get(chord["alter"], "")
    names = _ITALIAN_NAMES if italian else {}
    bass = chord["bass"]
    root = names.get(chord["root"], chord["root"])
    return root + alter + chord["kind"] + (f"/{names.get(bass[0], bass[0])}{bass[1:]}" if bass else "")


# Nome sullo spartito -> suono General MIDI
_PROGRAMS = [
    (r"piccolo|ottavino", 72), (r"flute|flauto", 73), (r"english horn|corno inglese", 69), (r"oboe", 68), (r"clarin", 71),
    (r"bassoon|fagott", 70), (r"horn|corn[oi]", 60), (r"trumpet|tromb[ae]\b", 56), (r"trombone", 57), (r"tuba", 58), (r"sax", 65),
    (r"viola", 41), (r"violoncell|cello", 42), (r"violin", 40), (r"double ?bass|contrabbasso", 43), (r"guitar|chitarra", 25),
    (r"organ", 19), (r"voice|vocal|voce|canto|coro|choir|sopran|alto|tenor|bariton", 53),
]  # fmt: skip


def _printed_name(label: str) -> str:
    """Il nome dello strumento se è scritto per esteso; le abbreviazioni non dicono abbastanza."""
    return label if any(len(w) >= 4 for w in _words_of(label)) else ""


def _name_parts(score: Score, layout: list[dict], offsets: list[int]) -> None:
    has_diagrams = any(c.diagram for c in score.chords)
    loose = [o for o, s in zip(offsets, layout) if not s["grand"]]
    number = 1
    names = {o: _printed_name(s["label"]) for o, s in zip(offsets, layout) if not s["grand"]}
    choir = any(re.search(r"sopran|tenor", name, re.I) for name in names.values())
    repeated = Counter(names.values())
    given: Counter = Counter()
    for index in loose:
        part = score.parts[index]
        name = names[index]
        if name and not re.search(r"guitar|chitarra", name, re.I):
            given[name] += 1
            part.name = f"{name} {given[name]}" if repeated[name] > 1 else name
            singer = index in score.lyrics_parts or (choir and re.fullmatch(r"bass|basso|bassi", name, re.I))
            part.program = 53 if singer else next((program for word, program in _PROGRAMS if re.search(word, name, re.I)), 0)
            continue
        if index in score.lyrics_parts:
            voice = score.lyrics_parts.index(index) + 1
            part.name, part.program = "Voce" if len(score.lyrics_parts) == 1 else f"Voce {voice}", 53
        elif has_diagrams and part.clefs[0].startswith("G2") and _polyphonic(part):
            part.name, part.program = "Chitarra", 25
            if part.clefs[0] == "G2":
                # La chitarra si scrive un'ottava sopra il suono reale
                part.transpose = -12
        else:
            part.name = "Strumento" if len(loose) == 1 else f"Strumento {number}"
            number += 1


def _polyphonic(part: Part) -> bool:
    return any(len({e.voice for e in events if e.notes}) > 1 or any(len(e.notes) > 1 for e in events) for events in part.measures)
