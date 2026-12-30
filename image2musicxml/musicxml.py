"""Scrive MusicXML 3.1, leggibile da MuseScore e da quasi tutti i programmi di notazione."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from fractions import Fraction as F
from pathlib import Path

from .notation import TYPES, chord_kind, tuplet_groups, voices
from .score import SEMITONES, ChordSymbol, Event, MeasureInfo, Part, Score

DIVISIONS = 3360  # divisibile per 3, 5 e 7: i gruppi irregolari restano esatti


def _add(parent: ET.Element, tag: str, text: object = None, /, **attributes: str) -> ET.Element:
    element = ET.SubElement(parent, tag, {k.replace("_", "-"): v for k, v in attributes.items()})
    if text is not None:
        element.text = str(text)
    return element


def _ticks(value: F) -> int:
    return round(value * DIVISIONS)


def _spell(midi: int) -> tuple[str, int, int]:
    for step, alter in (("C", 0), ("D", 0), ("E", 0), ("F", 0), ("G", 0), ("A", 0), ("B", 0), ("C", 1), ("E", -1), ("F", 1), ("A", -1), ("B", -1)):
        if (SEMITONES[step] + alter) % 12 == midi % 12:
            return step, alter, midi // 12 - 1
    raise ValueError(midi)


def _attributes(measure: ET.Element, part: Part, number: int, info: MeasureInfo) -> None:
    clef = part.clefs.get(number)
    if number and not clef and not info.show_key and not info.show_time:
        return
    attributes = _add(measure, "attributes")
    if number == 0:
        _add(attributes, "divisions", DIVISIONS)
    if number == 0 or info.show_key:
        _add(_add(attributes, "key"), "fifths", info.key)
    if number == 0 or info.show_time:
        time = _add(attributes, "time")
        _add(time, "beats", info.time[0])
        _add(time, "beat-type", info.time[1])
    if clef == "TAB":
        element = _add(attributes, "clef")
        _add(element, "sign", "TAB")
        _add(element, "line", 5)
        details = _add(attributes, "staff-details")
        _add(details, "staff-lines", len(part.tuning))
        for line, midi in enumerate(part.tuning, 1):
            step, alter, octave = _spell(midi)
            tuning = _add(details, "staff-tuning", line=str(line))
            _add(tuning, "tuning-step", step)
            if alter:
                _add(tuning, "tuning-alter", alter)
            _add(tuning, "tuning-octave", octave)
        if part.capo:
            _add(details, "capo", part.capo)
    elif clef:
        element = _add(attributes, "clef")
        _add(element, "sign", clef[0])
        _add(element, "line", clef[1])
        if clef.endswith(("8vb", "8va")):
            _add(element, "clef-octave-change", -1 if clef.endswith("8vb") else 1)


def _harmony(measure: ET.Element, symbol: ChordSymbol, now: F) -> None:
    chord = symbol.chord
    if not chord and not symbol.diagram:
        return
    harmony = _add(measure, "harmony", print_frame="yes" if symbol.diagram else "no")
    if chord:
        root = _add(harmony, "root")
        _add(root, "root-step", chord["root"])
        if chord["alter"]:
            _add(root, "root-alter", chord["alter"])
        _add(harmony, "kind", chord_kind(chord["kind"]), text=chord["kind"])
        if chord["bass"]:
            bass = _add(harmony, "bass")
            _add(bass, "bass-step", chord["bass"][0])
            if len(chord["bass"]) > 1:
                _add(bass, "bass-alter", -1 if chord["bass"][1] in "b♭" else 1)
    else:
        _add(harmony, "function", "")
        _add(harmony, "kind", "none", text="")
    diagram = symbol.diagram
    if diagram:
        frame = _add(harmony, "frame")
        _add(frame, "frame-strings", 6)
        _add(frame, "frame-frets", diagram["frets"])
        offset = diagram.get("first_fret", 1) - 1
        if offset:
            _add(frame, "first-fret", offset + 1)
        marks = [(s, f + offset) for s, f in diagram["dots"]] + [(s, 0) for s in diagram["open"]]
        barre = diagram.get("barre")
        for string, fret in sorted(marks):
            element = _add(frame, "frame-note")
            _add(element, "string", 6 - string)
            _add(element, "fret", fret)
            if barre and fret == barre[2] + offset and string in barre[:2]:
                _add(element, "barre", type="start" if string == barre[0] else "stop")
    if symbol.beat != now:
        _add(harmony, "offset", _ticks(symbol.beat - now))


_SIGNS = {-2: "flat-flat", -1: "flat", 0: "natural", 1: "sharp", 2: "double-sharp"}


def _accidentals(events: list[Event], key: int) -> dict[int, str]:
    """Le alterazioni da scrivere davanti alle note: id(nota) -> segno. MuseScore le ricava da solo, altri programmi no."""
    altered = "FCGDAEB"[:key] if key > 0 else "BEADGCF"[: -key] if key < 0 else ""
    now: dict[tuple[str, int], int] = {}
    signs = {}
    for event in sorted(events, key=lambda e: (e.onset, not e.grace, e.voice)):
        for note in event.notes:
            place = (note.step, note.octave)
            usual = (1 if key > 0 else -1) if note.step in altered else 0
            if note.tie_stop or now.get(place, usual) == note.alter:
                continue
            now[place] = note.alter
            signs[id(note)] = _SIGNS.get(note.alter, "natural")
    return signs


def _note(measure: ET.Element, event: Event, voice: int, part: Part, tuplet: tuple[bool, bool, F] | None, signs: dict[int, str]) -> None:
    for index, note in enumerate(event.notes or [None]):
        element = _add(measure, "note")
        if event.hidden and note is None:
            element.set("print-object", "no")
        if event.grace:
            _add(element, "grace")
        if index:
            _add(element, "chord")
        if note is None:
            _add(element, "rest")
        else:
            pitch = _add(element, "pitch")
            _add(pitch, "step", note.step)
            if note.alter:
                _add(pitch, "alter", note.alter)
            _add(pitch, "octave", note.octave)
        if not event.grace:
            _add(element, "duration", _ticks(event.dur))
        if note is not None:
            for kind, wanted in (("stop", note.tie_stop), ("start", note.tie_start)):
                if wanted:
                    _add(element, "tie", type=kind)
        _add(element, "voice", voice)
        _add(element, "type", TYPES.get(event.base, "quarter"))
        for _ in range(event.dots):
            _add(element, "dot")
        if id(note) in signs:
            _add(element, "accidental", signs[id(note)])
        if event.actual != 1:
            modification = _add(element, "time-modification")
            _add(modification, "actual-notes", event.actual)
            _add(modification, "normal-notes", event.normal)
        notations = ET.Element("notations")
        if note is not None:
            for kind, wanted in (("stop", note.tie_stop), ("start", note.tie_start)):
                if wanted:
                    _add(notations, "tied", type=kind)
        if tuplet and index == 0:
            for kind, wanted in (("start", tuplet[0]), ("stop", tuplet[1])):
                if wanted:
                    _add(notations, "tuplet", type=kind)
        if part.tab and note is not None:
            technical = _add(notations, "technical")
            _add(technical, "string", len(part.tuning) - note.string)
            _add(technical, "fret", note.fret)
        if len(notations):
            element.append(notations)
        if index == 0:
            for verse, (kind, text) in sorted(event.lyrics.items()):
                lyric = _add(element, "lyric", number=str(verse))
                _add(lyric, "syllabic", kind)
                _add(lyric, "text", text)


def _measure_events(measure: ET.Element, part: Part, events: list[Event], info: MeasureInfo, chords: list[ChordSymbol]) -> None:
    waiting = sorted(chords, key=lambda c: c.beat)
    signs = {} if part.tab else _accidentals(events, info.key)
    for number, own in enumerate(voices(events)):
        if number:
            _add(_add(measure, "backup"), "duration", _ticks(info.length))
        groups = tuplet_groups(own)
        for event in own:
            while waiting and number == 0 and waiting[0].beat < event.onset + event.dur:
                _harmony(measure, waiting.pop(0), event.onset)
            full = len(own) == 1 and not event.notes
            _note(measure, event, number + 1, part, groups.get(id(event)), signs)
            if full:
                measure.findall("note")[-1].find("rest").set("measure", "yes")


def write_musicxml(score: Score, path: Path) -> None:
    root = ET.Element("score-partwise", version="3.1")
    if score.title:
        _add(_add(root, "work"), "work-title", score.title)
    part_list = _add(root, "part-list")
    group = 0
    for i, part in enumerate(score.parts, 1):
        if part.brace_with_next:
            group += 1
            element = _add(part_list, "part-group", type="start", number=str(group))
            _add(element, "group-symbol", "brace")
        entry = _add(part_list, "score-part", id=f"P{i}")
        _add(entry, "part-name", part.name)
        _add(_add(entry, "score-instrument", id=f"P{i}-I1"), "instrument-name", part.name)
        midi = _add(entry, "midi-instrument", id=f"P{i}-I1")
        _add(midi, "midi-channel", (i - 1) % 9 + 1)
        _add(midi, "midi-program", part.program + 1)
        if part.silent:
            _add(midi, "volume", 0)
        if i > 1 and score.parts[i - 2].brace_with_next:
            _add(part_list, "part-group", type="stop", number=str(group))
    for i, part in enumerate(score.parts, 1):
        element = _add(root, "part", id=f"P{i}")
        for number, info in enumerate(score.info):
            measure = _add(element, "measure", number=str(number + 1))
            if number and info.system != score.info[number - 1].system:
                _add(measure, "print", new_system="yes")
            _attributes(measure, part, number, info)
            volta_start = info.volta and (number == 0 or score.info[number - 1].volta != info.volta)
            volta_end = info.volta and (number + 1 == len(score.info) or score.info[number + 1].volta != info.volta)
            if info.repeat_start or volta_start:
                bar = _add(measure, "barline", location="left")
                if info.repeat_start:
                    _add(bar, "bar-style", "heavy-light")
                if volta_start:
                    _add(bar, "ending", number=str(info.volta), type="start")
                if info.repeat_start:
                    _add(bar, "repeat", direction="forward")
            if number == 0 and i == 1:
                direction = _add(measure, "direction", placement="above")
                metronome = _add(_add(direction, "direction-type"), "metronome")
                _add(metronome, "beat-unit", "quarter")
                _add(metronome, "per-minute", f"{score.tempo:g}")
                _add(direction, "sound", tempo=f"{score.tempo:g}")
            nav = score.navigation if i == 1 else {}
            for key in ("segno", "coda"):
                if nav.get(key) == number:
                    direction = _add(measure, "direction", placement="above")
                    _add(_add(direction, "direction-type"), key)
                    _add(direction, "sound", **{key: key})
            chords = [c for c in score.chords if c.measure == number] if i == 1 else []
            _measure_events(measure, part, part.measures[number], info, chords)
            back = "D.S." if "segno" in nav else "D.C."
            until = " al Coda" if "coda" in nav else " al Fine" if "fine" in nav else ""
            jump = {"dalsegno": "segno"} if "segno" in nav else {"dacapo": "yes"}
            for key, words, sound in (("to_coda", "To Coda", {"tocoda": "coda"}), ("fine", "Fine", {"fine": "yes"}), ("jump", back + until, jump)):
                if nav.get(key) == number:
                    direction = _add(measure, "direction", placement="above")
                    _add(_add(direction, "direction-type"), "words", words)
                    _add(direction, "sound", **sound)
            if info.repeat_end or volta_end:
                bar = _add(measure, "barline", location="right")
                if info.repeat_end:
                    _add(bar, "bar-style", "light-heavy")
                if volta_end:
                    _add(bar, "ending", number=str(info.volta), type="stop")
                if info.repeat_end:
                    _add(bar, "repeat", direction="backward")
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
