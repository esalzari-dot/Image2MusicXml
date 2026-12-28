"""Scrive il formato nativo di MuseScore (3.x, che anche MuseScore 4 apre).

Non passa da MusicXML perché quel formato non distingue "corda senza segno" da "corda
da non suonare": MuseScore aggiungerebbe delle X che sullo spartito non ci sono.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from fractions import Fraction as F
from pathlib import Path

from .notation import TYPES, ties, tuplet_groups, voices
from .score import ChordSymbol, Event, Part, Score

_CLEFS = {
    "G2": "G", "G2_8vb": "G8vb", "G2_8va": "G8va", "G1": "G1", "F4": "F", "F4_8vb": "F8vb", "F4_8va": "F8va",
    "F3": "F_B", "F5": "F_C", "C1": "C1", "C2": "C2", "C3": "C3", "C4": "C4", "C5": "C5", "TAB": "TAB",
}  # fmt: skip
_FIFTHS = {"F": 13, "C": 14, "G": 15, "D": 16, "A": 17, "E": 18, "B": 19}


def _add(parent: ET.Element, tag: str, text: object = None, /, **attributes: str) -> ET.Element:
    element = ET.SubElement(parent, tag, attributes)
    if text is not None:
        element.text = str(text)
    return element


def _tpc(step: str, alter: int) -> int:
    return _FIFTHS[step] + 7 * alter


def _whole(value: F) -> str:
    value /= 4
    return f"{value.numerator}/{value.denominator}"


def _jump(voice: ET.Element, distance: F) -> None:
    _add(_add(voice, "location"), "fractions", _whole(distance))


def _staff_definition(parent: ET.Element, staff_id: int, part: Part) -> None:
    staff = _add(parent, "Staff", id=str(staff_id))
    if part.tab:
        kind = _add(staff, "StaffType", group="tablature")
        for tag, value in (
            ("name", "tab6StrCommon"), ("lines", len(part.tuning)), ("lineDistance", 1.5), ("timesig", 0), ("durations", 0),
            ("durationFontName", "MuseScore Tab Modern"), ("durationFontSize", 15), ("durationFontY", 0),
            ("fretFontName", "MuseScore Tab Serif"), ("fretFontSize", 9), ("fretFontY", 0), ("linesThrough", 0),
            ("minimStyle", 1), ("onLines", 1), ("showRests", 0), ("stemsDown", 1), ("stemsThrough", 0),
            ("upsideDown", 0), ("useNumbers", 1),
        ):  # fmt: skip
            _add(kind, tag, value)
    else:
        _add(_add(staff, "StaffType", group="pitched"), "name", "stdNormal")


def _part(score_element: ET.Element, first_id: int, staves: list[Part]) -> None:
    part = _add(score_element, "Part")
    for i, staff in enumerate(staves):
        _staff_definition(part, first_id + i, staff)
    if len(staves) > 1:
        first = part.find("Staff")
        _add(first, "bracket", type="1", span=str(len(staves)), col="0")
        _add(first, "barLineSpan", len(staves) - 1)
    lead = staves[0]
    _add(part, "trackName", lead.name)
    instrument = _add(part, "Instrument")
    _add(instrument, "longName", lead.name)
    _add(instrument, "shortName", "TAB" if lead.tab else lead.name[:3] + ".")
    _add(instrument, "trackName", lead.name)
    if lead.tab:
        strings = _add(instrument, "StringData")
        _add(strings, "frets", 24)
        for midi in lead.tuning:
            _add(strings, "string", midi + lead.capo)
    channel = _add(instrument, "Channel")
    _add(channel, "program", value=str(lead.program))
    _add(channel, "synti", "Fluid")
    if lead.silent:
        _add(channel, "mute", 1)


def _diagram(voice: ET.Element, diagram: dict) -> None:
    outer = _add(voice, "FretDiagram")
    _add(outer, "mag", 1.4)
    offset = diagram.get("first_fret", 1) - 1
    if offset:
        _add(outer, "fretOffset", offset)
    _add(outer, "frets", diagram["frets"])
    inner = _add(outer, "fretDiagram")
    for string in range(6):
        dots = [f for s, f in diagram["dots"] if s == string]
        marker = "circle" if string in diagram["open"] else "cross" if string in diagram["muted"] else None
        if not dots and marker is None:
            continue  # corda senza segni sullo spartito: resta senza segni
        element = _add(inner, "string", no=str(string))
        if marker:
            _add(element, "marker", marker)
        for fret in dots:
            _add(element, "dot", "normal", fret=str(fret))
    if diagram.get("barre"):
        first, last, fret = diagram["barre"]
        _add(inner, "barre", fret, start=str(first), end=str(last))


def _chord_symbol(voice: ET.Element, symbol: ChordSymbol) -> None:
    if symbol.diagram:
        _diagram(voice, symbol.diagram)
    chord = symbol.chord
    if chord:
        harmony = _add(voice, "Harmony")
        _add(harmony, "root", _tpc(chord["root"], chord["alter"]))
        if chord["kind"]:
            _add(harmony, "name", chord["kind"])
        if chord["bass"]:
            alter = {"b": -1, "#": 1}.get(chord["bass"][1:], 0)
            _add(harmony, "base", _tpc(chord["bass"][0], alter))


def _spanner_end(parent: ET.Element, side: str, here: tuple, there: tuple) -> None:
    location = _add(_add(parent, side), "location")
    if there[2] != here[2]:
        _add(location, "voices", there[2] - here[2])
    if there[0] != here[0]:
        _add(location, "measures", there[0] - here[0])
    if there[1] != here[1]:
        _add(location, "fractions", _whole(there[1] - here[1]))


def _event(voice: ET.Element, event: Event, number: int, part: Part, links: dict, length: F, alone: bool) -> None:
    if not event.notes:
        rest = _add(voice, "Rest")
        if event.hidden:
            _add(rest, "visible", 0)
        if alone:
            _add(rest, "durationType", "measure")
            _add(rest, "duration", _whole(length))
            return
        if event.dots:
            _add(rest, "dots", event.dots)
        _add(rest, "durationType", TYPES.get(event.base, "quarter"))
        return
    chord = _add(voice, "Chord")
    if event.dots:
        _add(chord, "dots", event.dots)
    _add(chord, "durationType", TYPES.get(event.base, "quarter"))
    for verse, (kind, text) in sorted(event.lyrics.items()):
        lyrics = _add(chord, "Lyrics")
        if verse > 1:
            _add(lyrics, "no", verse - 1)
        if kind != "single":
            _add(lyrics, "syllabic", kind)
        _add(lyrics, "text", text)
    if event.grace:
        _add(chord, "grace16" if event.base <= F(1, 4) else "acciaccatura")
    here = (number, event.onset, event.voice)
    for note in event.notes:
        element = _add(chord, "Note")
        link = links.get(id(note), {})
        for side in ("prev", "next"):
            if side in link:
                spanner = _add(element, "Spanner", type="Tie")
                if side == "next":
                    _add(spanner, "Tie")
                _spanner_end(spanner, side, here, link[side])
        _add(element, "pitch", note.midi)
        _add(element, "tpc", _tpc(note.step, note.alter))
        if part.tab:
            _add(element, "fret", note.fret)
            _add(element, "string", len(part.tuning) - 1 - note.string)


def _navigation(measure: ET.Element, number: int, nav: dict[str, int]) -> None:
    """Segno, coda e ritorni: MuseScore li segue anche nell'ascolto."""
    for key, style, text, label in (
        ("segno", "Repeat Text Left", "segno", "segno"),
        ("coda", "Repeat Text Left", "coda", "codab"),
        ("to_coda", "Repeat Text Right", None, "coda"),
        ("fine", "Repeat Text Right", None, "fine"),
    ):
        if nav.get(key) == number:
            marker = _add(measure, "Marker")
            _add(marker, "style", style)
            if text:
                _add(_add(marker, "text"), "sym", text)
            else:
                _add(marker, "text", "To Coda" if key == "to_coda" else "Fine")
            _add(marker, "label", label)
    if nav.get("jump") == number:
        end = "coda" if "coda" in nav else "fine" if "fine" in nav else "end"
        jump = _add(measure, "Jump")
        _add(jump, "style", "Repeat Text Right")
        _add(jump, "text", ("D.S." if "segno" in nav else "D.C.") + {"coda": " al Coda", "fine": " al Fine", "end": ""}[end])
        _add(jump, "jumpTo", "segno" if "segno" in nav else "start")
        _add(jump, "playUntil", end)
        _add(jump, "continueAt", "codab" if end == "coda" else "")


def _staff(score_element: ET.Element, staff_id: int, part: Part, score: Score, first: bool) -> None:
    staff = _add(score_element, "Staff", id=str(staff_id))
    if first and score.title:
        box = _add(staff, "VBox")
        _add(box, "height", 10)
        text = _add(box, "Text")
        _add(text, "style", "Title")
        _add(text, "text", score.title)
    links = ties(score, part)
    for number, info in enumerate(score.info):
        measure = _add(staff, "Measure")
        if info.length != F(info.time[0] * 4, info.time[1]):
            measure.set("len", _whole(info.length))
        if first and number + 1 < len(score.info) and score.info[number + 1].system != info.system:
            _add(_add(measure, "LayoutBreak"), "subtype", "line")
        if info.repeat_start:
            _add(measure, "startRepeat")
        if info.repeat_end:
            _add(measure, "endRepeat", 2)
        if first:
            _navigation(measure, number, score.navigation)
        for index, own in enumerate(voices(part.measures[number])):
            voice = _add(measure, "voice")
            chords: list[ChordSymbol] = []
            if index == 0:
                _head(voice, part, number, score, first)
                if first:
                    chords = sorted((c for c in score.chords if c.measure == number), key=lambda c: c.beat)
            groups = tuplet_groups(own)
            for event in own:
                while chords and chords[0].beat < event.onset + event.dur:
                    distance = chords[0].beat - event.onset
                    if distance:
                        _jump(voice, distance)
                    _chord_symbol(voice, chords.pop(0))
                    if distance:
                        _jump(voice, -distance)
                group = groups.get(id(event))
                if group and group[0]:
                    tuplet = _add(voice, "Tuplet")
                    _add(tuplet, "normalNotes", event.normal)
                    _add(tuplet, "actualNotes", event.actual)
                    _add(tuplet, "baseNote", TYPES.get(group[2], "eighth"))
                    text = _add(tuplet, "Number")
                    _add(text, "style", "Tuplet")
                    _add(text, "text", event.actual)
                alone = len(own) == 1 and event.dur == info.length
                _event(voice, event, number, part, links, info.length, alone)
                if group and group[1]:
                    _add(voice, "endTuplet")
            if first and index == 0 and info.volta and number + 1 == len(score.info):
                # Un finale che arriva in fondo al brano si chiude qui: non c'è una battuta successiva
                begin = number
                while begin and score.info[begin - 1].volta == info.volta:
                    begin -= 1
                location = _add(_add(_add(voice, "Spanner", type="Volta"), "prev"), "location")
                if begin != number:
                    _add(location, "measures", begin - number)
                _add(location, "fractions", f"-{_whole(info.length)}")


def _head(voice: ET.Element, part: Part, number: int, score: Score, first: bool) -> None:
    info = score.info[number]
    if number in part.clefs:
        clef = _add(voice, "Clef")
        name = _CLEFS.get(part.clefs[number], "G")
        _add(clef, "concertClefType", name)
        _add(clef, "transposingClefType", name)
    if info.show_key or number == 0:
        _add(_add(voice, "KeySig"), "accidental", info.key)
    if info.show_time or number == 0:
        time = _add(voice, "TimeSig")
        _add(time, "sigN", info.time[0])
        _add(time, "sigD", info.time[1])
    if number == 0 and first:
        tempo = _add(voice, "Tempo")
        _add(tempo, "tempo", round(score.tempo / 60, 6))
        _add(tempo, "followText", 1)
        text = _add(tempo, "text")
        symbol = _add(text, "sym", "metNoteQuarterUp")
        symbol.tail = f" = {score.tempo:g}"
    if first and info.volta:
        begins = number == 0 or score.info[number - 1].volta != info.volta
        if begins:
            last = number
            while last + 1 < len(score.info) and score.info[last + 1].volta == info.volta:
                last += 1
            spanner = _add(voice, "Spanner", type="Volta")
            volta = _add(spanner, "Volta")
            _add(volta, "endHookType", 1)
            _add(volta, "beginText", f"{info.volta}.")
            _add(volta, "endings", info.volta)
            location = _add(_add(spanner, "next"), "location")
            if last + 1 < len(score.info):
                _add(location, "measures", last + 1 - number)
            else:  # chiuso in fondo all'ultima battuta, vedi _staff
                if last != number:
                    _add(location, "measures", last - number)
                _add(location, "fractions", _whole(score.info[last].length))
    if first and number and score.info[number - 1].volta and score.info[number - 1].volta != info.volta:
        back = number - 1
        while back and score.info[back - 1].volta == score.info[number - 1].volta:
            back -= 1
        spanner = _add(voice, "Spanner", type="Volta")
        _add(_add(_add(spanner, "prev"), "location"), "measures", back - number)


def score_xml(score: Score) -> bytes:
    root = ET.Element("museScore", version="3.01")
    _add(root, "programVersion", "3.2.3")
    element = _add(root, "Score")
    _add(element, "Division", 480)
    style = _add(element, "Style")
    for tag, value in (
        ("pageWidth", 8.27), ("pageHeight", 11.69), ("pagePrintableWidth", 7.4803),
        ("pageEvenLeftMargin", 0.393701), ("pageOddLeftMargin", 0.393701), ("fretNumMag", 2), ("Spatium", 1.3),
    ):  # fmt: skip
        _add(style, tag, value)
    if score.italian:
        _add(style, "useStandardNoteNames", 0)
        _add(style, "useSolfeggioNoteNames", 1)
    if score.title:
        _add(element, "metaTag", score.title, name="workTitle")
    staff_id, i = 1, 0
    while i < len(score.parts):
        count = 2 if score.parts[i].brace_with_next else 1
        _part(element, staff_id, score.parts[i : i + count])
        staff_id += count
        i += count
    for number, part in enumerate(score.parts):
        _staff(element, number + 1, part, score, number == 0)
    ET.indent(root)
    # I segni dentro <text> non vanno spezzati da rientri
    return ET.tostring(root, encoding="UTF-8", xml_declaration=True)


def write_mscz(score: Score, path: Path) -> None:
    name = "spartito.mscx"
    container = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<container>\n  <rootfiles>\n'
        f'    <rootfile full-path="{name}"/>\n  </rootfiles>\n</container>\n'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("META-INF/container.xml", container)
        archive.writestr(name, score_xml(score))
