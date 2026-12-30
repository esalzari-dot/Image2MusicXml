"""Partiture con molti strumenti: nomi dei pentagrammi, traspositori, diagrammi più avanti sul manico."""

import xml.etree.ElementTree as ET

import pytest

from image2musicxml.convert import write_all
from image2musicxml.reader import parse_chord
from image2musicxml.score import build_score, chord_label
from test_score import BAR, DIAGRAM, HEAD, JOIN, WHOLE, n, page, r, sign, staff, word


def named(label, tokens, top=100, **more):
    return {**staff(tokens, top, **more), "label": label}


def key(fifths, clef="G2"):
    return [sign(f"clef_{clef}"), sign(f"keySignature_{fifths}"), sign("timeSignature4/4")]


def pitches(part, measure=0):
    return [note.midi for e in part.measures[measure] for note in e.notes]


def test_abbreviations_put_each_staff_in_its_part():
    names = ["Oboe", "Oboe", "Voice", "Soprano", "Alto"]
    complete = [named(name, HEAD + WHOLE, 100 + 100 * i) for i, name in enumerate(names)]
    reduced = [named(a, [sign("clef_G2"), n("1", p), BAR], 700 + 100 * i) for i, (a, p) in enumerate((("V.", "D4"), ("S.", "E4"), ("A.", "F4")))]
    score = build_score([page(complete, reduced)])
    assert [p.name for p in score.parts] == ["Oboe 1", "Oboe 2", "Voice", "Soprano", "Alto"]
    assert [pitches(p, 1) for p in score.parts] == [[], [], [62], [64], [65]]


def test_transposing_instruments_sound_right():
    staves = [
        named("Flute", key(-4) + [n("1", "A4", "b"), BAR]),
        named("Clarinet in Bb", key(-2) + [n("1", "B4", "b"), BAR], 200),
        named("Horn in F", key(-3) + [n("1", "E5", "b"), BAR], 300),
        named("B. Clarinet in Bb", key(-2) + [n("1", "B4", "b"), BAR], 400),
    ]
    score = build_score([page(staves)])
    assert score.info[0].key == -4
    assert [pitches(p) for p in score.parts] == [[68], [68], [68], [56]]
    assert {(note.step, note.alter) for p in score.parts for note in p.measures[0][0].notes} == {("A", -1)}


def test_a_misread_key_does_not_transpose_a_voice():
    score = build_score([page([named("Soprano", key(-4) + WHOLE), named("Alto", key(-3) + WHOLE, 200), named("Tenor", key(-4) + WHOLE, 300)])])
    assert [pitches(p) for p in score.parts] == [[60], [60], [60]]


def test_piano_found_only_later_keeps_both_hands():
    both = key(0)[:2] + [sign("timeSignature4/4"), n("1", "C5"), JOIN, n("1", "C3", position="lower"), BAR]
    score = build_score([page([staff(HEAD + WHOLE), staff(HEAD + WHOLE, 200)]), page([staff(both, grand=True)])])
    assert len(score.parts) == 4
    assert [pitches(p, 1) for p in score.parts] == [[], [], [72], [48]]
    assert any("altro brano" in w["text"] for w in score.warnings)


def test_octave_sign_ends_at_loco_and_at_the_end_of_the_line():
    octave = ["octaveShift_8va", "_", "_", "_", "_", "upper", 150, 60]
    first = HEAD + [octave, n("1", "C5", x=200), BAR, n("2", "C5", x=600), n("2", "D5", x=800), BAR]
    second = [sign("clef_G2"), n("1", "C5", x=300), BAR]
    with_loco = build_score([page([staff(first)], words=[word("loco", 590, 60)])]).parts[0]
    assert [pitches(with_loco, m) for m in (0, 1)] == [[84], [72, 74]]
    without = build_score([page([staff(first)], [staff(second, 400)])]).parts[0]
    assert pitches(without, 1) == [84, 86] and pitches(without, 2) == [72]


def test_held_note_with_later_entries_and_rests():
    held = [n("1", "G4", x=200), JOIN, n("1", "D5"), n("4", "B4", x=400), n("4", "A4", x=600), n("4", "B4", x=800), BAR]
    score = build_score([page([staff(HEAD + held + [r("2."), BAR])])])
    assert not score.warnings and [i.length for i in score.info] == [4, 4]
    assert sorted((e.onset, e.dur) for e in score.parts[0].measures[0] if e.notes) == [(0, 4), (1, 1), (2, 1), (3, 1)]


def test_extra_dot_is_removed_and_reported():
    score = build_score([page([staff(HEAD + [n("2", "C4"), n("4.", "D4"), r("4"), BAR])])])
    assert score.info[0].length == 4 and [w["measure"] for w in score.warnings] == [1]


BARRE = {"frets": 5, "first_fret": 1, "dots": [[0, 1], [1, 3], [2, 3], [3, 1], [4, 1], [5, 1]], "open": [], "muted": [], "barre": [0, 5, 1], "box": [180, 40, 230, 80]}


def with_chords(chords, words=()):
    return build_score([page([staff(HEAD + WHOLE)], words=words, chords=[{"text": t, "x": 150, "y": 40, "chord": parse_chord(t), "diagram": d} for t, d in chords])])


@pytest.mark.parametrize("words, name, fret", [([word("5fr", 235, 45)], "Am", 5), ([], "Am", 5), ([word("7fr", 235, 45)], "Bm", 7), ([], "Fm", 1)])
def test_diagram_starts_from_the_right_fret(words, name, fret):
    score = with_chords([(name, BARRE)], words)
    assert score.chords[0].diagram["first_fret"] == fret and not score.warnings


@pytest.mark.parametrize("name, how", [("C#m", "1 semitono sotto"), ("Ebm", "capotasto al 1°")])
def test_guitar_tuned_differently_is_one_notice_not_many(name, how):
    score = with_chords([(name, DIAGRAM)] * 4)  # il disegno di un Re minore
    assert [w["measure"] for w in score.warnings] == [None] and how in score.warnings[0]["text"]


def test_diminished_circle():
    assert chord_label(parse_chord("Bbo/Ab")) == "Bb°/Ab"
    diminished = {**DIAGRAM, "dots": [[2, 3], [3, 4], [4, 3]], "open": [1]}
    assert chord_label(with_chords([("B/A", diminished)]).chords[0].chord) == "B°/A"


def test_octave_signs_and_dynamics_are_not_lyrics():
    noise = [word(t, x, 180) for t, x in (("8va", 185), ("loco", 385), ("mf<", 585), ("mp", 785))]
    tokens = HEAD + [n("4", "C4", x=x) for x in (200, 400, 600, 800)] + [BAR]
    assert build_score([page([staff(tokens)], words=noise)]).lyrics_parts == []


def test_accidentals_are_written_once_per_measure(tmp_path):
    notes = [n("4", "F4", "#"), n("4", "F4", "#"), n("4", "F4"), n("4", "B4", "b"), BAR, n("1", "F4", "#"), BAR]
    score = build_score([page([staff(key(-1) + notes)])])
    write_all(score, tmp_path)
    written = [[a.text for a in note.findall("accidental")] for note in ET.parse(tmp_path / "spartito.musicxml").iter("note")]
    assert written == [["sharp"], [], ["natural"], [], ["sharp"]]
