"""Prove sulla ricostruzione e sui file, con simboli inventati: non servono i modelli di lettura."""

import xml.etree.ElementTree as ET
import zipfile
from fractions import Fraction as F

import cv2
import mido
import numpy as np
import pytest

from image2musicxml.convert import Choices, apply_choices, describe, write_all
from image2musicxml.diagrams import find_diagrams, pitch_classes
from image2musicxml.midi import playback_order
from image2musicxml.reader import parse_chord
from image2musicxml.score import MeasureInfo, build_score, chord_label, hyphenate, lyric_notes, lyrics_to_text, text_to_lyrics

BAR = ["barline", ".", ".", ".", ".", ".", None, None]
JOIN = ["chord", ".", ".", ".", ".", ".", None, None]


def n(kern, pitch, lift="_", slur="_", x=None, position="upper"):
    return [f"note_{kern}", pitch, lift, "_", slur, position, x, 0]


def r(kern, position="upper"):
    return [f"rest_{kern}", "_", "_", "_", "_", position, None, None]


def sign(name, position="."):
    return [name, ".", ".", ".", ".", position, None, None]


def staff(tokens, top=100, grand=False, contrast=1.0):
    lines = [top + 10 * i for i in range(5)] + ([top + 100 + 10 * i for i in range(5)] if grand else [])
    return {"grand": grand, "grid": [[50, lines], [1050, lines]], "unit": 10.0, "heads": [], "tokens": tokens, "contrast": contrast}


def page(*systems, words=(), chords=(), tempo=None):
    return {"width": 1100, "height": 1500, "systems": [{"staves": list(s)} for s in systems], "words": list(words), "chords": list(chords), "tempo": tempo}


HEAD = [sign("clef_G2"), sign("keySignature_0"), sign("timeSignature4/4")]
WHOLE = [n("1", "C4"), BAR]


def test_hidden_staff_is_filled_with_rests():
    """Un sistema con il solo accompagnamento, poi uno con voce e accompagnamento."""
    voice = [sign("clef_G2_8vb"), n("1", "C5"), BAR]
    guitar = [sign("clef_G2"), n("1", "E4"), BAR]
    score = build_score([page([staff(HEAD + WHOLE)], [staff(voice, 300), staff(guitar, 400)])])
    assert len(score.info) == 2 and len(score.parts) == 2
    assert not any(e.notes for e in score.parts[0].measures[0])
    assert [e.notes[0].midi for e in score.parts[1].measures[1]] == [64]
    assert score.parts[0].measures[1][0].notes[0].midi == 60  # l'8 sotto la chiave abbassa di un'ottava


def test_pale_staff_from_the_other_side_is_ignored():
    ghost = staff([sign("clef_G2"), n("4", "_"), r("4"), BAR], 300, contrast=0.07)
    score = build_score([page([staff(HEAD + WHOLE)], [ghost], [staff([sign("clef_G2")] + WHOLE, 500)])])
    assert len(score.info) == 2


def test_two_voices_and_ties():
    tokens = HEAD + [n("1", "D4"), JOIN, r("16"), n("16", "A4"), n("8", "D5"), n("4", "F5", slur="slurStart"), n("2", "F5", slur="slurStop"), BAR]
    score = build_score([page([staff(tokens)])])
    events = score.parts[0].measures[0]
    assert {e.voice for e in events} == {0, 1}
    assert next(e for e in events if e.voice == 1).notes[0].midi == 62
    tied = [note for e in events for note in e.notes if note.midi == 77]
    assert [t.tie_start for t in tied] == [True, False] and [t.tie_stop for t in tied] == [False, True]


def test_slur_between_different_notes_is_not_a_tie():
    score = build_score([page([staff(HEAD + [n("2", "C4", slur="slurStart"), n("2", "D4", slur="slurStop"), BAR])])])
    assert not any(note.tie_start for e in score.parts[0].measures[0] for note in e.notes)


def test_wrong_length_is_reported_and_no_note_is_lost():
    score = build_score([page([staff(HEAD + WHOLE + [n("4", "C4")] * 5 + [BAR] + [n("4", "C4")] * 3 + [BAR])])])
    assert [w["measure"] for w in score.warnings] == [2, 3]
    assert sum(bool(e.notes) for e in score.parts[0].measures[1]) == 5
    assert score.info[1].length == 5 and score.info[2].length == 4


@pytest.mark.parametrize(
    "marks, expected",
    [
        ("|: 0 1 :|", [0, 1, 0, 1]),
        ("0 1 :| 2", [0, 1, 0, 1, 2]),
        ("0 1v1 :| 2v2 3", [0, 1, 0, 2, 3]),
        ("0 |: 1 :| |: 2 :|", [0, 1, 1, 2, 2]),
        ("0 |: 1 2", [0, 1, 2]),
    ],
)
def test_repeats(marks, expected):
    info, start = [], False
    for word in marks.split():
        if word == "|:":
            start = True
        elif word == ":|":
            info[-1].repeat_end = True
        else:
            info.append(MeasureInfo(repeat_start=start, volta=int(word.split("v")[1]) if "v" in word else 0))
            start = False
    assert playback_order(info) == expected


def test_lyrics_text_round_trip():
    score = build_score([page([staff(HEAD + [n("4", "C4")] * 4 + [BAR] + [n("4", "D4")] * 4 + [BAR])])])
    notes = lyric_notes(score, 0, 0, 2)
    text = "Co-me\u203fun man-_-to è _ di-"
    assert text_to_lyrics(notes, 1, text) == 0
    assert lyrics_to_text(notes, 1) == text
    assert text_to_lyrics(notes, 1, "a " * 9) == 1


def test_lyrics_go_under_the_nearest_notes():
    tokens = HEAD + [n("4", "C4", x=200), n("4", "D4", x=400), n("4", "E4", x=600), n("4", "F4", x=800), BAR]
    words = [
        {"text": "gran-de", "score": 1, "row": 0, "x0": 180, "x1": 430, "y": 180, "h": 20},
        {"text": "mare", "score": 1, "row": 0, "x0": 780, "x1": 830, "y": 180, "h": 20},
    ]
    score = build_score([page([staff(tokens)], words=words)])
    assert lyrics_to_text(lyric_notes(score, 0, 0, 1), 1) == "gran-de _ mare"


@pytest.mark.parametrize("word, expected", [("grande", "gran-de"), ("oscurità", "o-scu-ri-tà"), ("cielo", "cie-lo"), ("acqua", "ac-qua")])
def test_hyphenation(word, expected):
    assert "-".join(hyphenate(word)) == expected


@pytest.mark.parametrize(
    "text, expected",
    [("Bb", ("B", -1, "")), ("F#m7/C#", ("F", 1, "m7")), ("Cmaj7", ("C", 0, "maj7")), ("Rem", ("D", 0, "m")), ("1.C", ("C", 0, "")), ("12C", ("C", 0, "")), ("Come", None), ("Amore", None), ("è", None)],
)
def test_chord_names(text, expected):
    chord = parse_chord(text)
    assert (chord and (chord["root"], chord["alter"], chord["kind"])) == expected


def draw(dots, opened=(), muted=(), barre=None, cell=16):
    image = np.full((260, 260), 235, np.uint8)
    x0, y0 = 80, 90
    for s in range(6):
        cv2.line(image, (x0 + s * cell, y0), (x0 + s * cell, y0 + 4 * 20), 30, 1)
    for f in range(5):
        cv2.line(image, (x0, y0 + f * 20), (x0 + 5 * cell, y0 + f * 20), 30, 3 if f == 0 else 1)
    for s, f in dots:
        cv2.circle(image, (x0 + s * cell, y0 + f * 20 - 10), 5, 30, -1)
    for s in opened:
        cv2.circle(image, (x0 + s * cell, y0 - 9), 4, 30, 1, cv2.LINE_AA)
    for s in muted:
        x, y = x0 + s * cell, y0 - 9
        cv2.line(image, (x - 4, y - 4), (x + 4, y + 4), 30, 2)
        cv2.line(image, (x - 4, y + 4), (x + 4, y - 4), 30, 2)
    if barre:
        a, b = x0 + barre[0] * cell, x0 + barre[1] * cell
        cv2.ellipse(image, ((a + b) // 2, y0 - 5), ((b - a) // 2, 8), 0, 180, 360, 30, 2)
    return image


@pytest.mark.parametrize("angle", [0, 3])
def test_diagram_is_read_as_printed(angle):
    image = draw([(1, 3), (2, 2), (4, 1)], opened=(3, 5), muted=(0,))
    turn = cv2.getRotationMatrix2D((130, 130), angle, 1)
    image = cv2.warpAffine(image, turn, (260, 260), borderValue=235)
    (found,) = find_diagrams(image, 16)
    assert found["dots"] == [[1, 3], [2, 2], [4, 1]]
    assert (found["open"], found["muted"], found["barre"]) == ([3, 5], [0], None)
    assert pitch_classes(found) == {0, 4, 7}


def test_barre():
    (found,) = find_diagrams(draw([(1, 1), (2, 3), (3, 3), (4, 3), (5, 1)], barre=(1, 5)), 16)
    assert found["barre"] == [1, 5, 1] and found["muted"] == []


DIAGRAM = {"frets": 4, "first_fret": 1, "dots": [[3, 2], [4, 3], [5, 1]], "open": [2], "muted": [], "barre": None}


def guitar_page():
    tokens = HEAD + [n("1", "D4", x=150), JOIN, r("4"), n("4", "A4", x=300), n("4", "D5", x=500), n("4", "F5", x=700), BAR]
    chord = {"chord": parse_chord("Dm"), "text": "Dm", "x": 150, "y": 40, "diagram": DIAGRAM}
    return page([staff(tokens)], chords=[chord], tempo=68.0)


def test_tab_follows_the_chord_shape():
    score = apply_choices([guitar_page()], Choices(tab_part=0))
    tab = score.parts[1]
    assert score.parts[0].name == "Chitarra"
    placed = {note.midi: (note.string, note.fret) for e in tab.measures[0] for note in e.notes}
    assert placed == {50: (2, 0), 57: (3, 2), 62: (4, 3), 65: (5, 1)}


def test_tab_capo_and_unplayable_notes():
    score = apply_choices([guitar_page()], Choices(tab_part=0, capo=2))
    for note in (note for e in score.parts[1].measures[0] for note in e.notes):
        assert (40, 45, 50, 55, 59, 64)[note.string] + 2 + note.fret == note.midi
    score = apply_choices([guitar_page()], Choices(tab_part=0, parts=[{"octave": -3}]))
    assert any("Tablatura" in w["text"] for w in score.warnings)


def test_files(tmp_path):
    score = apply_choices([guitar_page()], Choices(title="Prova & c.", tab_part=0))
    files = write_all(score, tmp_path)
    midi = mido.MidiFile(files["mid"])
    played = [m.note for t in midi.tracks for m in t if m.type == "note_on"]
    assert sorted(played) == [50, 57, 62, 65]  # la tablatura non raddoppia le note
    assert [m.text for t in midi.tracks for m in t if m.type == "marker"] == ["Dm"]
    assert ET.parse(files["musicxml"]).find(".//frame/frame-note/string").text == "4"
    with zipfile.ZipFile(files["mscz"]) as archive:
        root = ET.fromstring(archive.read("spartito.mscx"))
    strings = root.findall(".//FretDiagram/fretDiagram/string")
    assert [s.get("no") for s in strings] == ["2", "3", "4", "5"]  # nessuna X aggiunta
    assert root.find(".//StaffType[@group='tablature']") is not None


def test_grand_staff_and_triplets(tmp_path):
    tokens = [sign("clef_G2", "upper"), JOIN, sign("clef_F4", "lower"), sign("timeSignature2/4")]
    tokens += [n("12", "C5"), JOIN, n("2", "C3", position="lower"), n("12", "D5"), n("12", "E5"), n("4", "C5"), BAR]
    score = apply_choices([page([staff(tokens, grand=True)])], Choices())
    assert [p.clefs[0] for p in score.parts] == ["G2", "F4"]
    assert [e.dur for e in score.parts[0].measures[0]] == [F(1, 3)] * 3 + [F(1)]
    write_all(score, tmp_path)
    assert describe(score)["parts"][1]["notes"] == 1


def test_row_of_chords_is_not_a_verse():
    tokens = HEAD + [n("4", "C4", x=200), n("4", "D4", x=400), n("4", "E4", x=600), n("4", "F4", x=800), BAR]
    words = [
        {"text": t, "score": 1, "row": 0, "x0": x, "x1": x + 30, "y": 180, "h": 20}
        for t, x in (("Am", 190), ("Dm7", 390), ("G7", 590), ("l2.C", 790))
    ]
    assert build_score([page([staff(tokens)], words=words)]).lyrics_part is None


def test_last_volta_is_closed(tmp_path):
    score = build_score([page([staff(HEAD + WHOLE * 4)])])
    score.info[1].volta, score.info[1].repeat_end = 1, True
    score.info[2].volta = score.info[3].volta = 2
    with zipfile.ZipFile(write_all(score, tmp_path)["mscz"]) as archive:
        root = ET.fromstring(archive.read("spartito.mscx"))
    spanners = root.findall(".//Spanner[@type='Volta']")
    assert len([s for s in spanners if s.find("next") is not None]) == len([s for s in spanners if s.find("prev") is not None]) == 2


def test_faster_functions_match_homr():
    dewarping = pytest.importorskip("homr.staff_dewarping")
    from image2musicxml.faster import find_simplex

    random = np.random.default_rng(1)
    points = random.uniform(0, 500, (60, 2)).astype(np.float32)
    triangles = dewarping.DelaunayTriangulation(points)
    original = getattr(dewarping.DelaunayTriangulation, "find_simplex")
    assert original is not find_simplex
    asked = np.concatenate([random.uniform(-20, 520, (300, 2)).astype(np.float32), points])
    assert find_simplex(triangles, asked).tolist() == original(triangles, asked).tolist()


@pytest.mark.parametrize(
    "text, expected",
    [("Mi(sus4)", "Esus4"), ("Mi(sus4", "Esus4"), ("Re(sus2)/Do", "Dsus2/C"), ("Solm/Sib", "Gm/Bb"), ("Mi(sus2)/Sol♯", "Esus2/G#"), ("Lam⁶", "Am6"), ("Sol/Si", "G/B"), ("Dio", None), ("Si-gno", None), ("Fari", None)],
)
def test_italian_chords(text, expected):
    chord = parse_chord(text)
    assert (chord and chord_label(chord)) == expected


def measures(count):
    return [MeasureInfo() for _ in range(count)]


def test_segno_and_coda_order():
    nav = {"segno": 1, "to_coda": 2, "jump": 4, "coda": 5}
    assert playback_order(measures(7), nav) == [0, 1, 2, 3, 4, 1, 2, 5, 6]
    assert playback_order(measures(4), {"jump": 3, "fine": 1}) == [0, 1, 2, 3, 0, 1]
    assert playback_order(measures(3), {"segno": 1, "jump": 2}) == [0, 1, 2, 1, 2]


def test_repeats_are_not_taken_again_after_dal_segno():
    info = measures(4)
    info[0].repeat_start = True
    info[1].volta, info[1].repeat_end, info[2].volta = 1, True, 2
    assert playback_order(info, {"jump": 3}) == [0, 1, 0, 2, 3, 0, 2, 3]


def word(text, x0, y, h=20):
    return {"text": text, "score": 1, "row": 0, "x0": x0, "x1": x0 + 10 * len(text), "y": y, "h": h}


def test_navigation_is_read_from_the_page():
    tokens = HEAD + [t for i in range(4) for t in (n("1", "C4", x=150 + 200 * i), BAR)]
    sheet = page([staff(tokens)], words=[word("To", 330, 60), word("Coda", 354, 60), word("D.", 660, 50), word("S.", 684, 50), word("al", 640, 75), word("coda", 664, 75)])
    probe = build_score([sheet])
    lefts = [i.box[1] for i in probe.info]
    assert probe.navigation == {}  # c'è un D.S. ma nessun segno: si segnala, non si inventa
    assert any("segno" in w["text"] for w in probe.warnings)
    sheet["signs"] = [{"kind": "segno", "x": lefts[0] + 5, "y": 60}]
    score = build_score([sheet])
    assert score.navigation["segno"] == 0
    assert score.navigation["to_coda"] < score.navigation["jump"] < score.navigation["coda"]
    assert score.lyrics_parts == []


def test_ocr_noise_is_not_lyrics():
    tokens = HEAD + [n("4", "C4", x=x) for x in (200, 400, 600, 800)] + [BAR]
    noise = [word("量", x, 180) for x in range(150, 850, 20)]
    assert build_score([page([staff(tokens)], words=noise)]).lyrics_parts == []


def sung(words, notes=(200, 400, 600, 800)):
    tokens = HEAD + [n("4", "C4", x=x) for x in notes] + [BAR]
    return build_score([page([staff(tokens)], words=words)])


VERSE = [word("Can", 185, 180), word("-", 300, 180), word("ta", 390, 180), word("con", 585, 180), word("me.", 785, 180)]


@pytest.mark.parametrize("start", ["©", "Riproduzione"])
def test_legal_notice_is_not_a_verse(start):
    notice = [word(start, 60, 230)] + [word("vietata", 100 + 22 * i, 230 + 12 * (i % 3)) for i in range(40)]
    score = sung(VERSE + notice)
    notes = lyric_notes(score, 0, 0, 1)
    assert lyrics_to_text(notes, 1) == "Can-ta con me."
    assert all(set(e.lyrics) == {1} for e in notes)


def test_legal_notice_does_not_replace_the_verse_of_another_staff():
    voice = HEAD + [n("4", "C4", x=x) for x in (200, 400, 600, 800)] + [BAR]
    notice = [word("©", 60, 330)] + [word("vietata", 100 + 22 * i, 330 + 12 * (i % 3)) for i in range(40)]
    score = build_score([page([staff(voice), staff(HEAD + WHOLE, top=260)], words=VERSE + notice)])
    assert score.lyrics_parts == [0]


def test_elision_drawn_as_a_separate_word():
    words = [word("re", 190, 180), word("_", 209, 180), word("è", 217, 180), word("_", 226, 180), word("il", 234, 180), word("mio", 390, 180), word("pa", 585, 180), word("ne", 785, 180)]
    assert lyrics_to_text(lyric_notes(sung(words), 0, 0, 1), 1) == "re‿è‿il mio pa ne"


def test_extension_line_is_not_an_elision():
    words = [word("una", 185, 180), {**word("_", 216, 180), "x1": 560}, word("mensa", 575, 180), word("mia", 785, 180)]
    assert "‿" not in lyrics_to_text(lyric_notes(sung(words), 0, 0, 1), 1)


def test_final_syllable_with_a_period_and_too_many_syllables():
    assert lyrics_to_text(lyric_notes(sung([word("anima", 190, 180), word("mi", 590, 180), word("-", 700, 180), word("a.", 790, 180)]), 0, 0, 1), 1) == "anima _ mi-a."
    crowded = [word("Il", 170, 180), word("tuo", 200, 180), word("ba", 390, 180), word("-", 480, 180), word("ston", 580, 180), word("va", 790, 180)]
    assert lyrics_to_text(lyric_notes(sung(crowded), 0, 0, 1), 1) == "Il~tuo ba-ston va"


def test_quarter_of_an_incomplete_triplet():
    tokens = HEAD + [n("2.", "C4", x=200), n("4", "C4", x=600), n("12", "E4", x=800), BAR]
    score = build_score([page([staff(tokens)])])
    assert [e.dur for e in score.parts[0].measures[0]] == [F(3), F(2, 3), F(1, 3)] and not score.warnings


def test_italian_names_stay_italian():
    chords = [{"chord": parse_chord(t), "text": t, "x": x, "y": 40, "diagram": None} for t, x in (("Lam7", 200), ("Re(sus2)/Do", 600))]
    score = build_score([page([staff(HEAD + [n("2", "C4", x=200), n("2", "C4", x=600), BAR])], chords=chords)])
    names = [c["name"] for c in describe(score)["chords"]]
    assert names == ["Lam7", "Resus2/Do"] and [chord_label(parse_chord(x)) for x in names] == ["Am7", "Dsus2/C"]
