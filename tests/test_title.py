"""Il titolo letto in cima alla prima pagina, con le misure di spartiti veri e testi inventati."""

import pytest

from image2musicxml.convert import Choices, apply_choices, choices_from, overview
from image2musicxml.title import find_title
from image2musicxml.web import create_app
from test_score import HEAD, WHOLE, page, staff

UNIT, TOP = 10, 400


def line(text, y, h, x=300, tilt=0.0, score=1.0):
    words = []
    for word in text.split():
        width = 0.5 * h * len(word)
        words.append({"text": word, "score": score, "row": len(words), "x0": x, "x1": x + width, "y": y + tilt * x, "h": h})
        x += width + 0.25 * h
    return words


def sheet(*lines):
    return page([staff(HEAD + WHOLE, TOP)], words=[w for words in lines for w in words])


AUTHOR = line("Music by MARIO ROSSI", 250, 28)
CHORDS = line("Em(add9)", 340, 29, 200) + line("Do7+", 340, 29, 700)


@pytest.mark.parametrize("tilt", [0, 0.03, -0.04])
def test_title_is_the_largest_line(tilt):
    number = line("59", 100, 30, 1000)
    assert find_title([sheet(number, line("CANTO DELLA SERA", 180, 68, tilt=tilt), AUTHOR, CHORDS)]) == "CANTO DELLA SERA"


def test_title_on_two_lines():
    assert find_title([sheet(line("Una canzone molto", 130, 60), line("lunga, l'ultima", 200, 60), AUTHOR)]) == "Una canzone molto lunga, l'ultima"


@pytest.mark.parametrize("text", ["", "Allegro ma non troppo", "Musica di Mario Rossi", "Pianoforte", "Fa#m7", "= 120", "12", "A"])
def test_no_title(text):
    assert find_title([sheet(line(text, 180, 60), AUTHOR, CHORDS)]) == ""


def test_small_text_or_text_under_the_staff_is_not_a_title():
    assert find_title([sheet(line("parole cantate", 180, 25), line("Titolo del brano dopo", 700, 60))]) == ""
    assert find_title([]) == ""


def test_only_the_first_page_counts():
    assert find_title([sheet(AUTHOR), sheet(line("Altro brano", 180, 60))]) == ""


def test_title_is_proposed_and_can_be_changed_or_removed():
    pages = [sheet(line("Canto della sera", 180, 60))]
    assert overview(pages)["title"] == "Canto della sera"
    assert apply_choices(pages, Choices()).title == "Canto della sera"
    assert apply_choices(pages, choices_from({"title": "Mio"})).title == "Mio"
    assert apply_choices(pages, choices_from({"title": ""})).title == ""


@pytest.mark.parametrize("title, name", [("L'ora: è già qui?", "L'ora è già qui"), ("AC/DC", "AC DC"), ("../..", "spartito"), ("", "spartito")])
def test_download_name(tmp_path, title, name):
    app, job = create_app(tmp_path), "0" * 32
    (tmp_path / job / "risultato").mkdir(parents=True)
    (tmp_path / job / "risultato" / "spartito.mid").write_bytes(b"x")
    from urllib.parse import unquote

    response = app.test_client().get(f"/api/lavori/{job}/scarica/mid", query_string={"nome": title})
    assert name + ".mid" in unquote(response.headers["Content-Disposition"]).replace('"', "")
