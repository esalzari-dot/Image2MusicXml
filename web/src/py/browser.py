"""Il programma visto dal browser: legge le pagine, applica le scelte, restituisce i file."""

import json
from pathlib import Path

import js
import numpy as np

from image2musicxml import convert
from image2musicxml.reader import UnreadableInput, read_pages

FOLDER = Path("/lavoro")
_pages: list[dict] = []


def _install() -> None:
    """Adatta homr e RapidOCR ai modelli serviti dall'app."""
    import homr
    import rapidocr
    from homr import main as homr_main
    from homr.transformer import decoder_inference as decoding
    from rapidocr.utils.download_file import DownloadFile

    # Le due librerie controllano che i file dei modelli esistano: basta un segnaposto
    for name in json.loads(js.modelNames):
        for package, folders in ((homr, ("segmentation", "transformer", "staff_relations", "number_recognition")), (rapidocr, ("models",))):
            for folder in folders:
                place = Path(package.__file__).parent / folder
                place.mkdir(exist_ok=True)
                (place / f"{name}.onnx").touch()
    DownloadFile.run = classmethod(lambda cls, params: None)

    # Un riquadro di pagina alla volta invece di otto: stesso risultato, molta meno memoria
    extract = homr_main.extract
    homr_main.extract = lambda *args, **kwargs: extract(*args, **kwargs | {"batch_size": 1})

    def generate(self, start_tokens, nonote_tokens, **kwargs):
        """Come ScoreDecoder.generate, ma senza riportare in Python la cache a ogni simbolo."""
        found = self.net.decode(
            {"start": np.asarray(start_tokens).reshape(1, 1), "nonote": np.asarray(nonote_tokens).reshape(1, 1), "context": kwargs["context"]},
            int(self.eos_token),
            int(self.max_seq_len),
        )
        books = (self.inv_rhythm_vocab, self.inv_pitch_vocab, self.inv_lift_vocab, self.inv_articulation_vocab, self.inv_slur_vocab, self.inv_position_vocab)
        symbols = []
        for row, attention in zip(found["tokens"], found["attention"], strict=True):
            words = [decoding.detokenize(np.array([[t]]), book)[0] for t, book in zip(row, books, strict=True)]
            symbols.append(decoding.EncodedSymbol(*words[:5], position=words[5], coordinates=attention))
        return symbols

    decoding.ScoreDecoder.generate = generate


_install()


def read(count: int) -> str:
    """Legge le pagine già salvate in FOLDER; stringa vuota se è andata bene, altrimenti il messaggio."""
    _pages.clear()
    paths = [FOLDER / f"pagina-{i + 1}.png" for i in range(count)]
    try:
        _pages.extend(read_pages(paths, lambda done, total: js.reportPage(done, total)))
    except UnreadableInput as error:
        return str(error)
    return ""


def overview() -> str:
    return json.dumps(convert.overview(_pages))


def reading() -> str:
    return json.dumps(_pages)


def generate(body: str) -> str:
    try:
        score = convert.apply_choices(_pages, convert.choices_from(json.loads(body)))
    except (KeyError, TypeError, ValueError) as error:
        return json.dumps({"error": f"Una delle scelte non è valida: {error}"})
    files = convert.write_all(score, FOLDER / "risultato")
    return json.dumps({"warnings": score.warnings, "musicxml": files["musicxml"].read_text("utf-8")})
