"""Il programma visto dal browser: legge le pagine, applica le scelte, restituisce i file."""

import json
from pathlib import Path

import js
import numpy as np
import onnxruntime as ort
from homr.segmentation import inference_segnet
from rapidocr.utils.process_img import apply_vertical_padding

from image2musicxml import convert, reader

FOLDER = Path("/lavoro")
_pages: list[dict] = []
WHITE = 250  # un riquadro senza punti più scuri di così è margine: il modello non ci troverebbe nulla
_reads_text = True  # falso se il testo si prende dal PDF


_frugal = bool(js.frugal)  # telefoni: un calcolatore solo e poca memoria
_strips_ahead = 0 if _frugal else 4  # ogni striscia di pagina prenotata occupa decine di MB
_prepared: dict = {}  # indice del pentagramma -> immagine già raddrizzata
_staves: list = []  # (immagine, prenotazione) dei pentagrammi
_strips: list = []  # strisce di pagina ancora da mandare all'OCR
_texts: dict = {}  # immagine -> prenotazione della ricerca del testo


def _install() -> None:
    """Adatta homr e RapidOCR ai modelli serviti dall'app."""
    import homr
    import rapidocr
    from homr import main as homr_main
    from homr import staff_parsing
    from homr.transformer import decoder_inference as decoding
    from homr.transformer import staff2score
    from rapidocr.ch_ppocr_det.main import TextDetector
    from rapidocr.inference_engine.onnxruntime.main import OrtInferSession
    from rapidocr.utils.download_file import DownloadFile

    # Le due librerie controllano che i file dei modelli esistano: basta un segnaposto
    for name in json.loads(js.modelNames):
        for package, folders in ((homr, ("segmentation", "transformer", "staff_relations", "number_recognition")), (rapidocr, ("models",))):
            for folder in folders:
                place = Path(package.__file__).parent / folder
                place.mkdir(exist_ok=True)
                (place / f"{name}.onnx").touch()
    DownloadFile.run = classmethod(lambda cls, params: None)

    inference_segnet.inference = _segment
    OrtInferSession.infer_argmax = lambda self, value: self.session.highest(value)

    prepare = staff_parsing.prepare_staff_image

    def prepared(debug, index, *args, **kwargs):
        return _prepared.pop(index, None) or prepare(debug, index, *args, **kwargs)

    def predict(self, image: np.ndarray) -> list:
        """Come Staff2Score.predict, ma l'intero pentagramma è una richiesta sola, di solito già prenotata."""
        ready = next((b for i, b in _staves if i is image), None) or _book_staff(self, image)
        found, decoder = ready.collect(), self.decoder
        books = (decoder.inv_rhythm_vocab, decoder.inv_pitch_vocab, decoder.inv_lift_vocab, decoder.inv_articulation_vocab, decoder.inv_slur_vocab, decoder.inv_position_vocab)
        symbols = []
        for row, attention in zip(found["tokens"], found["attention"], strict=True):
            words = [decoding.detokenize(np.array([[t]]), book)[0] for t, book in zip(row, books, strict=True)]
            symbols.append(decoding.EncodedSymbol(*words[:5], position=words[5], coordinates=attention))
        return symbols

    staff_parsing.prepare_staff_image = prepared
    staff2score.Staff2Score.predict = predict

    get_preprocess = TextDetector.get_preprocess

    def preprocess(self):
        prepare_strip = get_preprocess(self)

        def booked(image: np.ndarray):
            ready = _texts.pop(_key(image), None)
            _book_strips()  # se ne è consumata una: avanti con la prossima
            return prepare_strip(image) if ready is None else ready

        return booked

    TextDetector.get_preprocess = preprocess
    TextDetector.plain_preprocess = get_preprocess
    reader.look_ahead = _look_ahead


def _segment(image: np.ndarray, use_gpu_inference: bool, batch_size: int, step_size: int, win_size: int) -> tuple:
    """Come inference_segnet.inference, ma i riquadri vanno al motore insieme e quelli bianchi non ci vanno."""
    if inference_segnet._segnet_inference is None:
        inference_segnet._segnet_inference = inference_segnet.Segnet(False)
    model = inference_segnet._segnet_inference.model
    height, width = image.shape
    step = step_size if step_size > 0 else win_size // 2
    page = np.repeat(image[None], 3, axis=0)
    patches = [
        inference_segnet.extract_patch(page, min(y, height - win_size), min(x, width - win_size), win_size)
        for y in range(0, max(height, win_size), step)
        for x in range(0, max(width, win_size), step)
    ]
    written = [i for i, patch in enumerate(patches) if patch.min() < WHITE]
    classes = [np.zeros((win_size, win_size), np.int64)] * len(patches)
    size = 8 if _frugal else max(1, len(written))
    for at in range(0, len(written), size):
        some = written[at : at + size]
        value = np.stack([patches[i] for i in some]).astype(np.float32)
        found = ort._call("run", model.model, {"input": value}, {"divide": True, "each": True, "reduce": "classes"})[1]["winner"]
        for i, one in zip(some, found, strict=True):
            classes[i] = one.astype(np.int64)
    merged = inference_segnet.merge_patches(classes, (height, width), win_size, step)
    stems, heads, clefs, staff, symbols = ((merged == kind).astype(np.uint8) for kind in (1, 2, 3, 4, 5))
    return staff, symbols, stems, heads, clefs


def _book_staff(model, image: np.ndarray) -> ort.Booked:
    from homr.transformer.staff2score import _transform

    decoder = model.decoder
    options = {"decoder": decoder.net.model, "start": 1, "nonote": 0, "end": int(decoder.eos_token), "longest": int(model.config.max_seq_len)}
    return ort.Booked("staff", model.encoder.encoder.model, {"input": _transform(image=image)}, options)


def _look_ahead(page, gray, staffs, described, image, regions, debug) -> None:
    """Trovati i pentagrammi, prenota la loro lettura e quella del testo; poi cerca i diagrammi intanto che il motore lavora."""
    from homr import staff_parsing, staff_parsing_tromr
    from homr.transformer.configs import Config
    from homr.transformer.staff2score import Staff2Score

    for kept in (_prepared, _staves, _strips, _texts):
        kept.clear()
    if staff_parsing_tromr.inference is None:
        config = Config()
        config.use_gpu_inference = False
        staff_parsing_tromr.inference = Staff2Score(config)
    for index, staff in enumerate(staffs):
        ready = staff_parsing.prepare_staff_image(debug, index, staff, image, regions=regions)
        _prepared[index] = ready
        _staves.append((ready[0], _book_staff(staff_parsing_tromr.inference, ready[0])))
    if _reads_text and _strips_ahead:
        unit = described[0]["unit"]
        _strips.extend(reader._strip(page, unit, a, b)[0] for a, b in reader._cuts(page.shape[0], described))
        _book_strips()


def _key(image: np.ndarray) -> tuple:
    return image.shape, hash(image.tobytes())


def _book_strips() -> None:
    ocr = reader._get_ocr()
    while _strips and len(_texts) < _strips_ahead:
        # Gli stessi passaggi di RapidOCR prima della ricerca del testo
        image, record = ocr.preprocess_img(ocr.load_img(_strips.pop(0)))
        image, _ = apply_vertical_padding(image, record, ocr.width_height_ratio, ocr.min_height)
        detector = ocr._load_det_model()
        value = detector.plain_preprocess()(image)
        session = detector.session.session
        _texts[_key(image)] = ort.Booked("run", session.model, {session.get_inputs()[0].name: value}, {})


_install()


def read(number: int) -> str:
    """Legge una pagina già salvata in FOLDER: {"page": ...} oppure {"error": messaggio}."""
    global _reads_text
    path = FOLDER / f"pagina-{number}.png"
    _reads_text = reader._trusted_text(path) is None
    try:
        return json.dumps({"page": reader.read_page(path)})
    except reader.UnreadableInput as error:
        return json.dumps({"error": str(error)})


def open_pages(pages: str) -> None:
    """Le pagine lette, anche da più lettori, da cui si costruisce lo spartito."""
    _pages[:] = json.loads(pages)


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
