"""Uso da riga di comando.

    image2musicxml                          apre l'interfaccia nel browser
    image2musicxml foto.jpg pagina2.pdf     converte subito, senza interfaccia
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import threading
import webbrowser
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(prog="image2musicxml", description="Da foto, immagini e PDF di spartiti a MIDI, MuseScore e tablatura.")
    parser.add_argument("files", nargs="*", type=Path, help="foto, immagini o PDF, nell'ordine delle pagine")
    parser.add_argument("-o", "--cartella", type=Path, default=Path("."), help="dove scrivere i risultati")
    parser.add_argument("--titolo", help="se manca, quello letto in cima alla prima pagina")
    parser.add_argument("--tempo", type=float, help="pulsazioni al minuto, se non è scritto sullo spartito")
    parser.add_argument("--tab", type=int, metavar="N", help="crea la tablatura del pentagramma N (1 = il più alto)")
    parser.add_argument("--accordatura", default="standard")
    parser.add_argument("--capotasto", type=int, default=0)
    parser.add_argument("--porta", type=int, default=8765)
    parser.add_argument("--lavori", type=Path, default=Path.home() / ".image2musicxml", help="dove l'interfaccia conserva i lavori")
    parser.add_argument("--non-aprire", action="store_true", help="non aprire il browser")
    args = parser.parse_args()

    if not args.files:
        from .web import create_app

        address = f"http://127.0.0.1:{args.porta}"
        print(f"Interfaccia pronta su {address}  (Ctrl+C per chiudere)")
        if not args.non_aprire:
            threading.Timer(1.0, webbrowser.open, [address]).start()
        create_app(args.lavori).run(host="127.0.0.1", port=args.porta, threaded=True)
        return 0

    from .convert import Choices, apply_choices, write_all
    from .reader import UnreadableInput, prepare_pages, read_pages
    from .tab import TUNINGS

    if args.accordatura not in TUNINGS:
        parser.error(f"accordatura sconosciuta; scegli fra: {', '.join(TUNINGS)}")
    try:
        with tempfile.TemporaryDirectory() as temporary:
            pages = read_pages(prepare_pages(args.files, Path(temporary)))
    except UnreadableInput as error:
        print(error, file=sys.stderr)
        return 1
    choices = Choices(args.titolo, args.tempo, tuning=args.accordatura, capo=args.capotasto, tab_part=args.tab - 1 if args.tab else None)
    score = apply_choices(pages, choices)
    files = write_all(score, args.cartella, args.files[0].stem)
    for number, part in enumerate((p for p in score.parts if not p.tab), 1):
        print(f"Pentagramma {number}: {part.name}")
    if not score.tempo_found:
        print(f"Tempo non trovato sullo spartito: uso {score.tempo:g} (cambialo con --tempo)")
    for warning in score.warnings:
        print(f"Battuta {warning['measure']}: {warning['text']}" if warning["measure"] else warning["text"])
    print(json.dumps({k: str(v) for k, v in files.items()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
