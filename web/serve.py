"""Prova la PWA sul proprio computer: serve web/dist con le intestazioni scritte in _headers.

    python3 serve.py [porta]
"""

import sys
from fnmatch import fnmatch
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DIST = Path(__file__).parent / "dist"


class Handler(SimpleHTTPRequestHandler):
    extensions_map = SimpleHTTPRequestHandler.extensions_map | {
        ".mjs": "text/javascript",
        ".wasm": "application/wasm",
        ".webmanifest": "application/manifest+json",
    }

    def end_headers(self) -> None:
        rule = ""
        for line in (DIST / "_headers").read_text().splitlines():
            if line.startswith("/"):
                rule = line.strip()
            elif line.strip() and fnmatch(self.path, rule):
                self.send_header(*line.strip().split(": ", 1))
        super().end_headers()

    def log_message(self, *_: object) -> None:
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8788
    print(f"http://localhost:{port}  (Ctrl+C per chiudere)")
    ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=DIST)).serve_forever()
