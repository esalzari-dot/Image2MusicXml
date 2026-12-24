"""Sostituto di requests: nella PWA i modelli arrivano già dall'app, Python non scarica nulla."""


class RequestException(Exception):
    pass


class exceptions:  # noqa: N801 - imita il modulo omonimo
    RequestException = RequestException


class Response:
    pass


def get(url: str, **_: object) -> Response:
    raise RequestException(f"Download non previsto nella PWA: {url}")
