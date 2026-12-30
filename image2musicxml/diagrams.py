"""Trova e legge i diagrammi degli accordi per chitarra disegnati sullo spartito.

Un diagramma viene restituito così com'è stampato:
  dots  = [[corda, tasto], ...]   corda 0 = Mi grave, tasto contato dall'alto del riquadro
  open  = [corda, ...]            cerchietto sopra la corda
  muted = [corda, ...]            X sopra la corda
  barre = [prima corda, ultima corda, tasto] oppure None
Una corda senza alcun segno resta senza segno.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

STRINGS = 6
CELL = 40  # lato di una cella nel riquadro raddrizzato
TOP = 60  # spazio sopra il capotasto (cerchietti, X, arco del barré)
SIDE = 40


_last_ink: tuple[np.ndarray, np.ndarray] | None = None


def _ink(gray: np.ndarray) -> np.ndarray:
    """Inchiostro 0..1, indipendente dalla luce della foto. Ricorda l'ultima pagina: serve più volte."""
    global _last_ink
    if _last_ink is None or _last_ink[0] is not gray:
        ink = _find_ink(gray)
        ink.flags.writeable = False  # è condiviso
        _last_ink = (gray, ink)
    return _last_ink[1]


def _find_ink(gray: np.ndarray) -> np.ndarray:
    k = max(31, min(gray.shape[:2]) // 25) | 1
    background = cv2.GaussianBlur(cv2.dilate(gray, np.ones((9, 9), np.uint8)), (k, k), 0)
    ratio = gray.astype(np.float32) / np.maximum(background, 1)
    return np.clip((0.92 - ratio) / 0.55, 0, 1)


def _best_comb(profile: np.ndarray, counts: tuple[int, ...], lo: float, hi: float):
    """Righe equidistanti che spiegano meglio il profilo: (voto, inizio, passo, quante)."""
    best = (0.0, 0.0, 0.0, 0)
    n = len(profile)
    smooth = np.convolve(profile, [0.25, 0.5, 0.25], "same")
    for count in counts:
        for step in np.arange(lo, hi, 0.25):
            span = step * (count - 1)
            if span > n - 1:
                break
            starts = np.arange(0, n - span, 0.5)
            lines = starts[:, None] + step * np.arange(count)[None]
            mids = lines[:, :-1] + step / 2
            on = smooth[np.minimum(np.round(lines).astype(int), n - 1)]
            off = smooth[np.minimum(np.round(mids).astype(int), n - 1)]
            score = 0.5 * on.min(1) + 0.5 * on.mean(1) - off.mean(1)
            i = int(score.argmax())
            # A parità di voto vince il riquadro più grande: evita di fermarsi a metà griglia
            value = float(score[i]) + 0.02 * count
            if value > best[0]:
                best = (value, float(starts[i]), float(step), count)
    return best


def _extend(profile: np.ndarray, score: float, start: float, step: float, count: int):
    """Aggiunge le righe rimaste fuori: il capotasto è più spesso e può essere saltato."""

    def is_line(at: float) -> bool:
        near = profile[max(0, int(at) - 4) : int(at) + 5]
        return at > -3 and len(near) > 0 and float(near.max()) > 0.6

    while count < 7 and is_line(start - step):
        start, count = start - step, count + 1
    while count < 7 and is_line(start + step * count):
        count += 1
    return score, start, step, count


def _fit_grid(ink: np.ndarray, x: int, y: int, w: int, h: int):
    """Raddrizza il riquadro e ne misura corde e tasti; None se non è un diagramma."""
    pad_x, pad_y = int(w * 0.15) + 3, int(h * 0.15) + 3
    x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
    patch = ink[y0 : y + h + pad_y, x0 : x + w + pad_x]
    scale = 160 / max(w, 1)
    patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    ph, pw = patch.shape

    def shear(a: float, b: float) -> np.ndarray:
        # a: pendenza delle righe orizzontali, b: di quelle verticali
        return np.float32([[1, b, -b * ph / 2], [a, 1, -a * pw / 2]])

    def warped(a: float, b: float) -> np.ndarray:
        return cv2.warpAffine(patch, shear(a, b), (pw, ph), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    angles = np.arange(-0.14, 0.141, 0.02)
    a = max(angles, key=lambda v: float(np.var(warped(v, 0).mean(1))))
    b = max(angles, key=lambda v: float(np.var(warped(a, v).mean(0))))
    flat = warped(a, b)
    sx = _best_comb(flat[int(ph * 0.2) : int(ph * 0.85)].mean(0), (STRINGS,), 20, 40)
    if sx[0] < 0.35:
        return None
    left, right = int(sx[1]), int(sx[1] + sx[2] * (STRINGS - 1))
    rows = flat[:, left:right].mean(1)
    sy = _best_comb(rows, (4, 5, 6), sx[2] * 0.8, sx[2] * 2.2)
    if sy[0] < 0.35:
        return None
    sy = _extend(rows, *sy)

    m = shear(a, b)
    src = []
    for px, py in ((sx[1], sy[1]), (right, sy[1]), (sx[1], sy[1] + sy[2])):
        qx, qy = m @ np.float32([px, py, 1])
        src.append([qx / scale + x0, qy / scale + y0])
    return np.float32(src), sy[3] - 1, (sx[0] + sy[0]) / 2


def _mark_shapes() -> list[tuple[str, np.ndarray]]:
    """Cerchietti e X di varie misure, da confrontare con quello che c'è sopra una corda."""
    size, c = 2 * MARK + 1, MARK
    shapes = []
    for thickness in (3, 6):
        for r in (10, 12, 14):
            ring = np.zeros((size, size), np.float32)
            cv2.circle(ring, (c, c), r, 1, thickness, cv2.LINE_AA)
            shapes.append(("o", ring))
        for r in (8, 10, 13):
            cross = np.zeros((size, size), np.float32)
            cv2.line(cross, (c - r, c - r), (c + r, c + r), 1, thickness, cv2.LINE_AA)
            cv2.line(cross, (c - r, c + r), (c + r, c - r), 1, thickness, cv2.LINE_AA)
            shapes.append(("x", cross))
    return [(name, cv2.GaussianBlur(shape, (5, 5), 0)) for name, shape in shapes]


MARK = 16  # raggio della zona guardata attorno a un segno
_SHAPES = _mark_shapes()
_ROUND = (np.hypot(*np.mgrid[-MARK : MARK + 1, -MARK : MARK + 1]) <= MARK).astype(np.float32)


def _mark_above(above: np.ndarray, cx: int) -> str | None:
    """'o', 'x' o niente sopra la corda che sta in cx."""
    bottom = np.pad(above, ((0, MARK + 10), (0, 0)))  # il segno può toccare il capotasto
    area = bottom[TOP - 36 - MARK : TOP - 16 + MARK, cx - 6 - MARK : cx + 7 + MARK].astype(np.float32)
    best, name = 0.5, None
    for kind, shape in _SHAPES:
        like = cv2.matchTemplate(area, shape, cv2.TM_CCOEFF_NORMED, mask=_ROUND)
        ink = cv2.matchTemplate(area, _ROUND, cv2.TM_CCORR) / _ROUND.sum()
        like = np.where(np.isfinite(like) & (ink > 0.08), like, 0)
        if float(like.max()) > best:
            best, name = float(like.max()), kind
    return name


@lru_cache(maxsize=4096)
def _disc(height: int, width: int, cx: float, cy: float, r: float) -> tuple[np.ndarray, np.ndarray]:
    """I punti di un cerchio: gli stessi per tutti i diagrammi con lo stesso numero di tasti."""
    yy, xx = np.mgrid[0:height, 0:width]
    return np.nonzero((xx - cx) ** 2 + (yy - cy) ** 2 <= r * r)


def _read_marks(ink: np.ndarray, corners: np.ndarray, frets: int) -> dict:
    """Legge pallini, cerchietti, X e barré dal riquadro raddrizzato."""
    width, height = SIDE * 2 + CELL * (STRINGS - 1), TOP + CELL * frets + 20
    dst = np.float32([[SIDE, TOP], [SIDE + CELL * (STRINGS - 1), TOP], [SIDE, TOP + CELL]])
    flat = cv2.warpAffine(ink, cv2.getAffineTransform(corners, dst), (width, height))

    def disc(cx: float, cy: float, r: float) -> float:
        return float(flat[_disc(height, width, cx, cy, r)].mean())

    dots = []
    for s in range(STRINGS):
        for f in range(frets):
            cx = SIDE + s * CELL
            cy = TOP + (f + 0.5) * CELL
            # Si guarda ai due lati della corda: la riga della corda da sola non è un pallino.
            # Il disco intero esclude l'arco di un barré, che è sottile.
            value = max(
                min(disc(cx - 8, cy + d, 3), disc(cx + 8, cy + d, 3), disc(cx, cy + d, 10) - 0.22) for d in (-6, 0, 6)
            )
            if value > 0.5:
                dots.append([s, f + 1])

    opened, muted = [], []
    above = flat[: TOP - 10].copy()  # senza il capotasto
    for s in range(STRINGS):
        if any(string == s for string, _ in dots):
            continue  # una corda premuta non è né vuota né muta
        mark = _mark_above(above, SIDE + s * CELL)
        if mark:
            (opened if mark == "o" else muted).append(s)

    # L'arco del barré attraversa gli spazi fra una corda e l'altra, dove non ci sono altri segni
    gaps = []
    for s in range(STRINGS - 1):
        cx = int(SIDE + (s + 0.5) * CELL)
        column = flat[TOP - 45 : TOP - 9, cx - 5 : cx + 6].mean(1)
        gaps.append(float(column.max()) > 0.35)
    barre = None
    if dots:
        first = min(f for _, f in dots)
        strings = [s for s, f in dots if f == first]
        low, high = min(strings), max(strings)
        # Un cerchietto o una X in mezzo escludono il barré: è inchiostro di quei segni, non di un arco
        if high - low >= 3 and all(gaps[low:high]) and not any(low < s < high for s in opened + muted):
            barre = [low, high, first]
            opened, muted = [], [s for s in muted if s < low]
    if barre is None:
        barre = _inner_barre(flat, dots)
        if barre:
            muted = [s for s in muted if not barre[0] <= s <= barre[1]]
            # Sotto il barré non si preme niente più in basso: lì c'è solo l'arco
            dots = [[s, f] for s, f in dots if f >= barre[2] or not barre[0] <= s <= barre[1]]
    return {"frets": frets, "first_fret": 1, "dots": dots, "open": opened, "muted": muted, "barre": barre}


def _inner_barre(flat: np.ndarray, dots: list[list[int]]) -> list[int] | None:
    """Barré segnato con un arco dentro la griglia, appena sopra i pallini che unisce."""
    for fret in sorted({f for _, f in dots}):
        strings = [s for s, f in dots if f == fret]
        first, last = min(strings), max(strings)
        if fret < 2 or last - first < 3:
            continue
        arched = 0
        for s in range(first, last):
            cx = int(SIDE + (s + 0.5) * CELL)
            rows = flat[TOP + (fret - 2) * CELL : TOP + (fret - 1) * CELL + 20, cx - 6 : cx + 7].min(1)
            rows = np.delete(rows, np.r_[0:8, 33:48])  # senza le righe dei tasti
            arched += float(rows.max()) > 0.25
        if arched >= last - first - 1:
            return [first, last, fret]
    return None


def find_diagrams(gray: np.ndarray, unit: float) -> list[dict]:
    """Tutti i diagrammi della pagina. unit = distanza fra due righe del pentagramma."""
    ink = _ink(gray)
    binary = (ink > 0.35).astype(np.uint8)
    # Le griglie sono componenti fitte: più righe verticali che attraversano righe orizzontali
    length = max(5, int(unit * 1.6))
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((length, 1), np.uint8))
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
    grid = cv2.morphologyEx(vertical | horizontal, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(grid)
    found = []
    for x, y, w, h, _ in stats[1:count]:
        if not (2 * unit < w < 9 * unit and 2 * unit < h < 11 * unit and 0.6 < h / w < 2.2):
            continue
        fit = _fit_grid(ink, int(x), int(y), int(w), int(h))
        if fit is None:
            continue
        corners, frets, quality = fit
        diagram = _read_marks(ink, corners, frets)
        if not diagram["dots"] and not diagram["open"]:
            continue
        x0, x1 = float(corners[0][0]), float(corners[1][0])
        y0 = float(corners[:2, 1].mean())
        diagram.update(box=[x0, y0, x1, y0 + float(corners[2][1] - corners[0][1]) * frets], quality=round(quality, 2))
        found.append(diagram)
    return found


def lowest_pitch(diagram: dict, tuning=(40, 45, 50, 55, 59, 64)) -> int | None:
    """La nota della corda più grave che suona."""
    offset = diagram.get("first_fret", 1) - 1
    played = {s: tuning[s] for s in diagram["open"]} | {s: tuning[s] + f + offset for s, f in diagram["dots"]}
    return played[min(played)] % 12 if played else None


def pitch_classes(diagram: dict, tuning=(40, 45, 50, 55, 59, 64)) -> set[int]:
    """Le note che il diagramma fa suonare, per confrontarle col nome dell'accordo."""
    offset = diagram.get("first_fret", 1) - 1
    notes = {(tuning[s] + f + offset) % 12 for s, f in diagram["dots"]}
    return notes | {tuning[s] % 12 for s in diagram["open"]}
