"""Trova e legge i diagrammi degli accordi per chitarra disegnati sullo spartito.

Un diagramma viene restituito così com'è stampato:
  dots  = [[corda, tasto], ...]   corda 0 = Mi grave, tasto contato dall'alto del riquadro
  open  = [corda, ...]            cerchietto sopra la corda
  muted = [corda, ...]            X sopra la corda
  barre = [prima corda, ultima corda, tasto] oppure None
Una corda senza alcun segno resta senza segno.
"""

from __future__ import annotations

import cv2
import numpy as np

STRINGS = 6
CELL = 40  # lato di una cella nel riquadro raddrizzato
TOP = 60  # spazio sopra il capotasto (cerchietti, X, arco del barré)
SIDE = 40


def _ink(gray: np.ndarray) -> np.ndarray:
    """Inchiostro 0..1, indipendente dalla luce della foto."""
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


def _read_marks(ink: np.ndarray, corners: np.ndarray, frets: int) -> dict:
    """Legge pallini, cerchietti, X e barré dal riquadro raddrizzato."""
    width, height = SIDE * 2 + CELL * (STRINGS - 1), TOP + CELL * frets + 20
    dst = np.float32([[SIDE, TOP], [SIDE + CELL * (STRINGS - 1), TOP], [SIDE, TOP + CELL]])
    flat = cv2.warpAffine(ink, cv2.getAffineTransform(corners, dst), (width, height))
    yy, xx = np.mgrid[0:height, 0:width]

    def disc(cx: float, cy: float, r: float) -> float:
        return float(flat[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r].mean())

    def circle(cx: float, cy: float) -> bool:
        """Un anello scuro tutt'intorno a un centro chiaro."""
        if disc(cx, cy, 4) > 0.35:
            return False
        for r in (9, 11, 13, 15):
            angles = np.arange(16) * np.pi / 8
            px = np.clip(np.round(cx + r * np.cos(angles)).astype(int), 0, width - 1)
            py = np.clip(np.round(cy + r * np.sin(angles)).astype(int), 0, height - 1)
            around = np.max([flat[np.clip(py + d, 0, height - 1), px] for d in (-1, 0, 1)], axis=0)
            if (around > 0.3).mean() > 0.85:
                return True
        return False

    dots = []
    for s in range(STRINGS):
        for f in range(frets):
            cx = SIDE + s * CELL
            # Si guarda ai due lati della corda: la riga della corda da sola non è un pallino
            value = max(
                min(disc(cx - 8, TOP + (f + 0.5) * CELL + d, 3), disc(cx + 8, TOP + (f + 0.5) * CELL + d, 3))
                for d in (-6, 0, 6)
            )
            if value > 0.5:
                dots.append([s, f + 1])

    opened, muted = [], []
    for s in range(STRINGS):
        cx = SIDE + s * CELL
        spots = [(cx + dx, TOP - d) for d in range(18, 34, 2) for dx in (-4, 0, 4)]
        if any(circle(*spot) for spot in spots):
            opened.append(s)
        elif any(
            disc(x, y, 4) > 0.6
            and min(disc(x + i, y + j, 3) for i in (-7, 7) for j in (-7, 7)) > 0.35
            and max(disc(x + i, y + j, 2) for i, j in ((-10, 0), (10, 0), (0, -10))) < 0.35
            for x, y in spots
        ):
            muted.append(s)

    # L'arco del barré attraversa gli spazi fra una corda e l'altra, dove non ci sono altri segni
    gaps = []
    for s in range(STRINGS - 1):
        cx = int(SIDE + (s + 0.5) * CELL)
        column = flat[TOP - 45 : TOP - 9, cx - 5 : cx + 6].mean(1)
        gaps.append(float(column.max()) > 0.35)
    barre = None
    if sum(gaps) >= 3 and dots:
        by_fret: dict[int, list[int]] = {}
        for s, f in dots:
            by_fret.setdefault(f, []).append(s)
        first = min(by_fret)
        if len(by_fret[first]) >= 2:
            barre = [min(by_fret[first]), max(by_fret[first]), first]
            opened, muted = [], [s for s in muted if s < barre[0]]
    return {"frets": frets, "first_fret": 1, "dots": dots, "open": opened, "muted": muted, "barre": barre}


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


def pitch_classes(diagram: dict, tuning=(40, 45, 50, 55, 59, 64)) -> set[int]:
    """Le note che il diagramma fa suonare, per confrontarle col nome dell'accordo."""
    offset = diagram.get("first_fret", 1) - 1
    notes = {(tuning[s] + f + offset) % 12 for s, f in diagram["dots"]}
    return notes | {tuning[s] % 12 for s in diagram["open"]}
