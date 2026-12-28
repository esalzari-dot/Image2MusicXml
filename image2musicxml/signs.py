"""Trova i simboli di segno e coda disegnati sopra i pentagrammi."""

from __future__ import annotations

import cv2
import numpy as np

# Sagome 24x32 (un bit per punto) ricavate dai font liberi Bravura, Leipzig ed Emmentaler: tipo, larghezza/altezza, punti.
# Del segno c'è solo il corpo, senza i due puntini.
_SHAPES = (
    ("segno", 0.69, "00000c0fc01c1ff01c3ff03873f83061f870e1f8e0e0f0e0f001c0f80180fc03807f07007fe7003ffe001fff0007ffc003ffe001fff0007ff8007ffc00e1fe01c07f01c01f03800f038707071f87061f860e1f861c1fcc1c0ff83803f0300000"),
    ("segno", 0.71, "07c0000ff0073ff80e71f81c70f81860f838e07870f00060f000e0f801c07e03807f83803fe7001ffe000ffe0007ff8001ffe000fff0007ff800e7fc00c1fe01c07e03803e03000f07000f0e0e070c1f061c1f06381f0e301fdc700ff06007e0"),
    ("segno", 0.67, "0fc0071ce00e70301c70381cf07838f0fc70f0fc70f078e0f838c07c01c07e03803f03001fc7000ffe0007fc0001fe00007f80003fe0007ff000e3f800c0fc01c07e03803e031c1f071e0f0e3f0f0e3f0f1c1e0f381c0e380c0e700738e003f0"),
    ("coda", 0.91, "000800000800000800000800001800007f0001cb800389c00388e00708e00708f00f08f00f08f00f08f00f0878ffffffffffff0f08f00f08f00f08f00708f00708e00788e00389c00189c000fb80007e00000800000800000800000800000800"),
    ("coda", 0.82, "00180000180000180000180000ff0001fb800399c00799e00718e00f18f00f18f01f18f81f18f81f18f81f1878ffffffffffff1e18781e18781e18f81f18f80f18f00f18f00718e00799e00399c001ff8000fe00001800001800001800001800"),
    ("coda", 0.77, "001800001800001800001800001800007e0000db000199800399c00318c00718e00718e00718e00718e00718e0ffffffffffff0718e00718e00718e00718e00718e00318c00399c001998000db00007e00001800001800001800001800001800"),
)
_TEMPLATES = [
    (kind, ratio, np.unpackbits(np.frombuffer(bytes.fromhex(bits), np.uint8)).reshape(32, 24).astype(np.float32))
    for kind, ratio, bits in _SHAPES
]


def _likeness(shape: np.ndarray, kind: str) -> float:
    ratio = shape.shape[1] / shape.shape[0]
    small = cv2.GaussianBlur(cv2.resize(shape.astype(np.float32), (24, 32), interpolation=cv2.INTER_AREA), (9, 9), 2)
    best = 0.0
    for name, wanted, template in _TEMPLATES:
        if name == kind and 0.7 < ratio / wanted < 1.45:
            soft = cv2.GaussianBlur(template, (9, 9), 2)
            best = max(best, float(np.corrcoef(small.ravel(), soft.ravel())[0, 1]))
    return best


def _four_windows(shape: np.ndarray) -> bool:
    """La croce della coda divide l'ovale in quattro spazi chiusi, simili fra loro."""
    padded = np.pad(shape.astype(np.uint8), 1)
    count, _, stats, centers = cv2.connectedComponentsWithStats(1 - padded, connectivity=4)
    holes = [i for i in range(1, count) if stats[i, 0] > 0 and stats[i, 4] >= 0.004 * shape.size]
    if len(holes) != 4:
        return False
    areas = stats[holes, 4]
    middle = centers[holes].mean(0) / [padded.shape[1], padded.shape[0]]
    return bool(areas.min() > 0.4 * areas.max() and np.abs(middle - 0.5).max() < 0.12)


def find_signs(ink: np.ndarray, bands: list[tuple[int, int]], unit: float) -> list[dict]:
    """ink = inchiostro 0..1; bands = strisce di pagina sopra i sistemi, dove questi simboli si scrivono."""
    found = []
    for top, bottom in bands:
        top = max(0, top)
        strip = (ink[top:bottom] > 0.4).astype(np.uint8)
        if strip.size == 0:
            continue
        count, labels, stats, _ = cv2.connectedComponentsWithStats(strip, connectivity=8)
        for i in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[i])
            if not (1.2 * unit < w < 5 * unit and 1.7 * unit < h < 6 * unit and area > 0.12 * w * h):
                continue
            shape = labels[y : y + h, x : x + w] == i
            coda, segno = max(_likeness(shape, "coda"), 0.9 if _four_windows(shape) else 0), _likeness(shape, "segno")
            if max(coda, segno) > 0.62:
                kind = "coda" if coda > segno else "segno"
                found.append({"kind": kind, "x": x + w / 2, "y": top + y + h / 2, "score": round(max(coda, segno), 2)})
    return found
