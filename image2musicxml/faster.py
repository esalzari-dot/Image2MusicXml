"""Versioni più rapide, a parità di risultato, di funzioni lente di homr."""

from __future__ import annotations

import numpy as np


def find_simplex(self, points: np.ndarray) -> np.ndarray:
    """DelaunayTriangulation.find_simplex: gli stessi conti di homr, su tutti i triangoli insieme."""
    points = np.atleast_2d(points)
    result = np.full(len(points), -1, dtype=np.int32)
    if self.simplices is None or not len(self.simplices):
        return result
    ready = getattr(self, "_corners", None)
    if ready is None:
        corners = self.points[self.simplices]
        x0, y0, x1, y1, x2, y2 = (corners[:, i, k] for i in range(3) for k in range(2))
        denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        usable = ~(np.abs(denominator) < 1e-10)
        ready = self._corners = (y1 - y2, x2 - x1, y2 - y0, x0 - x2, x2, y2, np.where(usable, denominator, 1), usable)
    ax, ay, bx, by, x2, y2, denominator, usable = ready
    for i, (x, y) in enumerate(points):
        a = (ax * (x - x2) + ay * (y - y2)) / denominator
        b = (bx * (x - x2) + by * (y - y2)) / denominator
        inside = usable & (a >= -1e-10) & (b >= -1e-10) & (1 - a - b >= -1e-10)
        first = int(inside.argmax())
        if inside[first]:
            result[i] = first
    return result


def install() -> None:
    from homr.staff_dewarping import DelaunayTriangulation

    DelaunayTriangulation.find_simplex = find_simplex
