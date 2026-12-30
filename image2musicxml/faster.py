"""Versioni più rapide, a parità di risultato, di funzioni lente di homr."""

from __future__ import annotations

import math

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


def connect_staff_lines(staff_lines: list, unit_size: float) -> list:
    """staff_detection.connect_staff_lines, con is_overlapping_extrapolated scritto dentro il ciclo.

    Gira più di mille volte per pagina su centinaia di frammenti: quello che dipende da un
    frammento solo si calcola una volta e si tiene accanto alla riga che finisce con lui.
    """
    from homr import constants
    from homr.staff_detection import StaffLineSegment

    max_gap, tolerance = constants.max_line_gap_size(unit_size), constants.tolerance_for_staff_line_detection(unit_size)
    shortest = constants.is_short_line(unit_size)
    result: list[list] = []
    active: list[list] = []  # [riga, x, y, metà larghezza, pendenza, bordo destro] dell'ultimo frammento
    last_cleanup = 0.0
    # Come in homr: da sinistra a destra, e a parità di posizione dall'ultimo al primo
    for current in reversed(sorted(staff_lines, key=lambda box: box.bottom_left[0], reverse=True)):
        left_edge = current.bottom_left[0]
        if left_edge - last_cleanup > max_gap:
            active = [a for a in active if left_edge - a[5] < max_gap]
            last_cleanup = left_edge
        (x, y), size, angle = current.box
        if size[0] < shortest:
            continue
        half, slope, right_edge = size[0] // 2, math.tan(angle * math.pi / 180.0), current.bottom_right[0]
        connected = False
        for a in active:
            _, ax, ay, a_half, a_slope, _ = a
            middle = (ax + x) * 0.5
            if ax > x:
                far = middle - x - half > max_gap or ax - middle - a_half > max_gap
            else:
                far = middle - ax - a_half > max_gap or x - middle - half > max_gap
            if not far and abs(((middle - ax) * a_slope + ay) - ((middle - x) * slope + y)) <= tolerance:
                a[0].append(current)
                a[1:] = x, y, half, slope, right_edge
                connected = True
        if not connected:
            line = [current]
            result.append(line)
            active.append([line, x, y, half, slope, right_edge])
    result.sort(key=lambda lines: lines[0].box[0][1])
    return [StaffLineSegment(i, lines) for i, lines in enumerate(result)]


def get_at(self, x: float):
    """Staff.get_at: il punto del pentagramma più vicino a x."""
    from homr import constants

    known = getattr(self, "_columns", None)
    if known is None or known[0] is not self.grid or len(known[1]) != len(self.grid):
        known = self._columns = (self.grid, np.array([p.x for p in self.grid], dtype=float))
    distance = np.abs(known[1] - x)
    closest = int(distance.argmin())
    return None if distance[closest] > constants.staff_position_tolerance else self.grid[closest]


def install() -> None:
    from homr import staff_detection
    from homr.model import Staff
    from homr.staff_dewarping import DelaunayTriangulation

    DelaunayTriangulation.find_simplex = find_simplex
    staff_detection.connect_staff_lines = connect_staff_lines
    Staff.get_at = get_at
