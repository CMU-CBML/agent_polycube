"""Mesh helpers for the region measurements: welding vertices at identical positions, and triangle adjacency."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def weld(V: np.ndarray, F: np.ndarray, digits: int = 6):
    uniq, inv = np.unique(V.round(digits), axis=0, return_inverse=True)
    F2 = inv.reshape(-1)[F]
    keep = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])
    return uniq, F2, np.nonzero(keep)[0]


def adjacency(F) -> dict[int, list[int]]:
    by_edge = defaultdict(list)
    for t, (a, b, c) in enumerate(F):
        for e in ((a, b), (b, c), (c, a)):
            by_edge[(min(e), max(e))].append(t)
    nb = defaultdict(list)
    for ts in by_edge.values():
        if len(ts) == 2:
            nb[ts[0]].append(ts[1])
            nb[ts[1]].append(ts[0])
    return nb
