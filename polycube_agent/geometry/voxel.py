"""Solid occupancy on a regular grid, by ray-crossing parity.

The small offsets in the sample grid keep sample points off the axis-aligned faces a CAD part is full of.
"""

from __future__ import annotations

import numpy as np


def parity_occupancy(tris: np.ndarray, xs, ys, zs) -> np.ndarray:
    """Inside test along +z at every (xs, ys, zs) sample, by crossing parity."""
    occ = np.zeros((len(xs), len(ys), len(zs)), bool)
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    usable = np.abs(d) > 1e-14
    a, b, c, d = a[usable], b[usable], c[usable], d[usable]
    crossings = [[[] for _ in ys] for _ in xs]
    for t in range(len(a)):
        lo = np.minimum(np.minimum(a[t], b[t]), c[t])
        hi = np.maximum(np.maximum(a[t], b[t]), c[t])
        i0, i1 = np.searchsorted(xs, lo[0]), np.searchsorted(xs, hi[0])
        j0, j1 = np.searchsorted(ys, lo[1]), np.searchsorted(ys, hi[1])
        if i0 >= i1 or j0 >= j1:
            continue
        gx, gy = np.meshgrid(xs[i0:i1], ys[j0:j1], indexing="ij")
        w0 = ((b[t, 1] - c[t, 1]) * (gx - c[t, 0]) + (c[t, 0] - b[t, 0]) * (gy - c[t, 1])) / d[t]
        w1 = ((c[t, 1] - a[t, 1]) * (gx - c[t, 0]) + (a[t, 0] - c[t, 0]) * (gy - c[t, 1])) / d[t]
        w2 = 1 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        z = w0 * a[t, 2] + w1 * b[t, 2] + w2 * c[t, 2]
        for ii, jj in np.argwhere(inside):
            crossings[i0 + ii][j0 + jj].append(z[ii, jj])
    for i in range(len(xs)):
        for j in range(len(ys)):
            h = crossings[i][j]
            if h:
                h = np.sort(np.asarray(h))
                occ[i, j] = ((len(h) - np.searchsorted(h, zs)) % 2) == 1
    return occ


def voxelise(tris: np.ndarray, pitch: float):
    pts = tris.reshape(-1, 3)
    lo, hi = pts.min(0), pts.max(0)
    dims = np.maximum(np.ceil((hi - lo) / pitch).astype(int), 1)
    grids = [lo[k] + (np.arange(dims[k]) + 0.5 + (0.0137, 0.0071, 0.0)[k]) * pitch for k in range(3)]
    return parity_occupancy(tris, *grids), grids, lo, hi
