"""Exact topology of the part's material, and of any box-shaped region of it.

The part is voxelised and each solid voxel taken as a closed unit cube.  For such a union of cubes the Betti
numbers are exact counts, with no approximation beyond the voxelisation itself:

    chi = vertices - edges - ... = V - E + F - C          (cells of the cube complex, counted directly)
    b0  = pieces of material (cubes touching at a face, edge or corner are one piece: 26-connected)
    b2  = pockets of air sealed inside (6-connected air, the complement's convention)
    b1  = b0 + b2 - chi                                   (tunnels: the genus, for a part with no voids)

The voxelisation is checked, not trusted: the whole part's b1 must equal the genus the mesh itself gives by
Euler's formula (V - E + F = 2 - 2g, exact on the triangles).  If they differ the grid is refined until they
agree, and if they never do the region's topology is reported as unreliable rather than used.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .voxel import voxelise

AXES = "xyz"
S26 = np.ones((3, 3, 3), bool)
S6 = ndimage.generate_binary_structure(3, 1)


def euler(occ: np.ndarray) -> int:
    """Euler characteristic of the union of closed unit cubes at the True cells."""
    p = np.pad(occ, 1)
    C = int(p.sum())
    # a face, edge or vertex of the complex exists where any cube incident to it is solid
    F = sum(int((p[tuple(sl)] | p[tuple(sr)]).sum()) for sl, sr in _pairs(p.ndim))
    E = sum(int(np.logical_or.reduce([p[tuple(s)] for s in group]).sum()) for group in _quads(p.ndim))
    V = int(np.logical_or.reduce([p[tuple(s)] for s in _octs()]).sum())
    return V - E + F - C


def _pairs(nd):
    for a in range(nd):
        lo = [slice(None)] * nd; hi = [slice(None)] * nd
        lo[a] = slice(0, -1); hi[a] = slice(1, None)
        yield lo, hi


def _quads(nd):
    # edges parallel to axis a: the four cubes around them differ in the other two axes
    for a in range(nd):
        b, c = [k for k in range(nd) if k != a]
        group = []
        for db in (0, 1):
            for dc in (0, 1):
                s = [slice(None)] * nd
                s[b] = slice(db, p_len(db)); s[c] = slice(dc, p_len(dc))
                group.append(s)
        yield group


def p_len(d):
    return None if d == 1 else -1


def _octs():
    out = []
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                out.append([slice(dx, p_len(dx)), slice(dy, p_len(dy)), slice(dz, p_len(dz))])
    return out


def betti(occ: np.ndarray) -> tuple[int, int, int]:
    if not occ.any():
        return 0, 0, 0
    b0 = int(ndimage.label(occ, structure=S26)[1])
    air, n_air = ndimage.label(~np.pad(occ, 1), structure=S6)
    b2 = n_air - 1                                   # every air component but the one outside
    return b0, b0 + b2 - euler(occ), b2


class Material:
    """The part's material on a voxel grid whose topology has been checked against the mesh."""

    def __init__(self, V: np.ndarray, F: np.ndarray, mesh_genus: int, cells: int = 400, max_cells: int = 900):
        tris = V[F]
        span = float((V.max(0) - V.min(0)).max())
        self.checks = []
        while True:
            pitch = span / cells
            occ, grids, lo, hi = voxelise(tris, pitch)
            b = betti(occ)
            self.checks.append({"cells": cells, "pitch": round(pitch, 5), "b0": b[0], "b1": b[1], "b2": b[2]})
            if b[1] == mesh_genus or cells >= max_cells:
                break
            cells = int(cells * 1.5)
        self.occ, self.grids, self.pitch = occ, grids, pitch
        self.reliable = b[1] == mesh_genus
        self.mesh_genus = mesh_genus

    def box_mask(self, box: list[tuple[float, float]]) -> np.ndarray:
        sel = [(self.grids[k] >= box[k][0]) & (self.grids[k] < box[k][1]) for k in range(3)]
        return sel[0][:, None, None] & sel[1][None, :, None] & sel[2][None, None, :]

    def region(self, box) -> np.ndarray:
        return self.occ & self.box_mask(box)
