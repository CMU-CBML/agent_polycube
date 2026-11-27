"""Reading a triangle mesh and the facts that follow from it alone.  No model is involved here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (n, 3) and triangles (m, 3); polygons are fanned into triangles."""
    verts, faces = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
            faces += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return np.asarray(verts, float), np.asarray(faces, int)


def facts(V: np.ndarray, F: np.ndarray) -> dict:
    """Bounding box, closedness, components and genus.  Identical positions are welded first, so a mesh
    stored with split seams still reads as closed."""
    uniq, inv = np.unique(V.round(9), axis=0, return_inverse=True)
    F2 = inv.reshape(-1)[F]
    F2 = F2[(F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])]
    e = np.sort(np.concatenate([F2[:, [0, 1]], F2[:, [1, 2]], F2[:, [2, 0]]]), axis=1)
    edges, counts = np.unique(e, axis=0, return_counts=True)
    used = np.unique(F2)
    chi = len(used) - len(edges) + len(F2)
    parent = np.arange(len(uniq))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    components = len({find(i) for i in used})
    closed = bool((counts == 2).all())
    lo, hi = uniq[used].min(0), uniq[used].max(0)
    return {
        "bbox_min": [round(float(v), 4) for v in lo],
        "bbox_max": [round(float(v), 4) for v in hi],
        "bbox_size": [round(float(v), 4) for v in hi - lo],
        "triangles": int(len(F2)),
        "closed_manifold": closed,
        "boundary_edges": int((counts == 1).sum()),
        "nonmanifold_edges": int((counts > 2).sum()),
        "components": components,
        "euler_characteristic": int(chi),
        "genus": int((2 * components - chi) // 2) if closed else None,
        "genus_meaning": "number of independent through-tunnels of the closed solid",
    }
