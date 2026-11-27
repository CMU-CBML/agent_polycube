"""Exact local boundary-manifold tests for a union of axis-aligned voxels.

The link of a boundary vertex must be a single cycle. Testing all 256 octant
patterns catches point-only defects as well as the diagonal edge contacts.
Coordinates refer to the supplied occupancy lattice, not CAD coordinates.
"""
from itertools import product

import numpy as np

OCTANTS = tuple(product(range(2), repeat=3))


def _link(pattern):
    edges = set()
    for i, octant in enumerate(OCTANTS):
        if not (pattern >> i) & 1:
            continue
        for axis in range(3):
            neighbour = list(octant)
            neighbour[axis] ^= 1
            if (pattern >> OCTANTS.index(tuple(neighbour))) & 1:
                continue
            other = [k for k in range(3) if k != axis]
            edges.add(tuple(sorted(2 * k + octant[k] for k in other)))
    graph = {}
    for a, b in edges:
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
    if not graph:
        return False, False
    seen, todo = set(), [next(iter(graph))]
    while todo:
        v = todo.pop()
        if v not in seen:
            seen.add(v)
            todo.extend(graph[v] - seen)
    bad_degree = any(len(v) != 2 for v in graph.values())
    disconnected = len(seen) != len(graph)
    return bad_degree or disconnected, disconnected and not bad_degree


_LINKS = [_link(i) for i in range(256)]
BAD_VERTEX = np.array([r[0] for r in _LINKS])
POINT_ONLY = np.array([r[1] for r in _LINKS])


def defects(occ):
    """Return every critical edge segment and vertex, including boundary padding.

Vertex counts include vertices incident on critical edges; point-only counts
identify disconnected links whose degrees are all two. No topology target is
inferred, and no voxel is changed.
"""
    occ = np.asarray(occ, dtype=bool)
    if occ.ndim != 3 or min(occ.shape) < 1:
        raise ValueError('occupancy must be a nonempty 3D array')
    pad = np.pad(occ, 1)
    patterns = np.zeros(tuple(n + 1 for n in occ.shape), dtype=np.uint8)
    for i, d in enumerate(OCTANTS):
        patterns |= pad[tuple(slice(d[k], d[k] + occ.shape[k] + 1)
                              for k in range(3))].astype(np.uint8) << i
    vertices = np.argwhere(BAD_VERTEX[patterns])
    points = np.argwhere(POINT_ONLY[patterns])
    edges = []
    for axis in range(3):
        other = [k for k in range(3) if k != axis]
        s1 = np.roll(pad, -1, axis=other[0])
        s2 = np.roll(pad, -1, axis=other[1])
        s12 = np.roll(s1, -1, axis=other[1])
        mask = (pad & s12 & ~s1 & ~s2) | (s1 & s2 & ~pad & ~s12)
        for c in np.argwhere(mask):
            start = c - 1
            start[other] += 1
            end = start.copy()
            end[axis] += 1
            cells = []
            for u, v in product(range(2), repeat=2):
                q = c - 1
                q[other] += [u, v]
                cells.append(q.tolist())
            edges.append({'axis': 'xyz'[axis], 'start': start.tolist(),
                          'end': end.tolist(), 'incident_cells': cells})
    return {'valid': not edges and not len(vertices),
            'edge_count': len(edges), 'vertex_count': len(vertices),
            'point_only_vertex_count': len(points),
            'edges': edges, 'vertices': vertices.tolist(),
            'point_only_vertices': points.tolist()}
