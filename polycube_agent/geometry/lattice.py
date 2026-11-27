"""The grid as text, as cells, as hexahedra (VTK) and as their surface (STL), with its topology and how well it
overlaps the source.  Each cell is also a 4x4x4 block of sub-cells for occupancy and topology; this is not
partition.topology, which uses a closed-cube complex.
"""
from __future__ import annotations

import itertools
import re
import struct
from pathlib import Path

import numpy as np
from scipy import ndimage

from .voxel import parity_occupancy
from .mesh import load_obj

SUB = 4
SIX = ndimage.generate_binary_structure(3, 1)


def read_obj(path):
    V, F = load_obj(Path(path))
    return V[F]


def read_stl(path: Path):
    data = path.read_bytes()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data):
            rec = np.frombuffer(data[84:], dtype=np.dtype(
                [("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n)
            return rec["v"].astype(float)
    tris, cur = [], []
    for line in data.decode(errors="ignore").splitlines():
        s = line.split()
        if s and s[0] == "vertex":
            cur.append([float(x) for x in s[1:4]])
            if len(cur) == 3:
                tris.append(cur)
                cur = []
    return np.asarray(tris, float)


def voxelise_polycube(tris: np.ndarray):
    pts = tris.reshape(-1, 3)
    lo = np.floor(pts.min(0) + 1e-6)
    hi = np.ceil(pts.max(0) - 1e-6)
    cells = (hi - lo).astype(int)
    step = 1.0 / SUB
    # A sub-cell centre is also the centre of its STL quad, which is exactly
    # where that quad's diagonal runs: an un-nudged ray lands on the shared edge
    # of two triangles, counts twice, and every cell reads as empty.  The nudge
    # stays far inside the sub-cell, so it cannot change which cell is sampled.
    nudge = (0.0137, 0.0071, 0.0)
    axes = [lo[k] + (np.arange(cells[k] * SUB) + 0.5 + nudge[k]) * step for k in range(3)]
    return parity_occupancy(tris, *axes), lo.astype(int), cells


# ------------------------------------------------------------ topology -------
def topology(occ: np.ndarray) -> dict:
    pad = np.pad(occ, 1)
    verts, edges, quads = set(), set(), 0
    eye = np.eye(3, dtype=int)
    for axis in range(3):
        face = pad ^ np.roll(pad, -1, axis=axis)
        other = [k for k in range(3) if k != axis]
        for cell in np.argwhere(face):
            base = cell + eye[axis]
            corners = []
            for du, dv in ((0, 0), (0, 1), (1, 1), (1, 0)):
                off = np.zeros(3, int)
                off[other[0]], off[other[1]] = du, dv
                corners.append(tuple(base + off))
            quads += 1
            verts.update(corners)
            edges.update(tuple(sorted((corners[k], corners[(k + 1) % 4]))) for k in range(4))
    chi = len(verts) - len(edges) + quads
    comps = ndimage.label(occ, structure=SIX)[1]
    air, n_air = ndimage.label(~pad, structure=SIX)
    outer = {air[0, 0, 0]}
    cavities = n_air - len(outer)
    surfaces = comps + cavities
    # non-manifold: an edge shared by exactly two diagonal occupied sub-cells
    pinches = 0
    for axis in range(3):
        o = [k for k in range(3) if k != axis]
        a = pad
        s1 = np.roll(a, -1, axis=o[0])
        s2 = np.roll(a, -1, axis=o[1])
        s12 = np.roll(s1, -1, axis=o[1])
        pinches += int(((a & s12 & ~s1 & ~s2) | (s1 & s2 & ~a & ~s12)).sum())
    return {"genus": (2 * surfaces - chi) // 2, "components": int(comps),
            "cavities": int(cavities), "chi": int(chi), "pinch_edges": pinches}


# ------------------------------------------------------------ cells ----------
def classify_cell(block: np.ndarray) -> dict:
    n = int(block.sum())
    if n == 64:
        return {"type": "cube"}
    if n == 0:
        return {"type": "empty"}
    empty = ~block
    for axis in range(3):
        through = empty.all(axis=axis)                       # columns empty end to end
        if through.any() and np.array_equal(empty, np.broadcast_to(
                np.expand_dims(through, axis), empty.shape)):
            return {"type": "through_hole", "axis": "xyz"[axis],
                    "hole_cells": int(through.sum())}
    return {"type": "other", "filled_subcells": n}


def cell_table(occ: np.ndarray, cells) -> list[dict]:
    rows = []
    for i, j, k in itertools.product(*(range(c) for c in cells)):
        block = occ[i * SUB:(i + 1) * SUB, j * SUB:(j + 1) * SUB, k * SUB:(k + 1) * SUB]
        info = classify_cell(block)
        if info["type"] != "empty":
            rows.append({"cell": [i, j, k], **info})
    return rows





HEADER = re.compile(r"grid\s+x=(\d+)\s+y=(\d+)\s+z=(\d+)")
LAYER = re.compile(r"^\s*layer\s+y\s*=\s*(\d+)\s*$")
TOKEN = re.compile(r"^(#|\.|T[xyz])$")


class GridFormatError(ValueError):
    """All independently identifiable syntax defects; never guess missing cells."""

    def __init__(self, errors):
        self.errors = errors
        super().__init__("; ".join(errors))


def parse_layers(text: str) -> np.ndarray:
    """Parse once for both writing and building; collect errors before allocating the grid."""
    dims = None
    layer = None
    row = 0
    seen = set()
    errors = []
    rows = []

    def finish_layer():
        if layer is not None and row != dims[2]:
            errors.append(f"layer y={layer}: {row} rows, expected {dims[2]}")

    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#") and dims is None and HEADER.search(line):
            nx, ny, nz = (int(v) for v in HEADER.search(line).groups())
            if min(nx, ny, nz) <= 0 or nx * ny * nz > 250000:
                # Without usable dimensions, later row/layer errors cannot be diagnosed reliably.
                raise GridFormatError([f"line {number}: grid dimensions must be positive and at most 250000 cells"])
            dims = (nx, ny, nz)
            continue
        if line.startswith("#") and layer is None:      # header/legend comments precede the layers;
            continue                                      # inside a layer a leading "#" is a cube token
        m = LAYER.match(line)
        if m:
            if dims is None:
                errors.append(f"line {number}: layer before grid header")
                continue
            finish_layer()
            layer = int(m.group(1))
            if not 0 <= layer < dims[1] or layer in seen:
                errors.append(f"line {number}: bad or repeated layer y={layer}")
            seen.add(layer)
            row = 0
            continue
        if layer is None:
            errors.append(f"line {number}: cells before any layer")
            continue
        tokens = line.split()
        if len(tokens) != dims[0]:
            errors.append(f"line {number}: {len(tokens)} tokens, expected {dims[0]}")
        bad = [t for t in tokens if not TOKEN.match(t)]
        if bad:
            errors.append(f"line {number}: unknown tokens {bad}")
        if row >= dims[2]:
            errors.append(f"line {number}: layer y={layer} has more than {dims[2]} rows")
        rows.append((layer, row, tokens))
        row += 1
    if dims is None:
        raise GridFormatError(errors + ["missing grid header"])
    finish_layer()
    if seen != set(range(dims[1])):
        errors.append(f"layers present {sorted(seen)}, expected 0..{dims[1] - 1}")
    if errors:
        raise GridFormatError(errors)
    grid = np.full(dims, ".", dtype=object)
    for y, z, tokens in rows:
        grid[:, y, z] = tokens
    return grid


def cell_block(token: str) -> np.ndarray:
    block = np.ones((SUB,) * 3, bool)
    if token == ".":
        return np.zeros_like(block)
    if token == "#":
        return block
    axis = "xyz".index(token[-1])
    lo, hi = SUB // 4, SUB - SUB // 4                      # centred 2x2 opening, through the cell
    sl = [slice(lo, hi)] * 3
    sl[axis] = slice(None)
    block[tuple(sl)] = False
    return block


def occupancy(grid: np.ndarray) -> np.ndarray:
    nx, ny, nz = grid.shape
    occ = np.zeros((nx * SUB, ny * SUB, nz * SUB), bool)
    for x in range(nx):
        for y in range(ny):
            for z in range(nz):
                occ[x * SUB:(x + 1) * SUB, y * SUB:(y + 1) * SUB, z * SUB:(z + 1) * SUB] = \
                    cell_block(grid[x, y, z])
    return occ


def write_stl(occ: np.ndarray, path: Path) -> None:
    """Boundary quads of the sub-cell union, in cell units (one cell = 1)."""
    pad = np.pad(occ, 1)
    tris = []
    eye = np.eye(3, dtype=int)
    for axis in range(3):
        o = [k for k in range(3) if k != axis]
        diff = pad.astype(np.int8) - np.roll(pad, -1, axis=axis).astype(np.int8)
        for sign in (1, -1):                              # +1: solid below, face normal +axis
            for cell in np.argwhere(diff == sign):
                base = cell + eye[axis] - 1
                c = []
                for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    p = base.astype(float).copy()
                    p[o[0]] += du
                    p[o[1]] += dv
                    c.append(p / SUB)
                if sign < 0:
                    c = c[::-1]
                if (axis == 1):                           # keep outward winding consistent
                    c = c[::-1]
                tris += [(c[0], c[1], c[2]), (c[0], c[2], c[3])]
    with open(path, "wb") as fh:
        fh.write(b"eval_ascii_layers".ljust(80, b" "))
        fh.write(struct.pack("<I", len(tris)))
        for t in tris:
            fh.write(struct.pack("<3f", 0, 0, 0))
            for v in t:
                fh.write(struct.pack("<3f", *v))
            fh.write(b"\0\0")



def thc_runs(grid: np.ndarray) -> tuple[dict, list]:
    """The cubes a through-hole cell's opening runs into, cube after cube along its axis until air:
    each is split like the THC, a solid column and four hexahedra around it.  Returns ({cube: axes it is split
    along}, conflicts): runs that end in something other than air or a THC of the same axis, and cubes split along
    two axes; neither is resolved here."""
    grid = np.asarray(grid, dtype=object)
    shape = grid.shape
    tok = lambda c: grid[c] if all(0 <= c[k] < shape[k] for k in range(3)) else "."
    split, conflicts = {}, []
    for c in map(tuple, np.argwhere(np.isin(grid, ["Tx", "Ty", "Tz"]))):
        k = "xyz".index(grid[c][1])
        for s in (-1, 1):
            q = list(c); q[k] += s
            while tok(tuple(q)) == "#":
                split.setdefault(tuple(q), set()).add(k); q[k] += s
            end = tok(tuple(q))
            if end not in (".", "#") and end != grid[c]:
                conflicts.append({"thc": list(c), "run_ends_at": list(q), "token": end})
    conflicts += [{"cube": list(c), "split_along": sorted("xyz"[k] for k in ks)} for c, ks in split.items() if len(ks) > 1]
    return split, conflicts


def cell_faces(grid: np.ndarray) -> tuple[list, list]:
    """The surface as the hexahedra see it: one quad per plain cell face; a through-hole cell is four
    hexahedra, so its opening face is four trapezoids (corner to opening corner) and its passage four walls; a cube
    in a run (thc_runs) shows the same pattern where it meets air.
    Returns (quads, conflicts): quads as (four corners, outward normal) in cell units."""
    grid = np.asarray(grid, dtype=object)
    shape = grid.shape
    a, b = SUB // 4 / SUB, 1 - SUB // 4 / SUB              # the opening, as in cell_block
    tok = lambda c: grid[c] if all(0 <= c[k] < shape[k] for k in range(3)) else "."
    split, conflicts = thc_runs(grid)

    def footprint(c, k):                                    # what a cell shows on its face normal to axis k
        t = tok(c)
        if t == ".":
            return None
        if t[0] == "T" and "xyz".index(t[1]) == k:
            return "ring"
        return "full"

    quads = []
    sq = ((0, 0), (1, 0), (1, 1), (0, 1))
    inner = ((a, a), (b, a), (b, b), (a, b))
    for k in range(3):
        i, j = [m for m in range(3) if m != k]

        def point(c, kk, u, v):
            p = np.array(c, float); p[k] = kk; p[i] += u; p[j] += v
            return p
        for c in itertools.product(*(range(-1 if m == k else 0, shape[m]) for m in range(3))):
            n = list(c); n[k] += 1; n = tuple(n)
            fa, fb = footprint(c, k), footprint(n, k)
            if fa == fb or (fa is None and fb is None):
                continue
            # the solid side, the side the face looks at, and which parts are exposed
            if fb is None or (fa == "full" and fb == "ring"):
                solid, normal = c, np.eye(3)[k]
            else:
                solid, normal = n, -np.eye(3)[k]
            exposed = {fa, fb} - {None}
            plane = c[k] + 1
            if exposed == {"full", "ring"}:                 # the bottom of a passage: only the opening square
                polys = [inner]
            elif exposed == {"ring"}:                       # an opening onto air: four trapezoids
                polys = [(sq[m], sq[(m + 1) % 4], inner[(m + 1) % 4], inner[m]) for m in range(4)]
            elif k in split.get(solid, ()):                 # a split cube meeting air: trapezoids and the column
                polys = [(sq[m], sq[(m + 1) % 4], inner[(m + 1) % 4], inner[m]) for m in range(4)] + [inner]
            else:
                polys = [sq]
            base = list(solid); base[k] = 0
            for poly in polys:
                quads.append(([point(base, plane, u, v) for u, v in poly], normal))
    for c in map(tuple, np.argwhere(np.isin(grid, ["Tx", "Ty", "Tz"]))):   # the passage walls, facing the passage
        k = "xyz".index(grid[c][1])
        i, j = [m for m in range(3) if m != k]
        for axis, at, look in ((i, a, 1), (i, b, -1), (j, a, 1), (j, b, -1)):
            other = j if axis == i else i
            corners = []
            for kk, w in ((0, a), (1, a), (1, b), (0, b)):
                p = np.array(c, float); p[axis] += at; p[k] += kk; p[other] += w
                corners.append(p)
            quads.append((corners, look * np.eye(3)[axis]))
    return quads, conflicts


def write_cell_stl(grid: np.ndarray, path: Path, origin=(0, 0, 0)) -> list:
    """Write cell_faces() as an STL (each quad as two triangles, wound outward), shifted by `origin` (cell units).
    Returns the conflicts."""
    quads, conflicts = cell_faces(grid)
    tris = []
    for corners, normal in quads:
        p = [np.asarray(x, float) + origin for x in corners]
        if np.dot(np.cross(p[1] - p[0], p[2] - p[0]), normal) < 0:
            p = p[::-1]
        tris += [(normal, p[0], p[1], p[2]), (normal, p[0], p[2], p[3])]
    with open(path, "wb") as fh:
        fh.write(b"polycube cells".ljust(80, b" "))
        fh.write(struct.pack("<I", len(tris)))
        for n, *t in tris:
            fh.write(struct.pack("<3f", *n))
            for v in t:
                fh.write(struct.pack("<3f", *v))
            fh.write(b"\0\0")
    return conflicts


def hex_cells(grid: np.ndarray) -> tuple[np.ndarray, list, list]:
    """The polycube as hexahedra, the hand-over to hex meshing (VTK): a cube is one hexahedron, a through-hole
    cell four (corner to opening corner, around the passage), a cube in a run (thc_runs) five (the same four and the
    solid column).  Neighbouring cells share their points, so the mesh is conforming wherever the runs are.
    Returns (points, hexahedra as 8 point indices in VTK order, [(cell, kind)] per hexahedron)."""
    grid = np.asarray(grid, dtype=object)
    a, b = SUB // 4 / SUB, 1 - SUB // 4 / SUB
    split, _ = thc_runs(grid)
    sq = ((0, 0), (1, 0), (1, 1), (0, 1))
    inner = ((a, a), (b, a), (b, b), (a, b))
    index, points, hexes, kinds = {}, [], [], []

    def pid(p):
        key = tuple(np.round(p, 6))
        if key not in index:
            index[key] = len(points); points.append(key)
        return index[key]

    def add(c, k, quad, kind):                              # a prism over `quad` (in the plane normal to k)
        i, j = [m for m in range(3) if m != k]
        ends = []
        for kk in (0, 1):
            ring = []
            for u, v in quad:
                p = np.array(c, float); p[k] += kk; p[i] += u; p[j] += v
                ring.append(p)
            ends.append(ring)
        bottom, top = ends
        if np.dot(np.cross(bottom[1] - bottom[0], bottom[3] - bottom[0]), top[0] - bottom[0]) < 0:
            bottom, top = bottom[::-1], top[::-1]          # VTK: the first four seen from the last four run anticlockwise
        hexes.append([pid(p) for p in bottom + top]); kinds.append((list(c), kind))

    for c in map(tuple, np.argwhere(grid != ".")):
        t = grid[c]
        if t[0] == "T" or len(split.get(c, ())) == 1:
            k = "xyz".index(t[1]) if t[0] == "T" else next(iter(split[c]))
            for m in range(4):
                add(c, k, (sq[m], sq[(m + 1) % 4], inner[(m + 1) % 4], inner[m]), "thc" if t[0] == "T" else "run")
            if t == "#":
                add(c, k, inner, "run_column")
        else:                                               # a plain cube (a cube split along two axes stays whole)
            add(c, 2, sq, "cube")
    return np.asarray(points, float), hexes, kinds


KIND_CODE = {"cube": 0, "thc": 1, "run": 2, "run_column": 3}


def write_vtk(grid: np.ndarray, path: Path, origin=(0, 0, 0)) -> None:
    """hex_cells() as a legacy ASCII VTK unstructured grid (cell type 12), in cell units like the STL.  Cell data:
    kind (0 cube, 1 THC, 2 around a run's column, 3 a run's column) and the grid cell each hexahedron belongs to."""
    points, hexes, kinds = hex_cells(grid)
    points = points + np.asarray(origin, float)
    lines = ["# vtk DataFile Version 3.0", "polycube cells as hexahedra", "ASCII", "DATASET UNSTRUCTURED_GRID",
             f"POINTS {len(points)} double"]
    lines += [" ".join(f"{x:g}" for x in p) for p in points]
    lines.append(f"CELLS {len(hexes)} {9 * len(hexes)}")
    lines += ["8 " + " ".join(map(str, h)) for h in hexes]
    lines.append(f"CELL_TYPES {len(hexes)}")
    lines += ["12"] * len(hexes)
    lines += [f"CELL_DATA {len(hexes)}", "SCALARS kind int 1", "LOOKUP_TABLE default"]
    lines += [str(KIND_CODE[k]) for _, k in kinds]
    lines += ["FIELD cells 1", f"cell 3 {len(hexes)} int"]
    lines += [" ".join(map(str, c)) for c, _ in kinds]
    Path(path).write_text("\n".join(lines) + "\n")


def evaluate(text: str, obj: Path, out_dir: Path, name: str) -> dict:
    """Build into a caller-owned directory (STL and VTK) and return the report: cell census and topology."""
    grid = parse_layers(text)
    occ = occupancy(grid)
    if not occ.any():
        raise ValueError("grid has no solid cells")
    out_dir.mkdir(parents=True, exist_ok=True)
    stl_path = out_dir / f"{name}.stl"
    conflicts = write_cell_stl(grid, stl_path)
    write_vtk(grid, out_dir / f"{name}.vtk")

    # read the written STL back and voxelise it, so the topology is measured on the surface actually written
    pc_occ, lo, cells = voxelise_polycube(read_stl(stl_path))
    roundtrip = pc_occ.shape == occ.shape and bool(np.array_equal(pc_occ, occ))

    table = cell_table(pc_occ, cells)
    census: dict[str, int] = {}
    for r in table:
        key = r["type"] + (f" {r['axis']}" if "axis" in r else "")
        census[key] = census.get(key, 0) + 1

    report = {
        "case": name, "obj": str(obj), "stl": str(stl_path),
        "grid_xyz": list(grid.shape),
        "stl_readback_matches_layers": roundtrip,
        "polycube_cells_bbox": cells.tolist(), "polycube_origin": lo.tolist(),
        "polycube_cell_count": len(table), "cell_census": census,
        "polycube_topology": topology(pc_occ),
        # the comparison draws the source in its own axes: the grid is laid on the part's axes as they are
        "frame_identity": {"polycube_axis_from_obj": ["+x", "+y", "+z"]},
        "cells": table,
    }
    if conflicts:
        report["thc_run_conflicts"] = conflicts
    return report
