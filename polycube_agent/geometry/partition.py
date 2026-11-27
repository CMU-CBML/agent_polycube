"""Partition a part into pieces by axis-aligned cuts: where to cut is the model's call, the rest is here.

A piece is a box in world coordinates; its material is the part's material inside the box.  A cut names a
piece, an axis and roughly where, and the program, in this order:

  refuses every cut while the voxel model's topology disagrees with the mesh (kind "topology_unreliable");
  keeps the plane where it was asked if the piece has no material next to it on either side, shown by
      sampling the solid just either side of the plane (a gap between lumps);
  otherwise snaps it to the nearest flat face of the part perpendicular to that axis inside the piece
      (within 3% of the part's size), measured on the faces' parts that lie inside the box ("no_face");
  refuses it if one side would hold no material ("empty_side");
  refuses it if it would cut through a hole ("hole"): the plane crosses air that has air on both sides of
      it at the same place and that some axis-aligned section shows ringed by material -- a hole or a blind
      hole running across the plane, or along it (the same notion of a hole the voxel detector uses, tested
      only where the plane is, with no hole found or named);
  refuses it if the two sides' tunnels do not add up to the piece's ("tunnel"): b1(A) + b1(B) != b1(P).
  Otherwise the piece is replaced by its two sides.

Every refusal carries its kind, so a caller can tell a hole it must keep apart from a request it can mend.
The voxel checks sample at the voxel model's pitch: a cut is judged by the voxel layers either side of the
plane, not by the continuous plane itself.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .render import font, panel
from .topology import Material, betti
from .voxel import parity_occupancy

AXES = "xyz"
PALETTE = [(70, 130, 220), (235, 120, 40), (90, 175, 95), (200, 70, 170), (220, 190, 40), (60, 190, 200),
           (150, 90, 210), (205, 80, 80), (120, 160, 60), (230, 150, 170), (100, 110, 190), (180, 140, 90)]
CAMERAS = [("camera on +z side", (0, 0, -1), (0, 1, 0)), ("camera on -z side", (0, 0, 1), (0, 1, 0)),
           ("camera on +y side (above)", (0, -1, 0), (0, 0, -1)), ("camera on -y side (below)", (0, 1, 0), (0, 0, 1)),
           ("oblique, camera at (+x,+y,+z)", (-1, -1, -1), (0, 1, 0)), ("oblique, camera at (-x,-y,-z)", (1, 1, 1), (0, 1, 0))]


def initial_state(V: np.ndarray) -> dict:
    lo, hi = V.min(0) - 1.0, V.max(0) + 1.0
    box = [[round(float(lo[k]), 4), round(float(hi[k]), 4)] for k in range(3)]
    return {"pieces": [{"id": "P1", "name": "whole part", "box": box}], "next": 2, "history": []}


def _tri_data(V, F):
    tris = V[F]
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return tris, n, area


def _clip2(poly: list, k: int, value: float, keep_above: bool) -> list:
    """The part of a convex polygon on one side of the plane coordinate k = value."""
    out, n = [], len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        da, db = (a[k] - value) * (1 if keep_above else -1), (b[k] - value) * (1 if keep_above else -1)
        if da >= 0:
            out.append(a)
        if (da >= 0) != (db >= 0) and da != db:
            out.append(a + (b - a) * (da / (da - db)))
    return out


def faces_in(V, F, box, axis: int) -> list[tuple[float, float]]:
    """Flat faces perpendicular to the axis inside the box: (coordinate, area of the part inside the box).
    Each triangle is clipped to the box first, so a face half inside counts for that half."""
    tris, n, _ = _tri_data(V, F)
    flat = np.abs(np.abs(n[:, axis]) - 1) < 1e-9
    others = [k for k in range(3) if k != axis]
    sums: dict[float, float] = {}
    for t in tris[flat]:
        c = float(t[:, axis].mean())
        if not box[axis][0] - 1e-6 <= c <= box[axis][1] + 1e-6:
            continue
        poly = list(t)
        for k in others:
            poly = _clip2(poly, k, box[k][0], True)
            if len(poly) >= 3:
                poly = _clip2(poly, k, box[k][1], False)
            if len(poly) < 3:
                break
        if len(poly) < 3:
            continue
        p = np.array(poly)
        area = 0.5 * float(np.linalg.norm(np.cross(p[1:-1] - p[0], p[2:] - p[0]).sum(0)))
        if area > 1e-12:
            key = round(c, 4)
            sums[key] = sums.get(key, 0.0) + area
    return sorted(sums.items())


def material_near_plane(V, F, box, axis: int, at: float, res: int = 320) -> bool:
    """Whether the piece has material just either side of the plane: the solid is sampled on two thin sheets
    a hair's breadth from the plane, inside the box.  Unlike counting triangles that cross the plane, this
    does not depend on where the tessellation happens to put its edges."""
    lo, hi = V.min(0), V.max(0)
    span = float((hi - lo).max())
    others = [k for k in range(3) if k != axis]
    rng = [(max(box[k][0], lo[k]), min(box[k][1], hi[k])) for k in range(3)]
    if any(rng[k][1] <= rng[k][0] for k in others):
        return False
    step = max(rng[others[0]][1] - rng[others[0]][0], rng[others[1]][1] - rng[others[1]][0]) / res
    coords = [None, None, None]
    for k, off in zip(others, (0.0137, 0.0071)):
        # samples at cell centres strictly inside the box, never on its edges: a box edge is often a face of
        # the part (a previous cut snapped there), and a sample on a face is neither inside nor outside
        width = rng[k][1] - rng[k][0]
        count = max(1, int(np.ceil(width / step)))
        coords[k] = rng[k][0] + (np.arange(count) + 0.5 + off * 0.1) * (width / count)
    tris = V[F]
    for side in (-1, 1):
        coords[axis] = np.array([at + side * 1e-4 * span])
        if parity_occupancy(tris, *coords).any():
            return True
    return False


def _enclosed_along(occ: np.ndarray, axis: int) -> np.ndarray:
    """Air that a section perpendicular to `axis` shows completely ringed by material (as in the voxel hole
    detector, holes_voxel.enclosed_air_along)."""
    four = ndimage.generate_binary_structure(2, 1)
    out = np.zeros(occ.shape, bool)
    for i in range(occ.shape[axis]):
        m = np.take(occ, i, axis=axis)
        air, _ = ndimage.label(~np.pad(m, 1), structure=four)
        sl = [slice(None)] * 3
        sl[axis] = i
        out[tuple(sl)] = (air[1:-1, 1:-1] != air[0, 0]) & ~m
    return out


def hole_air_through(mat: Material, box, axis: int, at: float) -> list[dict]:
    """Air the plane would cut through that belongs to a hole: air on both sides of the plane at the same place,
    ringed by material in the section across the plane (a hole crossing it), or in a section along it on
    both sides (a hole or blind hole the plane would split lengthwise).  Tested within the piece's box only,
    so air outside the box counts as open.  A face a hole merely opens onto, or a hole's wall, has material on
    one side of the plane, so is not this."""
    sel = [np.nonzero((mat.grids[k] >= box[k][0]) & (mat.grids[k] < box[k][1]))[0] for k in range(3)]
    if any(len(s) == 0 for s in sel):
        return []
    crop = mat.occ[np.ix_(*sel)]
    k = int(np.searchsorted(mat.grids[axis][sel[axis]], at))
    if k <= 0 or k >= crop.shape[axis]:
        return []
    below, above = np.take(crop, k - 1, axis=axis), np.take(crop, k, axis=axis)
    air_both = ~below & ~above
    if not air_both.any():
        return []
    E = [_enclosed_along(crop, b) for b in range(3)]
    across = np.take(E[axis], k - 1, axis=axis) & np.take(E[axis], k, axis=axis)
    along = np.zeros_like(across)
    for b in range(3):
        if b != axis:
            along |= np.take(E[b], k - 1, axis=axis) & np.take(E[b], k, axis=axis)
    hit = air_both & (across | along)
    lab, n = ndimage.label(hit, structure=ndimage.generate_binary_structure(2, 1))
    others = [q for q in range(3) if q != axis]
    out = []
    for i in range(1, n + 1):
        idx = np.nonzero(lab == i)
        g = [mat.grids[others[t]][sel[others[t]]] for t in range(2)]
        out.append({AXES[others[t]]: [round(float(g[t][idx[t].min()] - mat.pitch / 2), 3),
                                      round(float(g[t][idx[t].max()] + mat.pitch / 2), 3)] for t in range(2)})
    return out


def summary(mat: Material, state: dict) -> list[dict]:
    total = int(mat.occ.sum())
    rows = []
    for p in state["pieces"]:
        region = mat.region(p["box"])
        b0 = betti(region)[0] if region.any() else 0
        row = {"piece": p["id"], "name": p["name"], "share": round(float(region.sum()) / total, 3), "lumps": b0}
        if b0 > 1:
            row["note"] = f"{b0} separate lumps of material; a cut between them would separate them"
        rows.append(row)
    return rows


def cut(V, F, mat: Material, state: dict, piece_id: str, axis_name: str, asked: float) -> dict:
    """Try one cut.  Returns {"ok": True, "state": new_state, ...} or {"ok": False, "kind": ..., why}; the state
    passed in is never changed."""
    if not mat.reliable:
        return {"ok": False, "kind": "topology_unreliable",
                "refused": f"no cut can be checked: the voxel model's tunnels ({mat.checks[-1]['b1']}) do not match "
                           f"the mesh's genus ({mat.mesh_genus}) even at the finest grid tried, so whether a cut "
                           f"breaks a hole cannot be told", "checks": mat.checks}
    piece = next((p for p in state["pieces"] if p["id"] == piece_id), None)
    if piece is None or axis_name not in AXES:
        return {"ok": False, "kind": "bad_request",
                "error": f"name a piece ({', '.join(p['id'] for p in state['pieces'])}) and an axis x, y or z"}
    axis = AXES.index(axis_name)
    box = piece["box"]
    # 3% of the part's size, so the tolerance scales with the part whatever its units
    tol = 0.03 * float((V.max(0) - V.min(0)).max())
    inside = box[axis][0] < asked < box[axis][1]
    through_gap = inside and not material_near_plane(V, F, box, axis, asked)
    if through_gap:
        at = round(float(asked), 4)
    else:
        found = faces_in(V, F, box, axis)
        near = [(c, a) for c, a in found if abs(c - asked) <= tol and box[axis][0] < c < box[axis][1]]
        if not near:
            options = sorted(found, key=lambda ca: abs(ca[0] - asked))[:6]
            return {"ok": False, "kind": "no_face",
                    "error": f"no flat face perpendicular to {axis_name} inside {piece_id} within "
                             f"{tol:.3g} of {asked:g}; a cut goes where the part changes",
                    "faces_in_this_piece": [{"at": c, "area": round(a, 2)} for c, a in options]}
        at = min(near, key=lambda ca: abs(ca[0] - asked))[0]
    lower = [list(r) for r in box]; upper = [list(r) for r in box]
    lower[axis][1] = at; upper[axis][0] = at
    rA, rB, rP = mat.region(lower), mat.region(upper), mat.region(box)
    checked = {"plane": f"{axis_name}={at:g}", "pitch": round(mat.pitch, 5),
               "voxel_layers": "the voxel layers either side of the plane"}
    if not rA.any() or not rB.any():
        return {"ok": False, "kind": "empty_side", "refused": "one side of this cut holds no material", "snapped_to": at}
    holes = hole_air_through(mat, box, axis, at)
    if holes:
        where = "; ".join(", ".join(f"{a} {r[a][0]}–{r[a][1]}" for a in r) for r in holes)
        return {"ok": False, "kind": "hole", "refused": f"this cut would pass through a hole: the plane "
                f"{axis_name}={at:g} crosses air ringed by material at {where}", "snapped_to": at, "checked": checked}
    bP, bA, bB = betti(rP), betti(rA), betti(rB)
    if bA[1] + bB[1] != bP[1]:
        return {"ok": False, "kind": "tunnel", "refused": f"this cut would break a hole: {piece_id} has {bP[1]} "
                f"tunnel(s) through its material, and the two sides would have {bA[1]} and {bB[1]}",
                "snapped_to": at, "checked": checked}
    ids = (f"P{state['next']}", f"P{state['next'] + 1}")
    new = {"pieces": [p for p in state["pieces"] if p["id"] != piece_id] + [
        {"id": ids[0], "name": f"{piece['name']}, {axis_name} < {at:g}", "box": lower},
        {"id": ids[1], "name": f"{piece['name']}, {axis_name} > {at:g}", "box": upper}],
        "next": state["next"] + 2,
        "history": state["history"] + [{"cut": {"piece": piece_id, "axis": axis_name, "asked": asked, "at": at},
                                        "before": state["pieces"]}]}
    if through_gap:
        how = "through a gap: the piece has no material just either side of the plane"
    else:
        section = np.take(rP, int(np.searchsorted(mat.grids[axis], at)) - 1, axis=axis).sum() * mat.pitch ** 2
        face = dict(faces_in(V, F, box, axis)).get(at, 0.0)
        how = (f"asked {asked:g}, cut at the face at {at:g}; that face covers "
               f"{min(100, round(100 * face / max(section, 1e-9)))}% of the piece's cross-section there")
    return {"ok": True, "state": new, "cut": f"{piece_id} along {axis_name} at {at:g}", "snapped": how,
            "replaced_by": list(ids), "checked": checked}


def undo(state: dict) -> dict | None:
    if not state["history"]:
        return None
    last = state["history"][-1]
    return {"pieces": last["before"], "next": state["next"], "history": state["history"][:-1]}


def picture(V, F, state: dict) -> Image.Image:
    """Each piece in its own colour; every triangle first split exactly on every plane a piece is bounded by."""
    pieces = state["pieces"]
    bounds = {a: sorted({v for p in pieces for v in p["box"][a]}) for a in range(3)}
    polys = [list(V[f]) for f in F]
    for a in range(3):
        for value in bounds[a]:
            nxt = []
            for poly in polys:
                d = [pt[a] - value for pt in poly]
                if min(d) >= 0 or max(d) <= 0:
                    nxt.append(poly); continue
                keep, drop = [], []
                for i in range(len(poly)):
                    p0, p1, d0, d1 = poly[i], poly[(i + 1) % len(poly)], d[i], d[(i + 1) % len(poly)]
                    if d0 >= 0: keep.append(p0)
                    if d0 <= 0: drop.append(p0)
                    if (d0 > 0) != (d1 > 0) and d0 != d1:
                        x = p0 + (p1 - p0) * (d0 / (d0 - d1)); keep.append(x); drop.append(x)
                nxt += [q for q in (keep, drop) if len(q) >= 3]
            polys = nxt
    tris = np.array([[q[0], q[k], q[k + 1]] for q in polys for k in range(1, len(q) - 1)], dtype=float)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    keep = np.linalg.norm(nrm, axis=1) > 1e-12
    tris, nrm = tris[keep], nrm[keep]
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    mid = tris.mean(axis=1) - 1e-3 * nrm           # a face on a cut belongs to the material behind it
    owner = np.full(len(tris), -1)
    for k, p in enumerate(pieces):
        m = np.all([(mid[:, a] >= p["box"][a][0]) & (mid[:, a] <= p["box"][a][1]) for a in range(3)], axis=0)
        owner[(owner < 0) & m] = k
    colours = [PALETTE[k % len(PALETTE)] if k >= 0 else (176, 180, 186) for k in owner]
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    S, cols = 460, 3
    rows = -(-len(CAMERAS) // cols)
    sheet = Image.new("RGB", (cols * S, 50 + rows * S + 26 * len(pieces) + 20), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    d.text((10, 12), f"{len(pieces)} pieces, each in its own colour", fill=(0, 0, 0), font=font(22))
    for k, (title, fwd, up) in enumerate(CAMERAS):
        sheet.paste(panel(tris, colours, (lo + hi) / 2, float((hi - lo).max()), title, fwd, up, S),
                    ((k % cols) * S, 50 + (k // cols) * S))
    y = 50 + rows * S + 8
    for k, p in enumerate(pieces):
        d.rectangle([12, y + 3, 30, y + 19], fill=PALETTE[k % len(PALETTE)])
        d.text((40, y), f"{p['id']}   {p['name']}", fill=(20, 20, 20), font=font(17))
        y += 26
    return sheet
