"""The hole detector behind the hole table, in two steps (the paper's hole detection).

Candidates.  The part is voxelised with spacing h = D/400 (D its largest extent) and swept by sections
perpendicular to each axis.  In a section, air connected through shared pixel edges and completely enclosed by
material is the cross-section of a possible hole along that axis.  Enclosed regions in consecutive sections are
linked only one to one: a region continues into the next section when the two overlap and neither overlaps any
other region there.  Where regions merge or split (holes crossing or branching, a recess whose floor carries
smaller holes), the run ends and new runs start, so the pieces stay apart instead of being swallowed into one
blob.  A run must span at least two sections and at least 3 voxels along both in-plane axes; anything smaller is
the voxel staircase of a curved surface.  This works whatever lies in front of or behind the hole, which a
"column of air from end to end" test does not.

Confirmation (confirm).  Only candidates a straight line vouches for are listed.  In the candidate's narrowest
section (which must itself span 3 voxels each way), the point farthest from the region's boundary is taken and a
line along the axis is checked: empty throughout the candidate, and either empty to the outside on both sides
(through hole, H1) or empty to the outside on one side with material right past the candidate's other end (blind
hole, H2, with its floor).  Anything else (a piece of a bore cut by a crossing, a bent passage, a cavity reached
sideways) is left out of the table and only counted.  The equivalent diameter is that of the circle with the
narrowest section's area, 2 * sqrt(n_min * h^2 / pi).

Candidates on one line are listed each on their own with the others named: two holes in two walls can line up as
well as two pieces of one bore, and the program cannot tell which.  Nothing here decides how a hole should be
represented, and the count is never forced to agree with the genus.
"""

from __future__ import annotations

import colorsys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .render import font, panel
from .voxel import voxelise
from .hole_evidence import crossing_note, introduction, semantics

AXES = "xyz"
FACE = ndimage.generate_binary_structure(3, 1)
EDGE2D = ndimage.generate_binary_structure(2, 1)
VIEWS = [  # title, forward (camera looks along), up
    ("camera on -z side", (0, 0, 1), (0, 1, 0)),
    ("camera on +z side", (0, 0, -1), (0, 1, 0)),
    ("camera on -x side", (1, 0, 0), (0, 1, 0)),
    ("camera on +x side", (-1, 0, 0), (0, 1, 0)),
    ("camera on +y side (above)", (0, -1, 0), (0, 0, -1)),
    ("camera on -y side (below)", (0, 1, 0), (0, 0, 1)),
    ("ISO camera at (+x,+y,+z)", (-1, -1, -1), (0, 1, 0)),
    ("ISO camera at (-x,+y,-z)", (1, -1, 1), (0, 1, 0)),
]
BASE = (175, 180, 186)



def decimals(span: float) -> int:
    """Decimals that resolve about a thousandth of the part: one for a part 10–100 long, three for one 0.1–1
    long; a fixed one decimal prints every hole of a part 0.15 long as 0.0)."""
    return max(1, 2 - int(np.floor(np.log10(span)))) if span > 0 else 1


def _one(v, places=1):
    """Coarse numbers for the table the model reads.  The stored table keeps full precision; printing a centre
    to many decimals invites the model to treat it as a grid line to land on."""
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_one(x, places)}" for k, x in v.items()) + "}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_one(x, places) for x in v) + "]"
    return f"{float(v):.{places}f}" if isinstance(v, (int, float)) else str(v)

def palette(n: int) -> list[tuple[int, int, int]]:
    cols = []
    for k in range(n):
        h = (k * 0.618034) % 1.0                       # golden-ratio hue spacing
        r, g, b = colorsys.hsv_to_rgb(h, 0.85, 0.95)
        cols.append((int(r * 255), int(g * 255), int(b * 255)))
    return cols


def enclosed_air_along(occ: np.ndarray, axis: int) -> np.ndarray:
    """Air that a section perpendicular to `axis` shows completely ringed by material."""
    air = ~occ
    enclosed = np.zeros_like(air)
    for index in range(occ.shape[axis]):
        section = np.take(air, index, axis=axis)
        if not section.any():
            continue
        padded = np.pad(section, 1, constant_values=True)
        labels, _ = ndimage.label(padded, structure=EDGE2D)
        inner = labels[1:-1, 1:-1]
        mask = (inner != labels[0, 0]) & section
        slicer: list = [slice(None)] * 3
        slicer[axis] = index
        enclosed[tuple(slicer)] = mask
    return enclosed


def runs_along(occ: np.ndarray, axis: int) -> list[np.ndarray]:
    """Holes along `axis` as runs of enclosed section regions, each region joined to the next only where the two
    meet each other alone.  Each run is returned as the voxel indices (3 arrays) it covers."""
    air = ~occ
    n = occ.shape[axis]
    regions = []                                      # per section: (labels, count)
    for index in range(n):
        section = np.take(air, index, axis=axis)
        padded = np.pad(section, 1, constant_values=True)
        labels, _ = ndimage.label(padded, structure=EDGE2D)
        inner = labels[1:-1, 1:-1]
        regions.append(ndimage.label((inner != labels[0, 0]) & section, structure=EDGE2D))
    up = [dict() for _ in range(n)]                   # (section, region) -> regions it meets in the next section
    down = [dict() for _ in range(n)]
    for index in range(n - 1):
        (a, na), (b, nb) = regions[index], regions[index + 1]
        if not (na and nb):
            continue
        both = (a > 0) & (b > 0)
        for p, q in set(zip(a[both].tolist(), b[both].tolist())):
            up[index].setdefault(p, set()).add(q)
            down[index + 1].setdefault(q, set()).add(p)

    def alone(index, r):                              # the region below meets only this one, and it only that one
        below = down[index].get(r, set())
        return len(below) == 1 and len(up[index - 1][next(iter(below))]) == 1

    runs = []
    other = [k for k in range(3) if k != axis]
    for index in range(n):
        labels, count = regions[index]
        for r in range(1, count + 1):
            if index and alone(index, r):
                continue                              # the middle of a run: reached from where it starts
            members, i, cur = [(index, r)], index, r
            while i + 1 < n and len(up[i].get(cur, ())) == 1:
                nxt = next(iter(up[i][cur]))
                if not alone(i + 1, nxt):
                    break
                i, cur = i + 1, nxt
                members.append((i, cur))
            if len(members) < 2:
                continue                              # one section only: a staircase artefact of a rounded edge
            parts = [[], [], []]
            for i, r_ in members:
                uv = np.nonzero(regions[i][0] == r_)
                parts[axis].append(np.full(len(uv[0]), i))
                parts[other[0]].append(uv[0]); parts[other[1]].append(uv[1])
            voxels = tuple(np.concatenate(p) for p in parts)
            if min(np.ptp(voxels[k]) for k in other) < 2:
                continue                              # under 3 voxels across (the part is 400): a voxel staircase along a curved shoulder, not a hole
            runs.append(voxels)
    return runs


def describe(axis: int, index, grids, pitch: float) -> dict:
    """A candidate hole segment: where it runs along its axis and across it.  Its mean diameter only orders the
    candidates; the listed diameter is the narrowest section's (confirm)."""
    i0, i1 = int(index[axis].min()), int(index[axis].max())
    volume = len(index[0]) * pitch ** 3
    length = (i1 - i0 + 1) * pitch
    other = [k for k in range(3) if k != axis]
    return {
        "axis": AXES[axis],
        "centre": {AXES[k]: round(float(grids[k][index[k]].mean()), 3) for k in range(3)},
        "extent_along_axis": [round(float(grids[axis][i0] - pitch / 2), 3),
                              round(float(grids[axis][i1] + pitch / 2), 3)],
        "footprint": {AXES[k]: [round(float(grids[k][index[k]].min() - pitch / 2), 3),
                                round(float(grids[k][index[k]].max() + pitch / 2), 3)]
                      for k in other},
        "equivalent_diameter": round(float(2 * np.sqrt((volume / length) / np.pi)), 3),
        "_index": index, "_axis": axis,
    }


def find_holes(tris: np.ndarray, pitch: float):
    occ, grids, lo, hi = voxelise(tris, pitch)
    flat = lambda index: np.ravel_multi_index(index, occ.shape)

    unique, seen = [], set()
    for axis in range(3):
        for index in runs_along(occ, axis):
            key = flat(index)
            key.sort()
            if key.tobytes() in seen:                # the same physical hole enclosed in two axes' sections
                continue
            seen.add(key.tobytes())
            unique.append((axis, index, key))

    holes = [describe(axis, index, grids, pitch) | {"_flat": key} for axis, index, key in unique]
    holes.sort(key=lambda h: (h["_axis"], -h["equivalent_diameter"],
                              *[h["centre"][AXES[k]] for k in range(3)]))
    return holes, grids, lo, hi, pitch, occ


def confirm(holes, occ, grids, pitch):
    """The candidates the program can vouch for: the table gives only what is certainly right and leaves out what
    the detector may have wrong.  A straight line along a candidate's axis through the middle of
    its narrowest section either runs clear from outside the part to outside (through), or comes in clear from
    outside and stops at material right where the candidate ends (blind, with that floor).  Anything else - a
    piece of a hole cut by a crossing, a bent passage, a cavity reached sideways - is left out.  Candidates on one
    such line are listed each on their own, with the others on that line named: two holes in two walls can line
    up as well as two pieces of one bore, and the program cannot tell which.  The diameter is the narrowest
    section's."""
    n = occ.shape
    found = []
    for h in holes:
        k, index = h["_axis"], h["_index"]
        o = [m for m in range(3) if m != k]
        slices, counts = np.unique(index[k], return_counts=True)
        narrow = slices[np.argmin(counts)]
        at = index[k] == narrow
        u, v = index[o[0]][at], index[o[1]][at]
        if min(np.ptp(u), np.ptp(v)) < 2:
            continue                                    # its narrowest section is under 3 voxels across: a speck
        mask = np.zeros((np.ptp(u) + 3, np.ptp(v) + 3), bool)
        mask[u - u.min() + 1, v - v.min() + 1] = True
        du, dv = np.unravel_index(np.argmax(ndimage.distance_transform_edt(mask)), mask.shape)
        line = [None] * 3
        line[o[0]], line[o[1]], line[k] = u.min() + du - 1, v.min() + dv - 1, slice(None)
        col = occ[tuple(line)]
        lo_i, hi_i = int(index[k].min()), int(index[k].max())
        if col[lo_i:hi_i + 1].any():
            continue
        if not col.any():
            kind, ends, floor = "through", [f"-{AXES[k]}", f"+{AXES[k]}"], None
        elif not col[:lo_i].any() and hi_i + 1 < n[k] and col[hi_i + 1]:
            kind, ends, floor = "blind", [f"-{AXES[k]}"], float(grids[k][hi_i] + pitch / 2)
        elif not col[hi_i + 1:].any() and lo_i > 0 and col[lo_i - 1]:
            kind, ends, floor = "blind", [f"+{AXES[k]}"], float(grids[k][lo_i] - pitch / 2)
        else:
            continue
        found.append({"h": h, "k": k, "o": o, "uv": (line[o[0]], line[o[1]]), "kind": kind, "ends": ends,
                      "floor": floor, "area": int(at.sum()), "region": (u, v), "narrow": int(narrow)})

    def on_line(h, k, o, uv):                           # the candidate covers that line somewhere along it
        index = h["_index"]
        return h["_axis"] == k and bool(((index[o[0]] == uv[0]) & (index[o[1]] == uv[1])).any())

    confirmed_ids = {id(f["h"]) for f in found}
    out = []
    for f in found:
        h, k, o = f["h"], f["k"], f["o"]
        index = h["_index"]
        u, v = f["region"]
        extent = list(h["extent_along_axis"])
        if f["kind"] == "blind":                       # its mouth: the unconfirmed pieces on its line, open side
            for q in holes:
                if id(q) in confirmed_ids or not on_line(q, k, o, f["uv"]):
                    continue
                if f["ends"][0][0] == "-" and q["extent_along_axis"][1] <= extent[0] + pitch:
                    extent[0] = min(extent[0], q["extent_along_axis"][0])
                if f["ends"][0][0] == "+" and q["extent_along_axis"][0] >= extent[1] - pitch:
                    extent[1] = max(extent[1], q["extent_along_axis"][1])
        rec = {"axis": AXES[k], "kind": f["kind"], "open_ends": f["ends"],
               "centre": {AXES[m]: round(float(grids[m][index[m]].mean() if m == k else
                                              grids[m][(u if m == o[0] else v)].mean()), 3) for m in range(3)},
               "extent_along_axis": extent, "footprint": h["footprint"],
               "equivalent_diameter": round(float(2 * np.sqrt(f["area"] * pitch ** 2 / np.pi)), 3),
               "floor_at": None if f["floor"] is None else round(f["floor"], 3),
               "length": round(extent[1] - extent[0], 3), "_index": index, "_flat": h["_flat"], "_axis": k, "_f": f}
        out.append(rec)
    out.sort(key=lambda r: (r["_axis"], -r["equivalent_diameter"], *[r["centre"][AXES[m]] for m in range(3)]))
    for i, r in enumerate(out, 1):
        r["id"] = f"H{i}"
    for r in out:   # two separate holes in two walls can line up, so lining up is stated, never merged
        f = r.pop("_f")
        r["same_line_as"] = [q["id"] for q in out if q is not r and on_line(q, f["k"], f["o"], f["uv"])]
    crossings = []
    for i, a in enumerate(out):
        for b in out[i + 1:]:
            shared = np.intersect1d(a["_flat"], b["_flat"], assume_unique=True)
            if len(shared):
                index = np.unravel_index(shared, n)
                crossings.append({"holes": [a["id"], b["id"]], "axes": [a["axis"], b["axis"]],
                                  "shared_volume": round(float(len(shared) * pitch ** 3), 6),
                                  "centre": {AXES[m]: round(float(grids[m][index[m]].mean()), 3) for m in range(3)}})
    return out, crossings


def wall_triangles(tris: np.ndarray, holes, grids, pitch: float) -> np.ndarray:
    """Index of the hole whose wall each triangle bounds, or -1."""
    owner = np.full(len(tris), -1)
    centre = tris.mean(axis=1)
    index = [np.clip(np.round((centre[:, k] - grids[k][0]) / pitch).astype(int), 0, len(grids[k]) - 1)
             for k in range(3)]
    shape = tuple(len(g) for g in grids)
    for order, hole in enumerate(holes):
        mask = np.zeros(shape, bool)
        mask[hole["_index"]] = True
        grown = ndimage.binary_dilation(mask, structure=FACE, iterations=1)
        hit = grown[index[0], index[1], index[2]] & (owner < 0)
        owner[hit] = order
    return owner


def report(name: str, tris: np.ndarray, facts: dict, pitch: float, size: int = 700):
    """What the program can vouch for about a part's holes: (table as JSON, table as markdown, picture).
    Only confirmed holes (confirm) are listed; the candidates are counted, not listed."""
    candidates, grids, lo, hi, pitch, occ = find_holes(tris, pitch)
    holes, crossings = confirm(candidates, occ, grids, pitch)
    cols = palette(len(holes))
    owner = wall_triangles(tris, holes, grids, pitch)
    colours = [cols[k] if k >= 0 else BASE for k in owner]

    through = sum(h["kind"] == "through" for h in holes)
    centre, span = (lo + hi) / 2, float((hi - lo).max())
    s, head = size, 70
    sheet = Image.new("RGB", (4 * s, head + 2 * s), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    d.text((10, 8), f"{name}   confirmed holes: {len(holes)} (through: {through})   mesh genus: {facts['genus']}",
           fill=(0, 0, 0), font=font(22))
    d.text((10, 40), "walls of each listed hole are painted in its colour; mouths seen along their axis are ringed "
                     "and labelled H<n> (see the hole table); unlisted openings stay grey", fill=(60, 60, 60),
           font=font(16))
    for k, (title, fwd, up) in enumerate(VIEWS):
        img = panel(tris, colours, centre, span, title, fwd, up, s)
        pd = ImageDraw.Draw(img)
        f = np.asarray(fwd, float) / np.linalg.norm(fwd)
        u = np.asarray(up, float)
        u -= f * (u @ f)
        u /= np.linalg.norm(u)
        r = np.cross(f, u)
        scale = s * 0.70 / span
        for order, hole in enumerate(holes):
            if abs(f[hole["_axis"]]) < 0.99:            # label a hole only along its own axis
                continue
            p = np.array([hole["centre"][AXES[q]] for q in range(3)]) - centre
            x, y = s / 2 + (p @ r) * scale, s * 0.56 - (p @ u) * scale
            rad = max(4.0, hole["equivalent_diameter"] / 2 * scale + 3)
            pd.ellipse([x - rad, y - rad, x + rad, y + rad], outline=cols[order], width=3)
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                pd.text((x + rad + 2 + dx, y - 8 + dy), hole["id"], fill=(0, 0, 0), font=font(15))
            pd.text((x + rad + 2, y - 8), hole["id"], fill=cols[order], font=font(15))
        sheet.paste(img, ((k % 4) * s, head + (k // 4) * s))

    public = [{k: v for k, v in h.items() if not k.startswith("_")} | {"colour_rgb": list(cols[i])}
              for i, h in enumerate(holes)]
    method = "voxel enclosed-section tracking, each hole confirmed by a straight line along its axis"
    table = {"obj": name, "pitch": pitch, "mesh_genus": facts["genus"],
             "interpretation": semantics(method),
             "candidates_found": len(candidates), "holes_found": len(holes), "through_holes": through,
             "crossings": crossings, "bbox_min": facts["bbox_min"], "bbox_max": facts["bbox_max"], "holes": public}

    places = decimals(span)
    lines = introduction(name, public, facts["genus"], method, len(candidates)) + [
             f"Bounding box min {_one(facts['bbox_min'], places)}, max {_one(facts['bbox_max'], places)}.", "",
             "| id | axis | kind (confirmed) | open on | centre | extent along axis | narrowest diameter | "
             "blind floor at | on the same straight line as | colour (RGB) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for h in public:
        floor = "" if h["floor_at"] is None else f"{h['axis']} = {_one(h['floor_at'], places)}"
        lines.append(f"| {h['id']} | {h['axis']} | {h['kind']} | {', '.join(h['open_ends'])} | "
                     f"{_one(h['centre'], places)} | {_one(h['extent_along_axis'], places)} | "
                     f"{_one(h['equivalent_diameter'], places)} | {floor} | {', '.join(h['same_line_as'])} | "
                     f"{h['colour_rgb']} |")
    lines += ["", "## Where listed holes meet", "", crossing_note(bool(crossings))]
    if crossings:
        lines += ["", "| holes | axes | centre |", "|---|---|---|"]
        lines += [f"| {' x '.join(c['holes'])} | {', '.join(c['axes'])} | {_one(c['centre'], places)} |"
                  for c in crossings]
    return table, "\n".join(lines) + "\n", sheet
