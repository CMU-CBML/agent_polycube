"""The measured facts of each piece of a partitioned part, matched up by the program so the model need not.

What is listed, and why:

  * only faces whose normal lies along an axis are listed: they give heights the grid has to keep.  A fillet,
    a chamfer or a rounded dimple has no such face and cannot appear here.  A listed face's own outline may
    still be round or slanted, so the table says where the heights are, not how many cells a region needs.
  * nothing is dropped for being small or shallow: every level of every direction is listed, with its area
    against the direction's main face and its depth against the piece's own thickness.  Those are facts about
    size, never permission to leave a feature out.
  * a hole's own channel is not an empty region, and a face lying around a hole's axis inside the hole
    (a hole widening part of the way along) belongs to that hole, not to the shape.

Per piece: its holes; the faces inside it and how far each sits from the main face of its direction; the
empty regions inside its span and where they lead; and the pieces it touches, with how far each reaches
next to that plane (where one piece stops short of its neighbour, the step between them shows there).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .partition import _clip2
from .primitives import adjacency, weld
from .topology import Material

AXES = "xyz"
FACINGS = ["+z", "-z", "+x", "-x", "+y", "-y"]
SMALL = 0.02              # an empty region below this share of its piece's span is not listed as a region


PLACES = 1                # decimals for the table; as_markdown sets it from the part's size


def fmt(v: float) -> str:
    """Coarse: about a thousandth of the part (one decimal for a part 10–100 long).  The measurement is finer
    than that, but a number printed to many decimals reads like a grid line to hit; the model has to place
    regions and their order, not reproduce the coordinate."""
    return f"{v:.{PLACES}f}"


def material_span(mat: Material, box, tight) -> list[tuple[float, float]]:
    """Where the piece's material reaches, from the voxel model, widened by half a pitch and kept inside the
    piece's box.  The voxel extent alone is up to half a pitch short, which drops a face lying exactly on it;
    taking the extent from the triangles instead would pull in a face lying exactly on the box's own plane,
    which belongs to the piece next door."""
    out = []
    for k in range(3):
        lo = mat.grids[k][tight[k][0]] - mat.pitch
        hi = mat.grids[k][tight[k][1]] + mat.pitch
        out.append((float(max(lo, box[k][0])), float(min(hi, box[k][1]))))
    return out


def _reaches_rim(flat: np.ndarray, c: np.ndarray, diameter: float) -> bool:
    """Does a hole of this diameter, centred at c, open on this patch?

    `flat` holds the patch's triangles projected onto the plane it lies in.  The hole opens here when the
    centre is not covered by the patch (a hole is a gap in the surface) and the surface comes within about
    a hole radius of it, i.e. the patch carries the rim.  Distance is to the triangles themselves, so the
    answer does not change when the same surface is tessellated more finely.
    """
    reach = 0.75 * diameter                                    # 1.5 x the radius: the rim plus some slack
    lo, hi = flat.reshape(-1, 2).min(0), flat.reshape(-1, 2).max(0)
    if np.any(c < lo - reach) or np.any(c > hi + reach):
        return False
    d = c - flat                                               # (T,3,2) corner -> centre
    e = np.roll(flat, -1, axis=1) - flat                       # (T,3,2) edges
    cross = e[..., 0] * d[..., 1] - e[..., 1] * d[..., 0]
    if np.any(np.all(cross >= -1e-12, axis=1) | np.all(cross <= 1e-12, axis=1)):
        return False                                           # covered by the surface: no hole here
    t = np.clip((d * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-18), 0.0, 1.0)
    return bool(np.linalg.norm(d - t[..., None] * e, axis=-1).min() < reach)


def _faces(V, F, box, holes, in_piece, margin) -> list[dict]:
    """Axis-aligned faces inside the piece, grouped by facing and level, clipped to the box."""
    tris = V[F]
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    groups: dict[tuple, float] = {}
    clouds: dict[tuple, list] = {}
    members: dict[tuple, list] = {}
    for i, (t, nrm) in enumerate(zip(tris, n)):
        a = int(np.argmax(np.abs(nrm)))
        if abs(abs(nrm[a]) - 1) > 1e-9:
            continue                                    # not axis-aligned: a fillet or a curved wall
        level = float(t[:, a].mean())
        if not box[a][0] - 1e-6 <= level <= box[a][1] + 1e-6:
            continue
        poly = list(t)
        for k in (q for q in range(3) if q != a):
            poly = _clip2(poly, k, box[k][0], True)
            if len(poly) >= 3:
                poly = _clip2(poly, k, box[k][1], False)
            if len(poly) < 3:
                break
        if len(poly) < 3:
            continue
        p = np.array(poly)
        area = 0.5 * float(np.linalg.norm(np.cross(p[1:-1] - p[0], p[2:] - p[0]).sum(0)))
        if area <= 1e-12:
            continue
        key = (("+" if nrm[a] > 0 else "-") + AXES[a], round(level, 3))
        groups[key] = groups.get(key, 0.0) + area
        clouds.setdefault(key, []).append(p.mean(0))
        fan = np.stack([np.stack([p[0], p[k], p[k + 1]]) for k in range(1, len(p) - 1)])
        members.setdefault(key, []).append((i, area, p.mean(0), fan))
    # a level of one direction can hold several separate patches (the two counterbores at a plate's ends sit
    # at the same level); they are split where the surface itself is split, by the triangles' shared edges,
    # so each patch is judged and placed on its own
    nb = adjacency(weld(V, F)[1])
    patches: list[dict] = []
    for key, items in members.items():
        index = {i: k for k, (i, _, _, _) in enumerate(items)}
        seen: set = set()
        for i, _, _, _ in items:
            if i in seen:
                continue
            comp, stack = [], [i]
            seen.add(i)
            while stack:
                t = stack.pop()
                comp.append(index[t])
                for u in nb[t]:
                    if u in index and u not in seen:
                        seen.add(u)
                        stack.append(u)
            area = sum(items[k][1] for k in comp)
            cloud = np.array([items[k][2] for k in comp])
            patches.append({"facing": key[0], "level": key[1], "area": area, "cloud": cloud,
                            "true": float(cloud[:, AXES.index(key[0][1])].mean()),
                            "tris": np.concatenate([items[k][3] for k in comp])})
    out = []
    for facing in FACINGS:
        a = AXES.index(facing[1])
        sign = 1 if facing[0] == "+" else -1
        # a face points away from its own material, so a face on the box's near plane has its material in the
        # piece next door: the cut lands on the neighbour's surface and that surface is its fact, not this
        # piece's.  Measured on the true level, because the grouping level is rounded and a cut is not.
        here = sorted([q for q in patches if q["facing"] == facing
                       and not (sign > 0 and q["true"] <= box[a][0] + 1e-6)
                       and not (sign < 0 and q["true"] >= box[a][1] - 1e-6)], key=lambda q: -q["area"])
        if not here:
            continue
        thickness = box[a][1] - box[a][0]
        main = here[0]
        others = [k for k in range(3) if k != a]
        for rank, q in enumerate(here):
            lv, cloud, flat = q["level"], q["cloud"], q["tris"][:, :, others]
            ends, around = [], []
            for h in holes:
                if h["id"] not in in_piece or h["axis"] != facing[1]:
                    continue
                lo_e, hi_e = h["extent_along_axis"]
                end = hi_e if sign > 0 else lo_e
                c = np.array([h["centre"][AXES[k]] for k in others])
                # a level can hold several patches; the hole opens on the one it actually passes through, so
                # the level alone is not enough.  Measured against the patch's own surface, not its triangles'
                # centroids: a coarsely tessellated face has centroids far from a rim it does touch.
                if facing in h.get("open_ends", []) and abs(end - lv) < 0.6 \
                        and _reaches_rim(flat, c, h["equivalent_diameter"]):
                    ends.append(h["id"])
                # the widening face lies wholly inside the hole's own circle: measured on the centroids, which
                # stay inside the surface, so a stray vertex of a rim triangle cannot push the patch out
                r = np.linalg.norm(cloud[:, others] - c, axis=1)
                if lo_e + margin < lv < hi_e - margin and r.max() < h["equivalent_diameter"]:
                    around.append(h["id"])
            item = {"facing": facing, "level": round(lv, 3), "area": round(q["area"], 1), "main": rank == 0,
                    "where": {AXES[k]: [round(float(q["tris"][:, :, k].min()), 2),
                                        round(float(q["tris"][:, :, k].max()), 2)] for k in others},
                    "area_share": round(q["area"] / main["area"], 3),
                    "at_piece_edge": bool(min(abs(q["true"] - box[a][0]), abs(q["true"] - box[a][1])) < 1e-6),
                    "holes_open": sorted(set(ends), key=lambda s: int(s[1:])), "around_hole": sorted(set(around))}
            if rank:
                off = (lv - main["level"]) * sign
                item["depth"] = round(abs(off), 3)
                item["further"] = "out" if off > 0 else "in"
                item["depth_over_piece_thickness"] = round(abs(off) / thickness, 3) if thickness else None
            out.append(item)
    return out


def _empty_regions(mat: Material, box, tight, tm, channels, occ_box) -> list[dict]:
    air = tm & ~mat.occ & ~channels
    lab, n = ndimage.label(air)
    regions = []
    for i in range(1, n + 1):
        r = lab == i
        if r.sum() < SMALL * tm.sum():
            continue
        ri = np.nonzero(r)
        rng = [(float(mat.grids[k][ri[k].min()] - mat.pitch / 2), float(mat.grids[k][ri[k].max()] + mat.pitch / 2))
               for k in range(3)]
        leads = []
        for k in range(3):
            for side, j in (("-", 0), ("+", 1)):
                at = ri[k].min() if j == 0 else ri[k].max()
                if at != tight[k][j]:
                    continue
                nxt = at + (-1 if j == 0 else 1)
                if nxt < 0 or nxt >= mat.occ.shape[k]:
                    leads.append(f"open to the outside toward {side}{AXES[k]}")
                    continue
                beyond_air = r.take(at, axis=k) & ~mat.occ.take(nxt, axis=k)
                if beyond_air.any():
                    leads.append(f"open toward {side}{AXES[k]}")
        spans = [AXES[k] for k in range(3) if ri[k].min() == tight[k][0] and ri[k].max() == tight[k][1]]
        regions.append({"ranges": {AXES[k]: [round(rng[k][0], 3), round(rng[k][1], 3)] for k in range(3)},
                        "share_of_span": round(float(r.sum() / tm.sum()), 3),
                        "spans_whole_piece_along": spans, "leads": leads})
    del occ_box
    return regions


def _hole_in_box(h, box) -> bool:
    """The hole's centre line lies in the box across its axis, and its run along the axis overlaps the box.  When no
    cut crosses a hole this is the same as asking for its centre in the box."""
    k = AXES.index(h["axis"]) if h.get("axis") in AXES else None
    for j in range(3):
        if j == k and h.get("extent_along_axis"):
            lo, hi = h["extent_along_axis"]
            if hi < box[j][0] or lo > box[j][1]:
                return False
        elif not box[j][0] <= h["centre"][AXES[j]] <= box[j][1]:
            return False
    return True


def facts_of_pieces(V, F, mat: Material, state: dict, holes: list) -> dict:
    """Every piece's measured facts, and the contacts between pieces."""
    pieces = state["pieces"]
    masks = {p["id"]: mat.region(p["box"]) for p in pieces}
    channels = np.zeros(mat.occ.shape, bool)
    for h in holes:                                     # a hole's own channel is not an empty region
        rng = {h["axis"]: h["extent_along_axis"], **h["footprint"]}
        sel = [(mat.grids[k] >= rng[AXES[k]][0] - mat.pitch) & (mat.grids[k] <= rng[AXES[k]][1] + mat.pitch)
               for k in range(3)]
        channels |= sel[0][:, None, None] & sel[1][None, :, None] & sel[2][None, None, :]
    channels &= ~mat.occ

    report = []
    for p in pieces:
        solid = masks[p["id"]]
        if not solid.any():
            continue
        idx = np.nonzero(solid)
        tight = [(int(idx[k].min()), int(idx[k].max())) for k in range(3)]
        tbox = material_span(mat, p["box"], tight)
        tm = np.zeros(mat.occ.shape, bool)
        tm[tight[0][0]:tight[0][1] + 1, tight[1][0]:tight[1][1] + 1, tight[2][0]:tight[2][1] + 1] = True
        in_piece = [h["id"] for h in holes if _hole_in_box(h, p["box"])]
        report.append({
            "id": p["id"],
            "material_span": {AXES[k]: [round(tbox[k][0], 3), round(tbox[k][1], 3)] for k in range(3)},
            "holes": [{"id": h["id"], "axis": h["axis"], "kind": h["kind"]} for h in holes if h["id"] in in_piece],
            "solid_share_of_span": round(float(solid.sum() / max(tm.sum(), 1)), 3),
            "empty_regions": _empty_regions(mat, p["box"], tight, tm, channels, solid),
            "faces": _faces(V, F, tbox, holes, in_piece, 3 * mat.pitch)})

    contacts = []
    ids = [p["id"] for p in pieces]
    box_of = {p["id"]: p["box"] for p in pieces}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            A, B = masks[a], masks[b]
            for k in range(3):
                s0, s1 = [slice(None)] * 3, [slice(None)] * 3
                s0[k], s1[k] = slice(None, -1), slice(1, None)
                touch = (A[tuple(s0)] & B[tuple(s1)]) | (B[tuple(s0)] & A[tuple(s1)])
                if not touch.any():
                    continue
                face = np.nonzero(touch)
                plane = float(mat.grids[k][face[k]].mean() + mat.pitch / 2)
                plane = min([v for q in (a, b) for v in box_of[q][k]], key=lambda v: abs(v - plane))
                j = int(np.argmin(np.abs(mat.grids[k] - plane)))
                reach = {}
                for q, Q in ((a, A), (b, B)):
                    layer = None
                    for jj in (j - 1, j, j + 1):
                        if 0 <= jj < mat.occ.shape[k] and Q.take(jj, axis=k).any():
                            layer = Q.take(jj, axis=k)
                            break
                    others = [x for x in range(3) if x != k]
                    ii = np.nonzero(layer)
                    reach[q] = {AXES[others[t]]: [round(float(mat.grids[others[t]][ii[t].min()] - mat.pitch / 2), 3),
                                                  round(float(mat.grids[others[t]][ii[t].max()] + mat.pitch / 2), 3)]
                                for t in range(2)}
                contacts.append({"pieces": [a, b], "plane": f"{AXES[k]}={fmt(plane)}",
                                 "area": float(touch.sum()) * mat.pitch ** 2, "reach_on_plane": reach})
    return {"pitch": round(mat.pitch, 5), "pieces": report, "contacts": contacts}


def as_markdown(data: dict) -> str:
    global PLACES
    from .holes_voxel import decimals
    spans = [e["material_span"][a] for e in data["pieces"] for a in AXES]
    PLACES = decimals(max(hi - lo for lo, hi in spans)) if spans else 1     # a part 0.15 long is not all 0.0
    lines = ["# Facts of each piece", "",
             "Measured by the program from the mesh, the pieces and the hole table, and already matched to the",
             "pieces.  Distances are in world units, rounded, and faces are compared only within one piece.",
             "Hole IDs and kinds are inherited detector candidates, not independently verified holes. "
             "Face/hole associations are geometric estimates; an unlisted association does not prove absence.",
             "",
             "This is what the program could measure, not a list to tick off.  Only surfaces that lie along an",
             "axis can be measured this way, so a rounded or slanted surface is absent from it while being",
             "present on the part, and a face listed here may still have a round or slanted outline.  Look at",
             "the pictures, take from the table what helps you place a region, and measure for yourself what",
             "neither settles.", ""]
    for e in data["pieces"]:
        lines.append(f"## {e['id']}")
        lines.append("- material spans: " + ", ".join(
            f"{a} {fmt(e['material_span'][a][0])}–{fmt(e['material_span'][a][1])}" for a in AXES))
        lines.append("- hole candidates: " + (", ".join(f"{h['id']} (inferred {h['kind']} along {h['axis']})" for h in e["holes"]) or "none detected"))
        lines.append(f"- solid: {round(100 * e['solid_share_of_span'])}% of that span")
        for r in e["empty_regions"]:
            rg = ", ".join(f"{a} {fmt(r['ranges'][a][0])}–{fmt(r['ranges'][a][1])}" for a in AXES)
            span = (f"; runs the whole length of the piece along {', '.join(r['spans_whole_piece_along'])}"
                    if r["spans_whole_piece_along"] else "")
            lines.append(f"- empty region ({round(100 * r['share_of_span'])}% of that span): {rg}{span}; "
                         f"{'; '.join(r['leads']) or 'closed all round'}")
        for f in e["faces"]:
            where = ", ".join(f"{a} {fmt(v[0])}–{fmt(v[1])}" for a, v in f["where"].items())
            s = f"- face toward {f['facing']} at {f['facing'][1]}={fmt(f['level'])} over {where}"
            if f["main"]:
                s += " (the main face of that direction)"
            else:
                s += (f", {fmt(f['depth'])} further {f['further']}"
                      f" (depth/thickness {f['depth_over_piece_thickness']}, area {round(100 * f['area_share'])}%"
                      f" of the main face)")
            if f["at_piece_edge"] and not f["main"]:
                s += "; lies on this piece's own edge, where the part carries on into the next piece"
            if f["holes_open"]:
                s += f"; candidate hole openings associated here: {', '.join(f['holes_open'])}"
            if f["around_hole"]:
                s += f"; associated with the interior/widening of hole candidates {', '.join(f['around_hole'])}"
            lines.append(s)
        lines.append("")
    lines.append("## Contacts")
    for c in data["contacts"]:
        r = c["reach_on_plane"]
        side = "; ".join(f"{q} reaches " + ", ".join(f"{ax} {fmt(v[0])}–{fmt(v[1])}" for ax, v in r[q].items())
                         for q in c["pieces"])
        lines.append(f"- {c['pieces'][0]} and {c['pieces'][1]} touch on the plane {c['plane']}, solid on both sides "
                     f"over area {c['area']:.3g}. Next to that plane, {side}")
    return "\n".join(lines) + "\n"
