"""Side-by-side pictures of the source and a polycube candidate, from the same cameras."""
import numpy as np
from PIL import Image, ImageDraw

from .render import font, panel
from .lattice import SUB, read_obj, read_stl

COLOURS = {"cube": (190, 194, 202), "through_hole": (86, 150, 230), "other": (220, 70, 70),
           "source": (170, 178, 160)}
CUT = (226, 196, 140)                     # where the zoom box cuts through material
VIEWS = [("ISO (+x,+y,+z) camera", (-1, -1, -1), (0, 1, 0)),
         ("ISO (-x,-y,-z) camera", (1, 1, 1), (0, 1, 0)),
         ("camera on +z", (0, 0, -1), (0, 1, 0)),
         ("camera on -z", (0, 0, 1), (0, 1, 0)),
         ("camera on +x", (-1, 0, 0), (0, 1, 0)),
         ("camera on +y (above)", (0, -1, 0), (0, 0, -1))]

# every axis side plus both ISOs: a shape whose limbs hide each other needs the view from below (two legs merged
# left to right show only there) and from -x
ALL_AXES = [VIEWS[0], VIEWS[1], VIEWS[2], VIEWS[3], VIEWS[4], ("camera on -x", (1, 0, 0), (0, 1, 0)),
            VIEWS[5], ("camera on -y (below)", (0, 1, 0), (0, 0, 1))]


def thc_lines(rep):
    """The four hexahedra of each through-hole cell, as the line segments that part them on its two opening
    faces: from each corner of the face to the matching corner of the square opening, with the face's outward
    normal.  In the polycube's STL coordinates (cell units, offset by the report's origin).  Drawing only: the
    geometry is unchanged."""
    lo_p = np.asarray(rep["polycube_origin"], float)
    a, b = SUB // 4 / SUB, 1 - SUB // 4 / SUB                   # the opening, as in lattice.cell_block
    out = []
    for c in rep["cells"]:
        if c["type"] != "through_hole":
            continue
        k = "xyz".index(c["axis"])
        i, j = [m for m in range(3) if m != k]
        for side in (0.0, 1.0):
            normal = np.zeros(3)
            normal[k] = 1.0 if side else -1.0
            for ci, cj, oi, oj in ((0, 0, a, a), (1, 0, b, a), (1, 1, b, b), (0, 1, a, b)):
                p, q = np.zeros(3), np.zeros(3)
                p[k] = q[k] = side
                p[i], p[j], q[i], q[j] = ci, cj, oi, oj
                base = lo_p + np.asarray(c["cell"], float)
                out.append((base + p, base + q, normal))
    return np.asarray(out, float).reshape(-1, 3, 3)


def clip_to_box(tris, colours, lo, hi):
    """The triangles cut to an axis-aligned box (each clipped against the six faces, the rest fanned back into
    triangles), so a big CAD facet crossing the box shows only the part inside it."""
    out, cols = [], []
    t_lo, t_hi = tris.min(axis=1), tris.max(axis=1)
    near = np.nonzero(np.all((t_hi >= lo) & (t_lo <= hi), axis=1))[0]
    inside = np.all((t_lo >= lo) & (t_hi <= hi), axis=1)
    for i in near:
        if inside[i]:
            out.append(tris[i]); cols.append(colours[i]); continue
        poly = list(tris[i])
        for k in range(3):
            for bound, keep in ((lo[k], lambda v, b: v >= b), (hi[k], lambda v, b: v <= b)):
                nxt = []
                for m in range(len(poly)):
                    p, q = poly[m], poly[(m + 1) % len(poly)]
                    pin, qin = keep(p[k], bound), keep(q[k], bound)
                    if pin:
                        nxt.append(p)
                    if pin != qin:
                        nxt.append(p + (q - p) * ((bound - p[k]) / (q[k] - p[k])))
                poly = nxt
                if len(poly) < 3:
                    break
            if len(poly) < 3:
                break
        for m in range(1, len(poly) - 1):
            out.append(np.array([poly[0], poly[m], poly[m + 1]])); cols.append(colours[i])
    return (np.asarray(out, float).reshape(-1, 3, 3), cols)


def box_caps(tris, lo, hi, whole_lo, whole_hi, res=160):
    """Flat caps where a box cuts through the solid, as rectangles of sampled material on each box face that lies
    inside the object (a face on the object's own boundary cuts nothing).  Without them a cut-open solid shows its
    inside and reads as hollow."""
    from .voxel import parity_occupancy
    out = []
    step = float((hi - lo).max()) / res
    for k in range(3):
        i, j = [m for m in range(3) if m != k]
        a = lo[i] + (np.arange(int(np.ceil((hi[i] - lo[i]) / step))) + 0.5137) * step
        b = lo[j] + (np.arange(int(np.ceil((hi[j] - lo[j]) / step))) + 0.5071) * step
        a, b = a[a < hi[i]], b[b < hi[j]]
        for at, inward, edge in ((lo[k], 1, whole_lo[k]), (hi[k], -1, whole_hi[k])):
            if abs(at - edge) <= 1e-6 * float((whole_hi - whole_lo).max()):
                continue
            occ = None
            for side in (inward, -inward):                  # material on both sides: a cut, not the solid's own face
                axes = [None] * 3
                axes[k], axes[i], axes[j] = np.array([at + side * 1e-3 * step]), a, b
                here = np.squeeze(parity_occupancy(tris, *axes), axis=k)
                occ = here if occ is None else occ & here
            if i > j:
                occ = occ.T
            for u in range(occ.shape[0]):                    # runs along the second axis, one rectangle each
                row, v = occ[u], 0
                while v < len(row):
                    if not row[v]:
                        v += 1; continue
                    w = v
                    while w < len(row) and row[w]:
                        w += 1
                    corners = []
                    for cu, cv in ((a[u] - step / 2, b[v] - step / 2), (a[u] + step / 2, b[v] - step / 2),
                                   (a[u] + step / 2, b[w - 1] + step / 2), (a[u] - step / 2, b[w - 1] + step / 2)):
                        q = np.zeros(3); q[k], q[i], q[j] = at, np.clip(cu, lo[i], hi[i]), np.clip(cv, lo[j], hi[j])
                        corners.append(q)
                    out += [np.array([corners[0], corners[1], corners[2]]), np.array([corners[0], corners[2], corners[3]])]
                    v = w
    return np.asarray(out, float).reshape(-1, 3, 3)


def comparison(obj, stl, rep, size=340, frame_key="frame_identity", views=None, region=None, title=None,
               polycube_lines=None):
    """Two groups of three views, source above candidate in each group.

    Camera directions correspond, but each object is centred and uniformly fitted independently.
    No axis-wise scaling: the source's appearance must not depend on the proposed grid dimensions.
    With `region`, [[lo, hi]] * 3 as fractions of each object's bounding box (the zoom tool), both are
    framed on that box and cut open at it: only triangles whose centre lies in the box are drawn.
    """
    mapping = rep[frame_key]["polycube_axis_from_obj"]
    src = read_obj(obj)
    moved = np.stack([(1 if m[0] == "+" else -1) * src[..., "xyz".index(m[1])]
                      for m in mapping], axis=-1)
    pc = read_stl(stl)
    lo_p = np.asarray(rep["polycube_origin"], float)
    kind = {tuple(c["cell"]): c["type"] for c in rep["cells"]}
    normal = np.cross(pc[:, 1] - pc[:, 0], pc[:, 2] - pc[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    cell_ids = np.floor(pc.mean(axis=1) - normal * 0.01 - lo_p).astype(int)
    pc_cols = [COLOURS.get(kind.get(tuple(c), "other"), COLOURS["other"]) for c in cell_ids]
    src_cols = [COLOURS["source"]] * len(moved)


    views = VIEWS if views is None else views
    head, footer, cols = 88, 26, (len(views) + 1) // 2
    sheet = Image.new("RGB", (cols * size, head + 4 * size + footer), "white")
    d = ImageDraw.Draw(sheet)
    d.text((8, 6), title or f"{rep['case']}   source axes in polycube frame: {mapping}", fill="black", font=font(16))
    d.text((8, 28), f"cells {rep['polycube_cell_count']} in {rep['grid_xyz']}", fill="black", font=font(14))
    t = rep["polycube_topology"]
    d.text((8, 46), f"genus {t['genus']}   components {t['components']}   cavities {t['cavities']}   "
           f"pinch edges {t['pinch_edges']}", fill="black", font=font(14))
    d.text((8, 66), "Each object uniformly fitted; original proportions preserved. No axis-wise stretching.",
           fill=(60, 60, 60), font=font(14))
    for row, (label, tris, colours, lines) in enumerate([
            ("SOURCE", moved, src_cols, None),
            ("POLYCUBE", pc, pc_cols, thc_lines(rep) if polycube_lines is None else polycube_lines)]):
        lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
        if region is not None:
            f = np.asarray(region, float)
            lo, hi = lo + f[:, 0] * (hi - lo), lo + f[:, 1] * (hi - lo)
            pad = 1e-6 * float((hi - lo).max())
            whole_lo, whole_hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
            caps = box_caps(tris, lo, hi, whole_lo, whole_hi)
            tris, colours = clip_to_box(tris, colours, lo, hi)
            tris, colours = np.concatenate([tris, caps]), list(colours) + [CUT] * len(caps)
            if lines is not None and len(lines):
                mid = (lines[:, 0] + lines[:, 1]) / 2
                lines = lines[np.all((mid >= lo - pad) & (mid <= hi + pad), axis=1)]
        for k, (view, forward, up) in enumerate(views):
            tile = panel(tris, colours, (lo + hi) / 2, max(float((hi - lo).max()), 1e-12),
                         label + " " + view, forward, up, size, depth_test=True, lines=lines)
            sheet.paste(tile, ((k % cols) * size, head + (2 * (k // cols) + row) * size))
    for k, name in enumerate(("cube", "through_hole", "other")):
        x, y = 8 + k * 150, head + 4 * size + 6
        d.rectangle([x, y, x + 12, y + 12], fill=COLOURS[name])
        d.text((x + 18, y), name, fill="black", font=font(13))
    return sheet
