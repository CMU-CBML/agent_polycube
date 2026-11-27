"""Answer one question about one region: does the material's height change inside it?

This is a measuring instrument, not a detector.  It never scans the whole part
looking for steps and never says what a region "is"; it reports, for the range
the caller asks about, the distinct heights the surface sits at along one axis.

It answers from the original triangles when it can.  A step between two flat
faces is exact there: two patches with the same axis-aligned normal at different
offsets, and the drop between them is a real number, not a multiple of a sample
spacing.  A fillet or a curved wall is excluded for a reason that is geometric
rather than a size threshold: its normal is not along the axis, so it is not one
of those patches.  The share of the asked range that is axis-aligned is reported,
so a caller can see how much of the answer the exact method covered.

Where the surface carries no axis-aligned patch at all — a curved or organic
shape — there is nothing to measure that way, and the tool falls back to voxel
columns and says so.  A low share on its own is not a reason to fall back: a
region full of holes is mostly cylindrical wall, which says nothing about height
along the axis.  The voxel answer is a sampled approximation: interval ends there are
multiples of the sample spacing, and a rounded corner can appear as several
near-identical intervals.  Both answers are given when both apply, each with the
area it covers, and neither is presented as the right one.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import ndimage

from .voxel import voxelise

AXES = "xyz"
FLAT = 1e-9              # a normal this close to an axis is that axis: mesh exactness, not a feature size


def asked_ranges(asked: dict, lo, hi) -> dict:
    out = {}
    for k in range(3):
        rng = asked.get(AXES[k])
        out[AXES[k]] = [round(float(rng[0]), 4), round(float(rng[1]), 4)] if rng else \
                       [round(float(lo[k]), 4), round(float(hi[k]), 4)]
    return out


def surface_answer(tris: np.ndarray, axis: int, ranges: dict):
    """Distinct plane positions of axis-aligned faces inside the asked range."""
    centre = tris.mean(axis=1)
    inside = np.ones(len(tris), bool)
    for k in range(3):
        a, b = ranges[AXES[k]]
        inside &= (centre[:, k] >= a) & (centre[:, k] <= b)
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = np.linalg.norm(normal, axis=1) / 2
    normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)

    faces = {}
    aligned_area = 0.0
    for sign in (1, -1):
        sel = inside & (np.abs(normal[:, axis] - sign) < FLAT)
        if not sel.any():
            continue
        planes: dict[float, float] = defaultdict(float)
        extent: dict[float, list] = {}
        for t, a in zip(tris[sel], area[sel]):
            offset = round(float(t[:, axis].mean()), 4)
            planes[offset] += float(a)
            other = [k for k in range(3) if k != axis]
            box = extent.setdefault(offset, [[np.inf, -np.inf], [np.inf, -np.inf]])
            for i, k in enumerate(other):
                box[i][0] = min(box[i][0], float(t[:, k].min()))
                box[i][1] = max(box[i][1], float(t[:, k].max()))
        aligned_area += sum(planes.values())
        other = [k for k in range(3) if k != axis]
        faces[f"{'+' if sign > 0 else '-'}{AXES[axis]}"] = [
            {"at": offset, "area": round(a, 3),
             "footprint": {AXES[other[0]]: [round(extent[offset][0][0], 3), round(extent[offset][0][1], 3)],
                           AXES[other[1]]: [round(extent[offset][1][0], 3), round(extent[offset][1][1], 3)]}}
            for offset, a in sorted(planes.items(), key=lambda kv: -kv[1])]
    total = float(area[inside].sum())
    return faces, aligned_area, total


def voxel_answer(V, F, axis: int, ranges: dict, pitch: float):
    """Interval of the material per column, as sampled on a voxel grid."""
    occ, grids, lo, hi = voxelise(V[F], pitch)
    keep = [np.ones(len(grids[k]), bool) for k in range(3)]
    for k in range(3):
        a, b = ranges[AXES[k]]
        keep[k] = (grids[k] >= a) & (grids[k] <= b)
    region = keep[0][:, None, None] & keep[1][None, :, None] & keep[2][None, None, :]
    inside = occ & region
    if not inside.any():
        return []
    any_solid = inside.any(axis=axis)
    first = np.argmax(inside, axis=axis)
    last = inside.shape[axis] - 1 - np.argmax(np.flip(inside, axis=axis), axis=axis)
    low = np.where(any_solid, grids[axis][first], np.nan)
    high = np.where(any_solid, grids[axis][last], np.nan)
    other = [k for k in range(3) if k != axis]
    levels = []
    for a, b in {(x, y) for x, y in zip(low[any_solid], high[any_solid])}:
        mask = any_solid & (low == a) & (high == b)
        ii, jj = np.nonzero(mask)
        levels.append({
            "interval": [round(float(a) - pitch / 2, 3), round(float(b) + pitch / 2, 3)],
            "thickness": round(float(b - a) + pitch, 3),
            "area": round(float(mask.sum() * pitch * pitch), 3),
            "separate_regions": int(ndimage.label(mask, structure=ndimage.generate_binary_structure(2, 2))[1]),
            "footprint": {AXES[other[0]]: [round(float(grids[other[0]][ii].min()), 3),
                                           round(float(grids[other[0]][ii].max()), 3)],
                          AXES[other[1]]: [round(float(grids[other[1]][jj].min()), 3),
                                           round(float(grids[other[1]][jj].max()), 3)]},
        })
    return sorted(levels, key=lambda L: -L["area"])


MAX_SAMPLES = 2e8


def check_height(V, F, axis_name: str, asked: dict, pitch: float = 0.2) -> dict:
    tris = V[F]
    pts = tris.reshape(-1, 3)
    ranges = asked_ranges(asked, pts.min(0), pts.max(0))
    axis = AXES.index(axis_name)

    faces, aligned, total = surface_answer(tris, axis, ranges)
    share = aligned / total if total else 0.0
    positions = sorted({f["at"] for side in faces.values() for f in side})
    drops = [round(b - a, 4) for a, b in zip(positions, positions[1:])]

    report = {"asked": ranges, "axis": axis_name,
              "surface": {"axis_aligned_share_of_asked_area": round(share, 4),
                          "plane_positions": positions,
                          "gaps_between_positions": drops,
                          "faces": faces}}

    # the fallback is for a surface that offers nothing to measure, not for a low share:
    # a region full of holes is mostly cylindrical wall, and that wall says nothing about
    # height along the axis, so it must not push the exact answer aside
    if not positions:
        # the pitch is in mesh units, so a part 10000 long would ask for 50000^3 samples; at most MAX_SAMPLES
        # samples, which leaves a part about 100 long at the asked pitch
        pitch = max(pitch, float(np.prod(np.ptp(pts, axis=0) + pitch) / MAX_SAMPLES) ** (1 / 3))
        report["fallback"] = {
            "why": f"no face in this range is perpendicular to {axis_name}, so there is no flat face to measure; "
                   f"the voxel answer below is sampled at {pitch} and its interval ends are multiples of "
                   f"that, so a rounded corner can appear as several near-identical intervals",
            "levels": voxel_answer(V, F, axis, ranges, pitch)}

    if not positions:
        report["answer"] = (f"no face perpendicular to {axis_name} inside the range you asked about; "
                            f"see the sampled fallback")
    elif len(positions) == 1:
        report["answer"] = (f"inside the range you asked about, every face perpendicular to {axis_name} sits at "
                            f"{positions[0]}; no height change, over {share * 100:.1f}% of the area")
    else:
        report["answer"] = (f"inside the range you asked about, faces perpendicular to {axis_name} sit at "
                            f"{len(positions)} different positions {positions}; a cell covering two of them would "
                            f"need a boundary between them. Axis-aligned faces are {share * 100:.1f}% of the area here")
    return report
