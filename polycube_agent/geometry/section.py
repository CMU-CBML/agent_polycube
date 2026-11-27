"""Axis-aligned cross-sections of the part: material dark, air white, world-unit ticks.

A stage that is told nothing about holes can get the sections without the list of air regions enclosed by
material (list_enclosed_air=False).
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .render import font
from .voxel import parity_occupancy

AXES = "xyz"


def nice_step(extent: float) -> float:
    raw = extent / 6
    k = 10 ** math.floor(math.log10(raw))
    return next(m * k for m in (1, 2, 5, 10) if m * k >= raw)


# The two in-plane axes of a section, (image right, image up), as the matching view camera shows them: an x
# section as from the -x camera (right +z, up +y), a y section as from below (right +x, up +z), a z section as from
# the +z camera (right +x, up +y).  Any other choice turns a section a quarter turn against the views, and front
# and back or up and down are then misread.
PLANE_AXES = {0: (2, 1), 1: (0, 2), 2: (0, 1)}


def section_one(tris, lo, hi, axis: int, value: float, res: int, list_enclosed_air: bool = True):
    o = list(PLANE_AXES[axis])
    ext = hi - lo
    step = max(ext[o[0]], ext[o[1]]) / res
    # sample centres are nudged off the lattice so no ray runs along a mesh edge
    u = lo[o[0]] + (np.arange(max(1, math.ceil(ext[o[0]] / step))) + 0.5 + 0.0137) * step
    v = lo[o[1]] + (np.arange(max(1, math.ceil(ext[o[1]] / step))) + 0.5 + 0.0071) * step
    # just above the asked position, or just below it at the top face, so the cut never leaves the part (a
    # cut at 99.99 of a part 100 long must not sample outside it); the info says which.  The nudge is bounded by
    # this axis's own extent, so a very thin part is not sampled outside either
    span = float(ext[axis])
    nudge = min(0.000137 * float(ext.max()), 0.001 * span)
    sampled = value + nudge if value + nudge < hi[axis] else value - nudge
    sampled = min(max(sampled, lo[axis] + nudge / 2), hi[axis] - nudge / 2)
    coords = [None, None, None]
    coords[axis], coords[o[0]], coords[o[1]] = np.array([sampled]), u, v
    occ = np.take(parity_occupancy(tris, *coords), 0, axis=axis)      # in axis-index order of the other two
    if o[0] > o[1]:
        occ = occ.T                                                  # (len u, len v): u right, v up

    pad = np.pad(~occ, 1, constant_values=True)
    air, n_air = ndimage.label(pad, structure=ndimage.generate_binary_structure(2, 1))
    outside = air[0, 0]
    holes = []
    for label in range(1, n_air + 1):
        if label == outside:
            continue
        ii, jj = np.nonzero(air[1:-1, 1:-1] == label)
        if not len(ii):
            continue
        holes.append({
            "centre": {AXES[o[0]]: round(float(u[ii].mean()), 3), AXES[o[1]]: round(float(v[jj].mean()), 3)},
            "range": {AXES[o[0]]: [round(float(u[ii].min() - step / 2), 3), round(float(u[ii].max() + step / 2), 3)],
                      AXES[o[1]]: [round(float(v[jj].min() - step / 2), 3), round(float(v[jj].max() + step / 2), 3)]},
            "area": round(float(len(ii) * step * step), 3),
        })
    holes.sort(key=lambda h: (-h["area"], h["centre"][AXES[o[0]]], h["centre"][AXES[o[1]]]))
    material = ndimage.label(occ, structure=ndimage.generate_binary_structure(2, 2))[1]
    info = {"axis": AXES[axis], "at": round(float(value), 4), "sampled_at": float(f"{sampled:.7g}"),
            "sampled_side": "just above the asked position" if sampled > value else "just below the asked position",
            "image_right": "+" + AXES[o[0]], "image_up": "+" + AXES[o[1]],
            "material_fraction_of_bbox_section": round(float(occ.mean()), 4),
            "material_pieces": int(material),
            "sample_spacing": round(float(step), 4)}
    if list_enclosed_air:
        info["enclosed_air_regions"] = holes
    return occ, u, v, step, info


def draw_section(occ, u, v, step, info, lo, hi, scale_px: int) -> Image.Image:
    o0, o1 = info["image_right"][1], info["image_up"][1]
    ox, oy = AXES.index(o0), AXES.index(o1)
    w, h = occ.shape[0] * scale_px, occ.shape[1] * scale_px
    ml, mt, mr, mb = 70, 54, 20, 44
    # a narrow section (long thin part) must still leave room for the title lines
    img = Image.new("RGB", (max(w + ml + mr, 560), h + mt + mb), (255, 255, 255))
    body = Image.fromarray(np.where(occ.T[::-1], 70, 245).astype(np.uint8)).convert("RGB")
    img.paste(body.resize((w, h), Image.NEAREST), (ml, mt))
    d = ImageDraw.Draw(img)
    d.rectangle([ml - 1, mt - 1, ml + w, mt + h], outline=(150, 150, 150))
    d.text((8, 6), f"section at {info['axis']} = {info['at']}   dark = material, white = air",
           fill=(0, 0, 0), font=font(15))
    listed = f"   enclosed air regions: {len(info['enclosed_air_regions'])}" if "enclosed_air_regions" in info else ""
    d.text((8, 26), f"image right = {info['image_right']}   image up = {info['image_up']}{listed}",
           fill=(60, 60, 60), font=font(13))
    for k, (axis_index, along) in enumerate(((ox, "u"), (oy, "v"))):
        a0, a1 = lo[axis_index], hi[axis_index]
        s = nice_step(a1 - a0)
        t = math.ceil(a0 / s) * s
        while t <= a1 + 1e-9:
            if along == "u":
                x = ml + (t - a0) / step * scale_px
                d.line([x, mt + h, x, mt + h + 5], fill=(0, 0, 0))
                d.text((x - 14, mt + h + 8), f"{t:g}", fill=(0, 0, 0), font=font(12))
            else:
                y = mt + h - (t - a0) / step * scale_px
                d.line([ml - 5, y, ml, y], fill=(0, 0, 0))
                d.text((6, y - 7), f"{t:g}", fill=(0, 0, 0), font=font(12))
            t += s
    for n, hole in enumerate(info.get("enclosed_air_regions", []), 1):
        cx = ml + (hole["centre"][o0] - lo[ox]) / step * scale_px
        cy = mt + h - (hole["centre"][o1] - lo[oy]) / step * scale_px
        d.text((cx + 4, cy - 6), str(n), fill=(200, 40, 40), font=font(12))
    return img


def section_panels(V, F, axis_name: str, at=None, frac=None, res: int = 320, list_enclosed_air: bool = True):
    """(one picture per position cut, one info per position asked for).  Each picture is sent on its own: a stack
    of many sections reaches the model too small to read."""
    tris = V[F]
    lo, hi = V[np.unique(F)].min(0), V[np.unique(F)].max(0)
    axis = AXES.index(axis_name)
    values = [float(v) for v in (at or [])] + [float(lo[axis] + f * (hi[axis] - lo[axis])) for f in (frac or [])]
    panels, infos = [], []
    for value in values:
        if not lo[axis] <= value <= hi[axis]:
            infos.append({"axis": axis_name, "at": value, "error": f"outside bbox {lo[axis]:.4f}..{hi[axis]:.4f}"})
            continue
        occ, u, v, step, info = section_one(tris, lo, hi, axis, value, res, list_enclosed_air)
        scale = max(1, 640 // max(occ.shape))
        panels.append(draw_section(occ, u, v, step, info, lo, hi, scale))
        infos.append(info)
    return panels, infos


THC_RING = (66, 120, 205)        # a THC's own ring, as the build pictures colour through-hole cells


def grid_section_panels(grid: np.ndarray, axis_name: str, at, cell_px: int = 64, thc_colour: bool = False):
    """Sections of a polycube candidate (a parsed grid) at positions in cell units: cell i spans i..i+1.  Same picture
    as the source sections (material dark, air white, same image right/up per axis) plus thin cell lines and cell
    indices, so the model can lay its own polycube beside the source at the place it measured.  A THC shows as its
    ring: the narrower opening next to a whole empty cell is the step it makes there."""
    from .lattice import SUB, occupancy
    occ3 = occupancy(grid)
    # with thc_colour the ring of a THC is drawn blue, so the quarter cell it puts between a hole and its
    # neighbour does not merge with the cubes around it (otherwise the ring reads as the hole's own wall)
    ring3 = occ3 & np.repeat(np.repeat(np.repeat(np.char.startswith(grid.astype(str), "T"), SUB, 0), SUB, 1), SUB, 2)
    axis = AXES.index(axis_name)
    o = list(PLANE_AXES[axis])
    n = grid.shape
    panels, infos = [], []
    for value in [float(v) for v in at]:
        if not 0 <= value <= n[axis]:
            infos.append({"axis": axis_name, "at": value, "error": f"outside the grid 0..{n[axis]} (cells)"})
            continue
        k = min(int(value * SUB), n[axis] * SUB - 1)
        occ = np.take(occ3, k, axis=axis)
        ring = np.take(ring3, k, axis=axis)
        if o[0] > o[1]:
            occ, ring = occ.T, ring.T                                  # (u right, v up)
        material = ndimage.label(occ, structure=ndimage.generate_binary_structure(2, 2))[1]
        info = {"axis": axis_name, "at_cells": round(value, 4), "inside_cell": int(value) if value < n[axis] else
                n[axis] - 1, "sampled_at_cells": round((k + 0.5) / SUB, 4),
                "sampled_side": "just below the asked position (the grid's top face)" if value * SUB >= n[axis] * SUB
                else "the quarter-cell layer that contains the asked position",
                "image_right": "+" + AXES[o[0]], "image_up": "+" + AXES[o[1]],
                "material_fraction_of_grid_section": round(float(occ.mean()), 4), "material_pieces": int(material)}
        sp = cell_px // SUB
        w, h = occ.shape[0] * sp, occ.shape[1] * sp
        ml, mt, mr, mb = 50, 54, 20, 36
        img = Image.new("RGB", (max(w + ml + mr, 560), h + mt + mb), (255, 255, 255))
        rgb = np.where(occ.T[::-1, :, None], 70, 245).astype(np.uint8).repeat(3, axis=2)
        if thc_colour:
            rgb[ring.T[::-1]] = THC_RING
        body = Image.fromarray(rgb)
        img.paste(body.resize((w, h), Image.NEAREST), (ml, mt))
        d = ImageDraw.Draw(img)
        for i in range(n[o[0]] + 1):                                    # cell lines and indices
            x = ml + i * cell_px
            d.line([x, mt, x, mt + h], fill=(150, 170, 190))
            if i < n[o[0]]:
                d.text((x + cell_px // 2 - 4, mt + h + 8), str(i), fill=(0, 0, 0), font=font(12))
        for j in range(n[o[1]] + 1):
            y = mt + h - j * cell_px
            d.line([ml, y, ml + w, y], fill=(150, 170, 190))
            if j < n[o[1]]:
                d.text((ml - 20, y - cell_px // 2 - 7), str(j), fill=(0, 0, 0), font=font(12))
        d.rectangle([ml - 1, mt - 1, ml + w, mt + h], outline=(150, 150, 150))
        key = "dark = cube, blue = THC ring, white = air" if thc_colour else "dark = material, white = air"
        d.text((8, 6), f"YOUR POLYCUBE: section at {axis_name} = {value:g} (cells)   {key}",
               fill=(0, 0, 0), font=font(15))
        d.text((8, 26), f"image right = +{AXES[o[0]]}   image up = +{AXES[o[1]]}   numbers = cell indices",
               fill=(60, 60, 60), font=font(13))
        panels.append(img)
        infos.append(info)
    return panels, infos


def side_by_side(left, right, note):
    """A source panel and a candidate panel in one picture, the same height, with the model's own pairing noted."""
    h = max(left.height, right.height)
    scale = lambda im: im.resize((round(im.width * h / im.height), h), Image.Resampling.LANCZOS)
    left, right = scale(left), scale(right)
    out = Image.new("RGB", (left.width + right.width + 12, h + 30), (255, 255, 255))
    d = ImageDraw.Draw(out)
    d.text((8, 6), note, fill=(150, 40, 40), font=font(14))
    out.paste(left, (0, 30)); out.paste(right, (left.width + 12, 30))
    d.line([left.width + 6, 30, left.width + 6, h + 30], fill=(150, 150, 150))
    return out
