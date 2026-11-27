"""zoom: a closer look at a box of a built candidate, source and polycube side by side.

Bounded so it stays a check on the grid, not a hunt for detail: it needs a built grid, the box is at least
`min_cells` cells along every axis (a detail smaller than a cell stays as small as it is in the build picture,
which is what may be left out), and a run has `max_calls` of them.
"""
import io
import json

import numpy as np

from polycube_agent.tools.registry import Result

PARAMETERS = {"type": "object", "properties": {
    "grid": {"type": "string", "description": "the name of a grid you have built"},
    "min": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3,
            "description": "first cell of the box [x, y, z], inclusive"},
    "max": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3,
            "description": "last cell of the box [x, y, z], inclusive"}},
    "required": ["grid", "min", "max"]}


def describe(options):
    o = {"max_calls": 3, "min_cells": 3, **(options or {})}
    return (f"The box spans at least {o['min_cells']} cells along each axis (fewer only where the grid itself is "
            f"smaller); a run has {o['max_calls']} zooms.")


def cell_edges(ws, grid):
    """Every edge of the hexahedra's outer faces (cell edges, and the THC corner-to-opening lines), as the
    (start, end, face normal) segments compare.panel draws; in the STL's coordinates, which are the grid's."""
    from polycube_agent.geometry.lattice import cell_faces, parse_layers
    quads, _ = cell_faces(parse_layers(ws.get(f"grids/{grid}.txt").read_text()))
    return np.asarray([(q[m], q[(m + 1) % 4], n) for q, n in quads for m in range(4)], float).reshape(-1, 3, 3)


def run(ws, grid, min, max, _options=None, **_):
    from polycube_agent.geometry.compare import ALL_AXES, comparison
    opts = {"max_calls": 3, "min_cells": 3, "size": 300, **(_options or {})}
    used = sum(1 for k in ws.manifest if k.startswith("zoom/"))
    if used >= opts["max_calls"]:
        return Result({"tool": "zoom", "ok": False, "error": f"all {opts['max_calls']} zooms of this run are used"},
                      budget_exempt=True)
    try:
        rep = json.loads(ws.get(f"builds/{grid}/report.json").read_text())
        stl = ws.get(f"builds/{grid}/{grid}.stl")
    except (KeyError, OSError):
        return Result({"tool": "zoom", "ok": False, "error": f"no built grid named {grid!r}: build it first"},
                      budget_exempt=True)
    lo, hi = np.asarray(min, int), np.asarray(max, int)
    shape = np.asarray(rep["grid_xyz"], int)
    if (lo < 0).any() or (hi >= shape).any() or (hi < lo).any():
        return Result({"tool": "zoom", "ok": False,
                       "error": f"the box must lie in the grid (cells 0..{(shape - 1).tolist()}) with min <= max"},
                      budget_exempt=True)
    need = np.minimum(opts["min_cells"], shape)
    if (hi - lo + 1 < need).any():
        return Result({"tool": "zoom", "ok": False,
                       "error": f"the box must span at least {need.tolist()} cells along x, y, z; it spans "
                                f"{(hi - lo + 1).tolist()}"}, budget_exempt=True)
    origin = np.asarray(rep["polycube_origin"], float)        # the solid's first cell; fractions are of its box
    extent = np.asarray(rep["polycube_cells_bbox"], float)
    region = np.clip(np.stack([(lo - origin) / extent, (hi + 1 - origin) / extent], axis=1), 0, 1)
    if (region[:, 1] <= region[:, 0]).any():
        return Result({"tool": "zoom", "ok": False, "error": "the box holds no part of the solid"},
                      budget_exempt=True)
    title = f"zoom on {grid}, cells {lo.tolist()} to {hi.tolist()}: both cut at the box (tan = cut material); lines are cell edges"
    pic = comparison(ws.get("part.obj"), stl, rep, size=opts["size"], views=ALL_AXES, region=region.tolist(),
                     title=title, polycube_lines=cell_edges(ws, grid))
    name = f"zoom/zoom_{used + 1:02d}_{grid}.png"
    buf = io.BytesIO(); pic.save(buf, format="PNG")
    ws.put(name, "program", "geometry.compare", data=buf.getvalue(), grid=grid, min=lo.tolist(), max=hi.tolist())
    return Result({"tool": "zoom", "ok": True, "zooms_left": opts["max_calls"] - used - 1,
                   "how_to_read": "source above, your polycube below, each framed on the box and cut at its faces; "
                                  "tan is where the box cuts through material; the source box is the same "
                                  "fraction of the source's bounding box"},
                  [name])
