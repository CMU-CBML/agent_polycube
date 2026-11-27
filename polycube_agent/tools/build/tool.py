"""Build in a temporary directory, registering every retained artifact."""
import io
import json
import tempfile
from pathlib import Path

import numpy as np

from polycube_agent.geometry.lattice import SUB, GridFormatError, evaluate, occupancy, parse_layers
from polycube_agent.geometry.manifold import OCTANTS, defects
from polycube_agent.geometry.compare import comparison
from polycube_agent.geometry.mesh import load_obj, facts
from polycube_agent.tools._structured_grid import NAME, format_failure
from polycube_agent.tools.registry import Result

MAX_PLACES = 10
STATE_FILES = ("part.obj", "grids/*.txt", "builds/*/result.json")
PARAMETERS = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"],
              "additionalProperties": False}


VIEW_SETS = ("standard", "all_axes")
THC_NOTE = (" On a through-hole cell, the four diagonal lines from its corners to the corners of the opening part "
            "the four hexahedra it is made of; they are not cracks or extra cells.")
NOTES = {
    "standard": "six views in two groups of three columns; each group has source above polycube. "
                "Both objects are uniformly fitted independently, preserving their own proportions; "
                "no axis-wise stretching. Views include opposite ISOs, +z, -z, +x, +y. "
                "Permitted size stretching is not by itself a structural defect." + THC_NOTE,
    "all_axes": "eight views in two groups of four columns; each group has source above polycube. "
                "Both objects are uniformly fitted independently, preserving their own proportions; "
                "no axis-wise stretching. Views include opposite ISOs and all six axis sides, "
                "including -x and -y (from below). "
                "Permitted size stretching is not by itself a structural defect." + THC_NOTE
}


def part_contacts(ws, name, shape):
    """Pairs of differently named parts whose cells share a face, from the names given in create_grid/edit_grid.
    The program names nothing itself: unnamed cells are body and never reported.  A part joined to another
    outside the body (an antenna to a leg, say) shows here even when the pictures hide it."""
    from polycube_agent.tools._structured_grid import read_labels
    labels = read_labels(ws, name, shape)
    pairs = {}
    for axis in range(3):
        n = labels.shape[axis]
        lo = labels.take(range(n - 1), axis=axis)
        hi = labels.take(range(1, n), axis=axis)
        for cell in np.argwhere((lo != None) & (hi != None) & (lo != hi)):             # noqa: E711
            other = cell.copy()
            other[axis] += 1
            key = tuple(sorted((labels[tuple(cell)], labels[tuple(other)])))
            entry = pairs.setdefault(key, {"parts": list(key), "shared_faces": 0,
                                           "first_cells": [cell.tolist(), other.tolist()]})
            entry["shared_faces"] += 1
    named = sorted({v for v in labels.ravel() if v is not None})
    return named, [pairs[k] for k in sorted(pairs)]


def solid_contacts(text: str, with_options: bool = False) -> dict:
    """Where solid meets solid only along an edge or at a point, in grid cells.  A count alone does not say
    where, and a contact the model cannot find is easily taken for an ordinary concave corner.  Only facts are
    given, never a repair, and nothing is added when there is no such contact."""
    occ = occupancy(parse_layers(text))
    d = defects(occ)

    def solid_cells(sub_cells):
        out = set()
        for q in sub_cells:
            if all(0 <= q[k] < occ.shape[k] for k in range(3)) and occ[tuple(q)]:
                out.add(tuple(int(v) // SUB for v in q))
        return sorted(out)

    edges = {}
    for e in d["edges"]:                              # one cell edge is SUB segments of the finer lattice
        cells = solid_cells(e["incident_cells"])
        edges.setdefault((e["axis"], tuple(cells)), None)
    points = {}
    for v in d["point_only_vertices"]:
        cells = solid_cells([[v[k] - 1 + o[k] for k in range(3)] for o in OCTANTS])
        points.setdefault(tuple(cells), None)
    out = {"point_only_contacts": d["point_only_vertex_count"]}
    if edges:
        out["edge_only_contacts_at"] = [{"solid_cells": [list(c) for c in cells], "along": axis}
                                        for axis, cells in sorted(edges)][:MAX_PLACES]
    if points:
        out["point_only_contacts_at"] = [{"solid_cells": [list(c) for c in cells]}
                                         for cells in sorted(points)][:MAX_PLACES]
    if edges or points:
        out["contacts_at_note"] = ("grid cells [x,y,z] of solid that meets other solid only along one edge or at "
                                   f"one point there; at most {MAX_PLACES} of each are listed")
    if edges and with_options:
        # the one-cell changes that remove these contacts, fill or remove, with their results (facts only)
        from polycube_agent.geometry.contact_options import NOTE, edge_contact_options
        pairs = [cells for _, cells in sorted(edges) if len(cells) == 2][:MAX_PLACES]
        options, truncated = edge_contact_options(parse_layers(text), pairs)
        out["edge_contact_options"] = options
        out["edge_contact_options_note"] = NOTE + (" Only the first options are listed." if truncated else "")
    return out


def run(ws, name, _options=None, **_):
    views = (_options or {}).get("views", "standard")   # a stage setting, never the model's
    if views not in VIEW_SETS:
        return Result({"ok": False, "error": f"build option views must be one of {VIEW_SETS}"}, budget_exempt=True)
    # the organic route's settled parts list goes back with every result, so a comparison is read against
    # what was decided before the grid, not against whatever the long thinking since then remembers
    parts = None
    if (_options or {}).get("parts"):
        try:
            parts = ws.get("parts/list.md").read_text()
        except KeyError:
            return Result({"ok": False, "error": "build option parts needs parts/list.md, which no stage recorded"},
                          budget_exempt=True)
    if not isinstance(name, str) or not NAME.fullmatch(name):
        return Result({"ok": False, "error": "invalid grid name"}, budget_exempt=True)
    folder = f"builds/{name}"
    if f"{folder}/result.json" in ws.manifest:
        result = json.loads(ws.get(f"{folder}/result.json").read_text())
        return Result(result, [result["comparison_image"]])
    try:
        text = ws.get(f"grids/{name}.txt").read_text()
    except (KeyError, OSError) as exc:
        return Result({"tool": "build", "ok": False, "error": str(exc),
                       "next_action": "Save the grid with create_grid or edit_grid before building."}, budget_exempt=True)
    try:
        parse_layers(text)
    except GridFormatError as exc:
        return Result({"tool": "build", **format_failure(exc)}, budget_exempt=True)
    try:
        with tempfile.TemporaryDirectory(prefix="polycube-build-") as d:
            rep = evaluate(text, ws.get("part.obj"), Path(d), name)
            stl = Path(d) / f"{name}.stl"
            from polycube_agent.geometry.compare import ALL_AXES
            pic = comparison(ws.get("part.obj"), stl, rep, views=ALL_AXES if views == "all_axes" else None)
            source = facts(*load_obj(ws.get("part.obj")))
            topo = rep["polycube_topology"]
            result = {"tool": "build", "ok": True, "grid_xyz": rep["grid_xyz"],
                      "cells": rep["polycube_cell_count"], "cell_census": rep["cell_census"],
                      "polycube_genus": topo["genus"], "source_genus": source["genus"],
                      "genus_matches": topo["genus"] == source["genus"],
                      "polycube_components": topo["components"], "enclosed_voids": topo["cavities"],
                      "edge_only_contacts": topo["pinch_edges"],
                      **solid_contacts(text, bool((_options or {}).get("contact_options"))),
                      "comparison_image": f"{folder}/comparison.png",
                      "comparison_note": NOTES[views],
                      "holes": None}
            if parts is not None:
                result["your_parts_list"] = parts
            if (_options or {}).get("part_contacts"):
                named, contacts = part_contacts(ws, name, parse_layers(text).shape)
                result["named_parts"] = named
                result["named_part_contacts"] = contacts
                result["named_part_contacts_note"] = (
                    "pairs of differently named parts (names from create_grid/edit_grid) whose cells share a face; "
                    "unnamed cells are body and are not reported")
            ws.put(f"{folder}/{name}.stl", "program", "geometry.lattice", copy_from=stl)
            if (Path(d) / f"{name}.vtk").exists():          # the hexahedra, for the hex-mesh hand-over
                ws.put(f"{folder}/{name}.vtk", "program", "geometry.lattice", copy_from=Path(d) / f"{name}.vtk")
            # the overlap number stays in report.json for comparing runs; it is deliberately kept out
            # of what the model reads: a polycube is judged by its structure and by looking, and a
            # number to push up invites fitting to the number
            rep.update(obj="part.obj", stl=f"{folder}/{name}.stl")
            ws.put(f"{folder}/report.json", "program", "geometry.lattice", data=json.dumps(rep, indent=1))
            buf = io.BytesIO(); pic.save(buf, format="PNG")
            ws.put(result["comparison_image"], "program", "geometry.compare", data=buf.getvalue())
            ws.put(f"{folder}/result.json", "program", "build", data=json.dumps(result, indent=1),
                   grid_sha256=ws.manifest[f"grids/{name}.txt"]["sha256"])
        return Result(result, [result["comparison_image"]])
    except (ValueError, KeyError, OSError) as exc:
        return Result({"tool": "build", "ok": False, "error": str(exc)})
