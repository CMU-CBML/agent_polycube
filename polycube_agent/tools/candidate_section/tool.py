"""Candidate structure viewer: sections of the model's own grid, optionally beside source sections at
positions the model chooses.  It does not establish correspondence; the pairing is recorded as the model's."""
from polycube_agent.geometry.lattice import GridFormatError, parse_layers
from polycube_agent.geometry.mesh import load_obj
from polycube_agent.geometry.section import grid_section_panels, section_panels, side_by_side
from polycube_agent.tools.registry import Result
from polycube_agent.tools.section.tool import save_panels

MAX_POSITIONS = 3
STATE_FILES = ("grids/*.txt",)
PARAMETERS = {"type": "object", "properties": {
    "grid": {"type": "string", "description": "the name of one of your grids"},
    "axis": {"type": "string", "enum": ["x", "y", "z"]},
    "at": {"type": "array", "items": {"type": "number"}, "description": "positions in cells along axis"},
    "source_at": {"type": "array", "items": {"type": "number"},
                  "description": "optional: one source position (world) per cell position, drawn beside it"}},
    "required": ["grid", "axis", "at"], "additionalProperties": False}
NOTE = "left: SOURCE (world)   right: YOUR CANDIDATE (cells)   - pairing chosen by you, not checked by the program"


def run(ws, grid=None, axis=None, at=None, source_at=None, _options=None, **extra):
    if extra or axis not in ("x", "y", "z") or not isinstance(grid, str) or not at:
        return Result({"ok": False, "error": "give grid, axis (x, y or z) and at (cells)"}, budget_exempt=True)
    if len(at) > MAX_POSITIONS:
        return Result({"ok": False, "error": f"at most {MAX_POSITIONS} positions per call, one picture each"},
                      budget_exempt=True)
    if source_at is not None and len(source_at) != len(at):
        return Result({"ok": False, "error": "source_at needs one world position per cell position"},
                      budget_exempt=True)
    try:
        cells = parse_layers(ws.get(f"grids/{grid}.txt").read_text())
    except (KeyError, OSError):
        return Result({"ok": False, "error": f"no grid named {grid!r}; give the name of one of your grids"},
                      budget_exempt=True)
    except GridFormatError as exc:
        return Result({"ok": False, "error": f"grid {grid!r} does not parse: {exc}"}, budget_exempt=True)
    colour = bool((_options or {}).get("thc_colour"))
    if source_at is None:
        panels, infos = grid_section_panels(cells, axis, at, thc_colour=colour)
        out = {"tool": "candidate_section", "ok": bool(panels), "grid": grid, "units": "cells", "sections": infos}
    else:
        # pair by pair, in the model's own order: a pair with an unusable side refuses the whole request, so no
        # picture ever joins two halves the model did not pair
        V, F = load_obj(ws.get("part.obj"))
        panels, infos, src_infos, bad = [], [], [], []
        for i, (c, s) in enumerate(zip(at, source_at)):
            cp, ci = grid_section_panels(cells, axis, [c], thc_colour=colour)
            sp, si = section_panels(V, F, axis, at=[s])
            infos += ci; src_infos += si
            if len(cp) != 1 or len(sp) != 1:
                bad.append({"pair": i, "cells_at": c, "source_at": s,
                            "candidate_ok": len(cp) == 1, "source_ok": len(sp) == 1})
                continue
            panels.append(side_by_side(sp[0], cp[0], NOTE))
        out = {"tool": "candidate_section", "ok": not bad, "grid": grid, "units": "cells", "sections": infos,
               "source_sections": src_infos}
        if bad:
            out["error"] = "a pair has a position outside the part or the grid; nothing drawn"
            out["invalid_pairs"] = bad
            return Result(out, budget_exempt=True)
        out["pairing"] = {"chosen_by": "model", "checked_by_program": False,
                          "pairs": [{"source_at": s, "cells_at": c} for s, c in zip(source_at, at)]}
    names = save_panels(ws, panels, axis, "tools.candidate_section", f"_{grid}", at=at, grid=grid,
                        source_at=source_at)
    return Result(out, names)
