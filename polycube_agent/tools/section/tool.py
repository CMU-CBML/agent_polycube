import io

from polycube_agent.geometry.mesh import load_obj
from polycube_agent.geometry.section import section_panels
from polycube_agent.tools.registry import Result

MAX_POSITIONS = 3     # one picture per position, at most this many per call (stage option max_positions)
PARAMETERS = {"type": "object", "properties": {
    "axis": {"type": "string", "enum": ["x", "y", "z"]},
    "frac": {"type": "array", "items": {"type": "number"},
             "description": "positions as fractions 0..1 of the bounding box along axis"},
    "at": {"type": "array", "items": {"type": "number"}, "description": "positions as world coordinates along axis"}},
    "required": ["axis"]}


def run(ws, axis, frac=None, at=None, _options=None, **_):
    opts = {"res": 320, "list_enclosed_air": True, **(_options or {})}
    if axis not in ("x", "y", "z"):
        return Result({"ok": False, "error": "axis must be x, y or z"})
    if not (frac or at):
        return Result({"ok": False, "error": "give positions as at (world) or frac (0..1)"})
    most = opts.get("max_positions", MAX_POSITIONS)
    if len(at or []) + len(frac or []) > most:
        return Result({"ok": False, "error": f"at most {most} positions per call, each returned as its own picture; "
                                             "split the request"}, budget_exempt=True)
    V, F = load_obj(ws.get("part.obj"))
    panels, infos = section_panels(V, F, axis, at=at, frac=frac, res=opts["res"],
                                   list_enclosed_air=opts["list_enclosed_air"])
    out = {"tool": "section", "ok": bool(panels), "sections": infos}
    if opts["list_enclosed_air"]:
        out["note"] = "enclosed_air_regions are numbered in each image in the listed order"
    names = save_panels(ws, panels, axis, "geometry.section", at=at, frac=frac,
                        list_enclosed_air=opts["list_enclosed_air"])
    return Result(out, names)


def save_panels(ws, panels, axis, by, suffix="", **details):
    names = []
    for panel in panels:
        n = sum(1 for k in ws.manifest if k.startswith("sections/")) + 1
        name = f"sections/section_{n:02d}_{axis}{suffix}.png"
        buf = io.BytesIO(); panel.save(buf, format="PNG")
        ws.put(name, "program", by, data=buf.getvalue(), axis=axis, **details)
        names.append(name)
    return names
