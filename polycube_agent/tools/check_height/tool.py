from polycube_agent.geometry.heights import check_height
from polycube_agent.geometry.mesh import load_obj
from polycube_agent.tools.registry import Result

RANGE = {"type": "array", "items": {"type": "number"}, "description": "range [lo, hi]; omit for the whole extent"}
PARAMETERS = {"type": "object", "properties": {
    "axis": {"type": "string", "enum": ["x", "y", "z"]}, "x": RANGE, "y": RANGE, "z": RANGE}, "required": ["axis"]}


def run(ws, axis, x=None, y=None, z=None, _options=None, **_):
    if axis not in ("x", "y", "z"):
        return Result({"ok": False, "error": "axis must be x, y or z"})
    asked = {k: v for k, v in (("x", x), ("y", y), ("z", z)) if isinstance(v, list) and len(v) == 2}
    V, F = load_obj(ws.get("part.obj"))
    return Result(check_height(V, F, axis, asked, pitch=(_options or {}).get("pitch", 0.2)))
