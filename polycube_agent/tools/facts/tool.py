from polycube_agent.geometry.mesh import facts, load_obj
from polycube_agent.tools.registry import Result

PARAMETERS = {"type": "object", "properties": {}, "required": []}


def run(ws, **_):
    V, F = load_obj(ws.get("part.obj"))
    return Result(facts(V, F))
