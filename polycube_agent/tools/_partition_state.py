"""Shared by the partition tools: the part, its checked material model, and the pieces so far.

The state lives in the run directory (partition/state.json) and every change is recorded through ws.put, so
the manifest shows which call made it.  The voxel model is built once per process and kept on the workspace.
"""

import io
import json

from polycube_agent.geometry import partition as P
from polycube_agent.geometry.mesh import facts, load_obj
from polycube_agent.geometry.topology import Material

STATE = "partition/state.json"


def context(ws):
    if not hasattr(ws, "_partition"):
        V, F = load_obj(ws.get("part.obj"))
        mat = Material(V, F, facts(V, F)["genus"])
        ws._partition = (V, F, mat)
        ws._partition_pictures = 0
        ws.put("partition/calibration.json", "program", "geometry.topology",
               data=json.dumps({"mesh_genus": mat.mesh_genus, "reliable": mat.reliable, "checks": mat.checks}, indent=1))
    return ws._partition


def load(ws):
    V, F, mat = context(ws)
    if STATE not in ws.manifest:
        state = P.initial_state(V)
        save(ws, state, "partition start")
        return state
    return json.loads(ws.get(STATE).read_text())


def save(ws, state, why):
    ws.put(STATE, "program", "geometry.partition", data=json.dumps(state, indent=1), last_change=why)


def report(ws, state, extra: dict) -> "Result":
    from polycube_agent.tools.registry import Result
    V, F, mat = context(ws)
    ws._partition_pictures += 1
    name = f"partition/pieces_{ws._partition_pictures:02d}.png"
    buf = io.BytesIO()
    P.picture(V, F, state).save(buf, format="PNG")
    ws.put(name, "program", "geometry.partition", data=buf.getvalue())
    body = {"ok": True, **extra, "pieces": P.summary(mat, state),
            "how_to_read": "the picture paints each piece in its own colour, same ids as the list"}
    if not mat.reliable:
        body["warning"] = "the voxel model's tunnels do not match the mesh's genus: every cut will be refused"
    return Result(body, [name])
