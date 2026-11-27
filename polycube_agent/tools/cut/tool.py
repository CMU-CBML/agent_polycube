from polycube_agent.geometry import partition as P
from polycube_agent.tools import _partition_state as S
from polycube_agent.tools.registry import Result

STATE_FILES = ("partition/state.json",)

PARAMETERS = {"type": "object", "properties": {
    "piece": {"type": "string", "description": "id of the piece to cut, e.g. P1"},
    "axis": {"type": "string", "enum": ["x", "y", "z"]},
    "at": {"type": "number", "description": "roughly where, in world coordinates along that axis"}},
    "required": ["piece", "axis", "at"]}


def run(ws, piece, axis, at, _options=None, **_):
    state = S.load(ws)
    V, F, mat = S.context(ws)
    r = P.cut(V, F, mat, state, str(piece), str(axis), float(at))
    if not r["ok"]:
        return Result({k: v for k, v in r.items()})
    S.save(ws, r["state"], r["cut"])
    return S.report(ws, r["state"], {"cut": r["cut"], "snapped": r["snapped"], "replaced_by": r["replaced_by"]})
