from polycube_agent.geometry import partition as P
from polycube_agent.tools import _partition_state as S
from polycube_agent.tools.registry import Result

STATE_FILES = ("partition/state.json",)

PARAMETERS = {"type": "object", "properties": {}, "required": []}


def run(ws, **_):
    state = P.undo(S.load(ws))
    if state is None:
        return Result({"ok": False, "error": "no cut to undo"})
    S.save(ws, state, "undo")
    return S.report(ws, state, {"undone": True})
