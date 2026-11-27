from polycube_agent.tools import _partition_state as S

STATE_FILES = ("partition/state.json",)

PARAMETERS = {"type": "object", "properties": {}, "required": []}


def run(ws, **_):
    return S.report(ws, S.load(ws), {})
