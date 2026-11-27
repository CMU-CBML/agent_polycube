"""The organic route's parts list: written by the gridder before any grid, with only the looking tools, and shown
back with every build.  Run directly; no model server.
"""
import copy
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polycube_agent.environment.workspace import Workspace                    # noqa: E402
from polycube_agent.models.scripted import Scripted                           # noqa: E402
from polycube_agent.pipeline.stages import parts_block, run_pipeline          # noqa: E402

RING = ROOT / "tests/data/ring.obj"
ORGANIC = ROOT / "config/organic.json"


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        out.update(flat(v, pre + k + ".") if isinstance(v, dict) else {pre + k: v})
    return out


def test_the_block_is_read_from_the_end_of_the_reply():
    assert parts_block("I think <parts>\na\n</parts> no, <parts>\nb x2\n</parts>") == "b x2"
    for bad in ("no list", "<parts>\n  \n</parts>"):
        try:
            parts_block(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


class Spy(Scripted):
    def __init__(self, turns):
        super().__init__(turns)
        self.requests = []

    def reply(self, messages, tools, max_tokens):
        self.requests.append((copy.deepcopy(messages), [t["function"]["name"] for t in tools]))
        return super().reply(messages, tools, max_tokens)


def texts(messages):
    out = []
    for m in messages:
        c = m.get("content")
        out += [c] if isinstance(c, str) else [p.get("text", "") for p in (c or []) if isinstance(p, dict)]
    return "\n".join(out)


def test_a_reply_without_a_list_stops_the_run_and_is_not_asked_again():
    cfg = json.loads(ORGANIC.read_text())
    cfg["pipeline"] = ["load_part", "parts", "gridder", "verify"]
    model = Spy([{"say": "It is a ring."}, {"say": "<parts>\nnone\n</parts>"}])
    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / "run")
        results = run_pipeline(ws, cfg, {"part": RING, "model": model})
        assert results[-1]["stage"] == "parts" and results[-1]["status"] == "missing_parts", results
        assert len(model.requests) == 1
        assert ws.audit() == []


def test_the_build_option_refuses_when_no_list_was_recorded():
    from polycube_agent.tools.build.tool import run as build
    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / "run")
        out = build(ws, "attempt1", _options={"parts": True})
        assert out.data["ok"] is False and "parts/list.md" in out.data["error"], out.data


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(name, "ok")
