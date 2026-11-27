"""The completion gate: a final answer must select a candidate with a recorded, successful build.  The case is
a gridder that edited a grid, never built it, and wrote that its build had passed.
Run directly; no model server.
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polycube_agent.environment.workspace import Workspace          # noqa: E402
from polycube_agent.models.scripted import Scripted                 # noqa: E402
from polycube_agent.pipeline.stages import run_pipeline             # noqa: E402

CFG = json.loads((ROOT / "config/organic.json").read_text())
CFG["pipeline"] = ["load_part", "gridder", "verify"]                      # the gate belongs to the gridder stage
CFG["stages"]["gridder"]["tool_options"]["build"].update(parts=False, part_contacts=False)   # no parts stage here
CREATE = {"call": "create_grid", "args": {"name": "a", "size": [1, 1, 1], "fill": "Tz", "operations": []}}
EDIT = {"call": "edit_grid", "args": {"name": "b", "base": "a", "operations": [
    {"min": [0, 0, 0], "max": [0, 0, 0], "expect": "Tz", "value": "Tz"}]}}
CLAIM = {"say": "Build of b succeeded with all objective checks passing.\n<final_grid>b</final_grid>"}


def run(turns, limit=None):
    cfg = json.loads(json.dumps(CFG))
    if limit is not None:
        cfg["stages"]["gridder"]["completion_reminders"] = limit
    d = tempfile.mkdtemp()
    ws = Workspace(Path(d) / "run")
    model = Scripted(turns)
    results = run_pipeline(ws, cfg, {"part": ROOT / "tests/data/ring.obj", "model": model})
    rows = [json.loads(line) for line in (ws.root / "trajectory.jsonl").read_text().splitlines()]
    return ws, results, rows


def test_an_unbuilt_selection_goes_back_with_the_reason_and_is_fixed():
    ws, results, rows = run([CREATE, {"call": "build", "args": {"name": "a"}}, EDIT, CLAIM,
                             {"call": "build", "args": {"name": "b"}}, {"say": "<final_grid>b</final_grid>"}])
    assert results[-1]["result"] == "PASS", results
    assert results[1]["completion_reminders"] == 1, results[1]
    note = ws.get("gridder/completion_reminder_1.md").read_text()
    assert "no build of b is recorded in this run" in note and "Candidates built in this run: a." in note, note
    assert ws.manifest["gridder/completion_reminder_1.md"]["source"] == "program"
    assert "Build of b succeeded" in ws.get("gridder/answer_before_reminder_1.md").read_text()
    assert ws.get("gridder/answer.md").read_text() == "<final_grid>b</final_grid>"
    assert [r["problem"] for r in rows if r.get("kind") == "completion_gate"] == ["no build of b is recorded in this run"]
    assert ws.audit() == []


def test_a_valid_answer_is_not_disturbed():
    ws, results, rows = run([CREATE, {"call": "build", "args": {"name": "a"}}, {"say": "<final_grid>a</final_grid>"}])
    assert results[-1]["result"] == "PASS" and "completion_reminders" not in results[1], results
    assert not any(k.startswith("gridder/completion_reminder") for k in ws.manifest)
    assert not any(r.get("kind") == "completion_gate" for r in rows)


def test_the_gate_asks_once_builds_nothing_itself_and_verify_still_decides():
    ws, results, rows = run([CREATE, {"call": "build", "args": {"name": "a"}}, EDIT, CLAIM, CLAIM, CLAIM])
    assert results[1]["completion_reminders"] == 1, results[1]              # the limit, not a loop
    assert "builds/b/result.json" not in ws.manifest                         # the program built nothing for it
    assert results[-1]["result"] == "FAIL", results[-1]
    assert sum(r.get("kind") == "completion_gate" for r in rows) == 1


def test_a_missing_selection_is_named_too_and_zero_turns_the_gate_off():
    ws, results, _ = run([CREATE, {"call": "build", "args": {"name": "a"}}, {"say": "Done."},
                          {"say": "<final_grid>a</final_grid>"}])
    assert results[-1]["result"] == "PASS" and results[1]["completion_reminders"] == 1, results
    assert "final" in ws.get("gridder/completion_reminder_1.md").read_text().lower()
    ws, results, _ = run([CREATE, {"call": "build", "args": {"name": "a"}}, EDIT, CLAIM], limit=0)
    assert results[-1]["result"] == "FAIL" and "completion_reminders" not in results[1], results


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(name, "ok")
