"""The CAD front end through run.py, end to end, with the scripted stand-in model (tests/data/smoke.json): no
GPU, no server, a few seconds.  It checks the plumbing (stages, budgets, provenance), not the model.

    python -m pytest tests        or        python tests/test_smoke.py
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PART = ROOT / "tests" / "data" / "ring.obj"


def run(config: str, runs: Path, *args: str, name: str = "t") -> dict:
    out = subprocess.run([sys.executable, "run.py", *(args or (str(PART),)), "--config", config, "--runs", str(runs),
                          "--name", name], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr + out.stdout
    return json.loads(out.stdout)


def test_smoke_pipeline():
    with tempfile.TemporaryDirectory() as d:
        summary = run("tests/data/smoke.json", Path(d))
        assert summary["audit"] == "every file has a record"
        holes = summary["stages"][1]
        assert holes["stage"] == "detect_holes" and holes["holes"] == 1 and holes["mesh_genus"] == 1
        agent = summary["stages"][2]
        assert agent["stage"] == "partitioner" and agent["status"] == "done"
        assert agent["tool_counts"] == {"facts": 1, "views": 1, "section": 1, "check_height": 1, "cut": 2}  # a refused call is not counted
        run_dir = Path(d) / "t"
        manifest = json.loads((run_dir / "manifest.json").read_text())
        assert manifest["part.obj"]["source"] == "input"
        assert manifest["partitioner/task.md"]["source"] == "program"
        assert manifest["holes/holes.json"]["by"] == "geometry.holes"
        assert manifest["partitioner/answer.md"]["source"] == "model"
        kinds = [json.loads(l)["kind"] for l in (run_dir / "trajectory.jsonl").read_text().splitlines()]
        assert kinds.count("tool") == 7 and kinds[0] == "start"
        tools = [json.loads(l) for l in (run_dir / "trajectory.jsonl").read_text().splitlines()
                 if json.loads(l)["kind"] == "tool"]
        facts = tools[0]["result"]
        views, sec, height, sec2, cut1, cut2 = (t["result"] for t in tools[1:7])
        assert tools[1]["images"] == ["views/views_01_shaded.png", "views/views_01_depth.png"]
        # the partitioner is told nothing about holes: no list of enclosed air in its sections
        assert sec["ok"] and all("enclosed_air_regions" not in s for s in sec["sections"]) and sec["measure_used"] == "1/2"
        assert height["surface"]["plane_positions"] == [0.0, 1.0] and height["measure_used"] == "2/2"
        assert sec2["ok"] is False and "budget is used up" in sec2["error"]      # shared budget of 2 spent
        # the ring has no flat face at mid height: the cut snaps to its bottom face and holds nothing below
        assert cut1["ok"] is False and cut2["ok"] is False
        assert manifest["sections/section_01_z.png"]["list_enclosed_air"] is False
        assert facts["genus"] == 1 and facts["closed_manifold"] is True


def test_a_later_run_reuses_an_earlier_partition():
    with tempfile.TemporaryDirectory() as d:
        run("tests/data/smoke.json", Path(d), name="first")
        summary = run("tests/data/smoke.json", Path(d), "--partition", str(Path(d) / "first"), name="second")
        assert [s["stage"] for s in summary["stages"]] == ["load_part", "detect_holes"]
        assert summary["audit"] == "every file has a record"
        manifest = json.loads((Path(d) / "second" / "manifest.json").read_text())
        assert manifest["partition/state.json"]["source"] == "input"
        first = (Path(d) / "first" / "partition" / "state.json").read_text()
        assert (Path(d) / "second" / "partition" / "state.json").read_text() == first


def test_unrecorded_file_fails_the_audit():
    from polycube_agent.environment.workspace import Workspace
    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / "r")
        ws.put("a.txt", "program", "test", data="x")
        (ws.root / "b.txt").write_text("written by hand")
        assert ws.audit() == ["b.txt: no record of where it came from"]


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    test_smoke_pipeline()
    test_a_later_run_reuses_an_earlier_partition()
    test_unrecorded_file_fails_the_audit()
    print("smoke ok")
