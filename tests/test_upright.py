"""Turning a part upright: the program draws candidate turns and applies the one the model picks.  Run directly;
the model is scripted, no server."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polycube_agent.environment.workspace import Workspace          # noqa: E402
from polycube_agent.geometry.mesh import facts, load_obj             # noqa: E402
from polycube_agent.geometry.upright import (candidate_sheet, read_choice, tilt_sheet, tilt_to_up, tilt_ups,   # noqa: E402
                                             turn_y, turned_obj)
from polycube_agent.models.scripted import Scripted                  # noqa: E402
from polycube_agent.pipeline.stages import STAGES                    # noqa: E402

MESH = ROOT / "tests/data/ring.obj"
CFG = json.loads((ROOT / "config/organic.json").read_text())["stages"]["upright"]


def workspace(d):
    ws = Workspace(Path(d) / "run")
    ws.put("part.obj", "input", "test", copy_from=MESH)
    return ws


def test_a_turn_keeps_the_faces_and_the_shape():
    V, F = load_obj(MESH)
    W = turn_y(V, 90)
    mid = (V.max(0) + V.min(0)) / 2
    assert np.allclose(W[:, 1], V[:, 1])
    assert np.allclose(W[:, 0] - mid[0], V[:, 2] - mid[2]) and np.allclose(W[:, 2] - mid[2], -(V[:, 0] - mid[0]))
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "t.obj"
        out.write_text(turned_obj(MESH.read_text(), turn_y(V, 37)))
        V2, F2 = load_obj(out)
        assert (F2 == F).all() and facts(V2, F2)["genus"] == facts(V, F)["genus"]


def test_the_sheet_has_one_numbered_tile_pair_per_angle_and_fits_unshrunk():
    V, F = load_obj(MESH)
    assert candidate_sheet(V, F, list(range(0, 90, 10)), size=120).size == (3 * 120, 3 * (2 * 120 + 30))
    img = candidate_sheet(V, F, CFG["angles"])
    assert len(CFG["angles"]) == 6 and max(img.size) <= 1344


def test_a_choice_is_one_number_in_range():
    assert read_choice("square here <candidate>6</candidate>", 9) == 6
    # replies that each name one candidate, though not in the exact format
    assert read_choice("<candidate>N</candidate> ... <candidate>4</candidate>\n\n<candidate>4</candidate>", 9) == 4
    assert read_choice("<candidate1</candidate>\n\nWait, format. Use <candidate>1</candidate>.", 9) == 1
    assert read_choice("<candidate4</candidate>", 9) == 4
    for bad in ("<candidate>0</candidate>", "<candidate>10</candidate>", "no tag", "<candidate>1</candidate><candidate>2</candidate>"):
        try:
            read_choice(bad, 9)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_the_stage_applies_the_pick_and_keeps_the_original():
    with tempfile.TemporaryDirectory() as d:
        ws = workspace(d)
        out = STAGES["upright"](ws, CFG, {"model": Scripted([{"say": "the body faces the camera <candidate>6</candidate>"}])})
        assert out == {"status": "done", "candidate": 6, "turned_about_y_degrees": 75}
        V0, F0 = load_obj(ws.get("upright/original.obj"))
        V1, F1 = load_obj(ws.get("part.obj"))
        assert np.allclose(V0, load_obj(MESH)[0]) and (F1 == F0).all()
        assert np.allclose(V1, turn_y(V0, 75), atol=1e-5)
        assert ws.manifest["part.obj"]["source"] == "program" and ws.manifest["part.obj"]["turned_about_y_degrees"] == 75
        assert json.loads(ws.get("upright/rotation.json").read_text())["turned_about_y_degrees"] == 75
        assert "upright/candidates.png" in ws.manifest and not ws.audit()


def test_a_part_already_square_keeps_its_mesh_file():
    with tempfile.TemporaryDirectory() as d:
        ws = workspace(d)
        record = dict(ws.manifest["part.obj"])
        out = STAGES["upright"](ws, CFG, {"model": Scripted([{"say": "already square <candidate>1</candidate>"}])})
        assert out == {"status": "done", "candidate": 1, "turned_about_y_degrees": 0}
        assert ws.manifest["part.obj"] == record and ws.get("part.obj").read_bytes() == MESH.read_bytes()
        assert json.loads(ws.get("upright/rotation.json").read_text())["turned_about_y_degrees"] == 0


def test_the_main_task_says_candidate_1_is_the_part_as_given():
    from polycube_agent.prompts.render import HERE
    assert "Candidate 1 is the shape exactly as given" in (HERE / "upright.md").read_text()


def test_18_up_directions_axes_then_diagonals_and_each_tilt_takes_its_direction_up():
    ups = tilt_ups()
    assert len(ups) == 18 and np.allclose(ups[0], [0, 1, 0]) and len({tuple(np.round(u, 6)) for u in ups}) == 18
    assert all(np.count_nonzero(np.round(u, 6)) == 1 for u in ups[:6]) and all(np.count_nonzero(np.round(u, 6)) == 2 for u in ups[6:])
    for d in ups:
        R = tilt_to_up(d)
        assert np.allclose(R @ d, [0, 1, 0]) and np.isclose(np.linalg.det(R), 1) and np.allclose(R @ R.T, np.eye(3))
    V, F = load_obj(MESH)
    assert max(tilt_sheet(V, F, ups).size) <= 1500              # 6 rows of two level views; shrunk at most 10%


ORIENT = json.loads((ROOT / "config/organic.json").read_text())["stages"]


def test_direction_then_squaring_are_two_stages_each_with_its_own_record():
    diag = np.array([-1.0, 1.0, 0.0]) / np.sqrt(2)                   # elephant: up leant between -x and +y
    k = next(i for i, u in enumerate(tilt_ups(), 1) if np.allclose(u, diag))
    model = Scripted([{"say": f"stands on four legs <candidate>{k}</candidate>"}, {"say": "square <candidate>3</candidate>"}])
    with tempfile.TemporaryDirectory() as d:
        ws = workspace(d)
        a = STAGES["orient_up"](ws, ORIENT["orient_up"], {"model": model})
        assert a == {"status": "done", "candidate": k, "up_was": diag.round(4).tolist()}
        V0, F0 = load_obj(ws.get("orient/original.obj")); mid0 = (V0.max(0) + V0.min(0)) / 2
        V1, _ = load_obj(ws.get("part.obj"))
        assert np.allclose(V1, (V0 - mid0) @ tilt_to_up(diag).T + mid0, atol=1e-5)
        b = STAGES["upright"](ws, ORIENT["upright"], {"model": model})
        assert b == {"status": "done", "candidate": 3, "turned_about_y_degrees": 30}
        Vs, _ = load_obj(ws.get("upright/original.obj"))
        assert np.allclose(Vs, V1, atol=1e-6) and ws.manifest["upright/original.obj"]["by"] == "pipeline.orient_up"
        V2, F2 = load_obj(ws.get("part.obj"))
        assert (F2 == F0).all() and np.allclose(V2, turn_y(V1, 30), atol=1e-5)
        assert json.loads(ws.get("orient/rotation.json").read_text())["candidate"] == k
        assert json.loads(ws.get("upright/rotation.json").read_text())["turned_about_y_degrees"] == 30
        assert ws.get("orient/original.obj").read_bytes() == MESH.read_bytes() and not ws.audit()


def test_as_given_and_square_keeps_the_mesh_file_through_both_stages():
    model = Scripted([{"say": "<candidate>1</candidate>"}, {"say": "<candidate>1</candidate>"}])
    with tempfile.TemporaryDirectory() as d:
        ws = workspace(d)
        record = dict(ws.manifest["part.obj"])
        assert STAGES["orient_up"](ws, ORIENT["orient_up"], {"model": model})["candidate"] == 1
        assert STAGES["upright"](ws, ORIENT["upright"], {"model": model})["turned_about_y_degrees"] == 0
        assert ws.manifest["part.obj"] == record and ws.get("part.obj").read_bytes() == MESH.read_bytes()
        assert ws.manifest["upright/original.obj"]["source"] == "input"


def test_a_bad_direction_pick_leaves_the_part_alone():
    with tempfile.TemporaryDirectory() as d:
        ws = workspace(d)
        before = ws.get("part.obj").read_bytes()
        out = STAGES["orient_up"](ws, ORIENT["orient_up"], {"model": Scripted([{"say": "cannot tell"}])})
        assert out["status"] == "invalid_choice" and ws.get("part.obj").read_bytes() == before


def test_the_tilt_tasks_default_to_as_given():
    from polycube_agent.prompts.render import HERE
    t = (HERE / "orient_up.md").read_text()
    assert "Keep candidate 1 unless another candidate clearly stands more upright" in t and "18 numbered ways" in t
    assert "mirror-symmetric" in t


def test_a_bad_pick_leaves_the_part_alone():
    with tempfile.TemporaryDirectory() as d:
        ws = workspace(d)
        before = ws.get("part.obj").read_text()
        out = STAGES["upright"](ws, CFG, {"model": Scripted([{"say": "cannot tell"}])})
        assert out["status"] == "invalid_choice" and ws.get("part.obj").read_text() == before


def test_the_v7_route_runs_end_to_end_with_a_tilt_then_a_turn():
    from polycube_agent.pipeline.stages import run_pipeline
    cfg = json.loads((ROOT / "config/organic.json").read_text())
    model = Scripted([{"say": "up <candidate>3</candidate>"}, {"say": "square <candidate>3</candidate>"},
                      {"call": "views"}, {"say": "<parts>\nhandle x1\n</parts>"},
                      {"call": "create_grid", "args": {"name": "a", "size": [1, 1, 1], "fill": "Tz", "operations": []}},
                      {"call": "build", "args": {"name": "a"}}, {"say": "<final_grid>a</final_grid>"}])
    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / "run")
        results = run_pipeline(ws, cfg, {"part": MESH, "model": model})
        assert [r["stage"] for r in results] == cfg["pipeline"] and results[-1]["result"] == "PASS", results
        assert results[1]["candidate"] == 3 and results[2]["turned_about_y_degrees"] == 30
        # the turn starts from the part as the tilt left it, and says so
        assert ws.manifest["upright/original.obj"]["by"] == "pipeline.orient_up"
        assert ws.manifest["part.obj"]["turned_about_y_degrees"] == 30
        assert "The goal is not to look like the source." in ws.get("gridder/task.md").read_text()
        assert ws.audit() == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
