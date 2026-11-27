"""Two routes, CAD and organic: the route check, cut refusals, and the task texts each route renders.
Run directly; no model server needed.
"""
import copy
import json
import re
import runpy
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polycube_agent.environment.workspace import Workspace                    # noqa: E402
from polycube_agent.geometry import partition as P                            # noqa: E402
from polycube_agent.geometry.mesh import facts                                # noqa: E402
from polycube_agent.geometry.topology import Material                         # noqa: E402
from polycube_agent.models.scripted import Scripted                           # noqa: E402
from polycube_agent.pipeline.stages import axis_plane_share, route_check, run_pipeline   # noqa: E402
from polycube_agent.tools.registry import load                                # noqa: E402

cubes_to_mesh = runpy.run_path(str(ROOT / "tests/test_partition.py"))["cubes_to_mesh"]
PROMPTS = ROOT / "polycube_agent/prompts"
# a body resting on two legs (no flat face at mid height of the legs)
LEGGED = [(0, 0, 0), (0, 1, 0), (2, 0, 0), (2, 1, 0), (0, 2, 0), (1, 2, 0), (2, 2, 0)]


def mesh(cells, turn_deg=0.0, scale=1.0):
    V, F = cubes_to_mesh(cells)
    V = np.asarray(V, float)
    if turn_deg:                                  # tilt about z: no face stays perpendicular to x or y
        t = np.radians(turn_deg)
        R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
        V = V @ R.T
    return V * scale, np.asarray(F)


def material(V, F):
    return Material(V, F, facts(V, F)["genus"], cells=80, max_cells=120)


def test_route_check_reads_the_surface_and_only_warns():
    V, F = mesh(LEGGED)
    assert axis_plane_share(V, F) == 1.0
    Vt, Ft = mesh(LEGGED, turn_deg=20)
    t = np.radians(20)                            # and tilt about x too, so no face stays axis-aligned
    Vt = Vt @ np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]).T
    assert axis_plane_share(Vt, Ft) == 0.0
    assert route_check("cad", 1.0)["warning"] is None
    assert route_check("organic", 0.0)["warning"] is None
    assert "looks cad" in route_check("organic", 0.8)["warning"]
    assert "looks organic" in route_check("cad", 0.001)["warning"]
    assert route_check("organic", 0.08)["looks"] == "ambiguous"          # chair1 sits here (8.2%)


def test_a_cut_with_no_flat_face_near_is_refused_with_the_faces_there():
    V, F = mesh(LEGGED)
    mat = material(V, F)
    r = P.cut(V, F, mat, P.initial_state(V), "P1", "y", 1.0)
    assert r["kind"] == "no_face" and set(r) == {"ok", "kind", "error", "faces_in_this_piece"}, r
    assert r["error"].startswith("no flat face perpendicular to y inside P1 within "), r["error"]


def test_the_snapping_distance_follows_the_size_of_the_part():
    """The snapping tolerance is 3% of the part: on a part 0.03 across a face 0.009 away is too far."""
    V, F = mesh(LEGGED, scale=0.01)              # 0.03 across; the face at y=0.02
    mat = material(V, F)
    r = P.cut(V, F, mat, P.initial_state(V), "P1", "y", 0.011)
    assert r["ok"] is False and r["kind"] == "no_face", r


def sections(text):
    parts = re.split(r"(?m)^(?=## )", text)
    return {p.splitlines()[0]: p for p in parts if p.startswith("## ")}


class Spy(Scripted):
    def __init__(self, turns):
        super().__init__(turns)
        self.requests = []

    def reply(self, messages, tools, max_tokens):
        self.requests.append((copy.deepcopy(messages), copy.deepcopy(tools)))
        return super().reply(messages, tools, max_tokens)


def test_the_cad_route_records_its_check_and_keeps_its_picture():
    cfg = json.loads((ROOT / "config/cad.json").read_text())
    cfg["stages"]["detect_holes"]["cells"] = 40
    selection = "<final_grid>attempt1</final_grid>"
    model = Spy([{"say": "No cut required."},
                 {"call": "create_grid", "args": {"name": "attempt1", "size": [1, 1, 1], "fill": "Tz", "operations": []}},
                 {"call": "build", "args": {"name": "attempt1"}}, {"say": selection}])
    with tempfile.TemporaryDirectory() as d, patch(
            "polycube_agent.tools._partition_state.Material",
            side_effect=lambda V, F, g: Material(V, F, g, cells=40, max_cells=60)):
        ws = Workspace(Path(d) / "run")
        results = run_pipeline(ws, cfg, {"part": ROOT / "tests/data/ring.obj", "model": model})
        assert results[-1]["result"] == "PASS", results
        check = json.loads(ws.get("route_check.json").read_text())
        assert check["declared"] == "cad" and check["warning"] is None
        partition_tools = {t["function"]["name"]: t["function"]["description"] for t in model.requests[0][1]}
        assert partition_tools["cut"] == load("cut").doc                                   # word for word as before
        from PIL import Image
        assert Image.open(ws.get("builds/attempt1/comparison.png")).size[0] == 3 * 340     # six views, three columns


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(name, "ok")
