"""The zoom tool: a closer look at a box of a built candidate, bounded so it stays a check on the grid."""
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polycube_agent.environment.workspace import Workspace           # noqa: E402
from polycube_agent.geometry.compare import box_caps, clip_to_box      # noqa: E402
from polycube_agent.tools.build.tool import run as build              # noqa: E402
from polycube_agent.tools.create_grid.tool import run as create       # noqa: E402
from polycube_agent.tools.registry import load                        # noqa: E402

MESH = ROOT / "tests/data/ring.obj"
zoom = load("zoom").run


def unit_cube():
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.array([[v[q[0]], v[q[1]], v[q[2]]] for q in quads] + [[v[q[0]], v[q[2]], v[q[3]]] for q in quads])


def area(tris):
    return 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1).sum()


def test_clipping_keeps_only_what_is_in_the_box_and_caps_only_real_cuts():
    cube = unit_cube()
    lo, hi = np.array([0.0, 0.0, 0.0]), np.array([0.5, 1.0, 1.0])     # the left half of the cube
    tris, _ = clip_to_box(cube, [(0, 0, 0)] * len(cube), lo, hi)
    assert abs(area(tris) - 3.0) < 1e-9                                # the x=0 face and half of each of four sides
    caps = box_caps(cube, lo, hi, cube.reshape(-1, 3).min(0), cube.reshape(-1, 3).max(0))
    assert abs(area(caps) - 1.0) < 0.05                                # one cap, at x=0.5, the only cut
    assert np.allclose(caps[..., 0], 0.5)


def test_zoom_needs_a_build_a_big_enough_box_and_has_three_calls():
    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / "run")
        ws.put("part.obj", "input", "test", copy_from=MESH)
        assert create(ws, name="a", size=[4, 4, 4], fill="#", operations=[]).data["format_valid"]
        assert not zoom(ws, grid="a", min=[0, 0, 0], max=[3, 3, 3]).data["ok"]          # not built yet
        assert build(ws, name="a").data["ok"]
        small = zoom(ws, grid="a", min=[0, 0, 0], max=[1, 3, 3]).data
        assert not small["ok"] and "at least" in small["error"]
        assert not zoom(ws, grid="a", min=[0, 0, 0], max=[4, 3, 3]).data["ok"]          # outside the grid
        for left in (2, 1, 0):
            out = zoom(ws, grid="a", min=[0, 0, 0], max=[2, 2, 2])
            assert out.data["ok"] and out.data["zooms_left"] == left and ws.get(out.images[0]).exists()
        assert "used" in zoom(ws, grid="a", min=[0, 0, 0], max=[2, 2, 2]).data["error"]
        assert not ws.audit()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
