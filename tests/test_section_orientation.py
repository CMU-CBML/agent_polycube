"""Every cross-section is drawn the way the matching view camera shows the part: world up stays up in x and z
sections.  With +y (up) to the right, a side profile is turned a quarter turn and front and up are misread.  Run
directly; no model server."""
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polycube_agent.geometry.lattice import SUB, read_stl, write_stl      # noqa: E402
from polycube_agent.geometry.section import PLANE_AXES, section_one, section_panels   # noqa: E402
from polycube_agent.geometry.views import SIDES, camera                    # noqa: E402


def l_shape():
    """A tall column at the low-z end (4 cells high) and a foot along the bottom toward +z (3 cells long)."""
    cells = np.zeros((1, 4, 3), bool)
    cells[0, :, 0] = True
    cells[0, 0, :] = True
    occ = cells.repeat(SUB, 0).repeat(SUB, 1).repeat(SUB, 2)
    with tempfile.TemporaryDirectory() as d:
        write_stl(occ, Path(d) / "l.stl")
        return read_stl(Path(d) / "l.stl")


def test_each_section_matches_its_view_camera():
    views = {0: SIDES["-x"], 1: SIDES["-y"], 2: SIDES["+z"]}
    for axis, (title, fwd, up) in views.items():
        r, u, _ = camera(fwd, up)
        right = int(np.argmax(np.abs(r))); upward = int(np.argmax(np.abs(u)))
        assert PLANE_AXES[axis] == (right, upward) and r[right] > 0 and u[upward] > 0, (axis, title)


def test_an_x_section_keeps_world_up_up():
    tris = l_shape()
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    occ, u, v, step, info = section_one(tris, lo, hi, 0, float((lo[0] + hi[0]) / 2), 64)
    assert (info["image_right"], info["image_up"]) == ("+z", "+y")
    # occ[i, j]: i runs to the right (+z), j upward (+y)
    top, bottom, left, right = -1, 0, 0, -1
    assert occ[left, top] and not occ[right, top], "the column must stand at the left (low z) and reach the top"
    assert occ[right, bottom], "the foot must run along the bottom toward +z"
    panels, infos = section_panels(tris.reshape(-1, 3), np.arange(len(tris) * 3).reshape(-1, 3), "x", frac=[0.5])
    assert len(panels) == 1 and infos[0]["image_up"] == "+y"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
