"""The voxel hole detector follows enclosed section regions one section at a time, so a recess does not swallow
the holes in its floor, and each listed hole is confirmed through or blind by a straight line along its axis."""
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polycube_agent.geometry.holes_voxel import confirm, decimals, find_holes   # noqa: E402
from polycube_agent.geometry.lattice import occupancy, read_stl, write_stl      # noqa: E402


def detect(grid):
    path = Path(tempfile.mkdtemp()) / "g.stl"
    write_stl(occupancy(np.asarray(grid, dtype=object)), path)
    tris = read_stl(path)
    candidates, grids, _, _, pitch, occ = find_holes(tris, float(np.ptp(tris.reshape(-1, 3), axis=0).max()) / 100)
    return confirm(candidates, occ, grids, pitch)[0]


def test_a_recess_and_the_two_holes_in_its_floor_are_three_records():
    grid = np.full((5, 5, 3), "#", dtype=object)
    grid[1:4, 1:4, 1:] = "."                       # a 3x3 recess open on top, two cells deep
    grid[1, 2, 0] = grid[3, 2, 0] = "Tz"           # two holes through its floor
    holes = sorted(detect(grid), key=lambda h: h["equivalent_diameter"])
    assert [h["kind"] for h in holes] == ["through", "through", "blind"]
    assert holes[2]["open_ends"] == ["+z"]         # the recess opens on top only: its floor stops the line
    assert holes[0]["equivalent_diameter"] < holes[2]["equivalent_diameter"] / 2


def test_a_blind_hole_is_blind_and_a_plain_block_has_none():
    grid = np.full((3, 3, 3), "#", dtype=object)
    assert detect(grid) == []
    grid = np.full((3, 3, 4), "#", dtype=object)
    grid[1, 1, 3] = "Tz"                           # a T on top of a cube: a blind hole open on top
    (hole,) = detect(grid)
    assert hole["kind"] == "blind" and hole["open_ends"] == ["+z"]


def test_printed_decimals_follow_the_size_of_the_part():
    assert decimals(100.0) == 1 and decimals(40.0) == 1
    assert decimals(0.15) == 3 and decimals(1.0) == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
