"""The STL written cell by cell (geometry/lattice.cell_faces): a through-hole cell is four hexahedra, and a cube
its opening runs into is split the same way, cube after cube along that axis, until air."""
import collections
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polycube_agent.geometry.lattice import (cell_faces, hex_cells, occupancy, read_stl, voxelise_polycube,  # noqa: E402
                                             write_cell_stl, write_vtk)


def column(tokens):
    """A 1x1xN grid along z, bottom first."""
    return np.array(tokens, dtype=object).reshape(1, 1, -1)


def faces_on_plane(quads, z, normal_z):
    return [q for q, n in quads if all(abs(p[2] - z) < 1e-9 for p in q) and n[2] == normal_z]


def written(grid):
    path = Path(tempfile.mkdtemp()) / "g.stl"
    conflicts = write_cell_stl(grid, path)
    return read_stl(path), conflicts


def test_a_cube_under_an_opening_carries_the_pattern_down_to_air():
    grid = column(["#", "#", "Tz"])                           # two cubes, then a through-hole cell on top
    quads, conflicts = cell_faces(grid)
    assert not conflicts
    assert len(faces_on_plane(quads, 3, 1)) == 4              # the opening onto air: four trapezoids
    assert len(faces_on_plane(quads, 2, 1)) == 1              # the bottom of the passage: the opening square
    assert len(faces_on_plane(quads, 0, -1)) == 5             # where the run of cubes meets air: four trapezoids + column
    sides = [q for q, n in quads if n[0] == 1 and all(abs(p[0] - 1) < 1e-9 for p in q)]   # outer side: one quad a cell
    assert len(sides) == 3


def test_a_plain_cube_face_is_one_quad_and_the_surface_closes():
    grid = np.full((2, 1, 1), "#", dtype=object)
    grid[1, 0, 0] = "Tz"                                      # the cube beside a THC is not split
    quads, conflicts = cell_faces(grid)
    assert not conflicts and len(faces_on_plane(quads, 0, -1)) == 5   # cube 1 + THC 4
    tris, _ = written(grid)
    occ, _, _ = voxelise_polycube(tris)
    assert np.array_equal(occ, occupancy(grid))
    V, inv = np.unique(tris.reshape(-1, 3).round(6), axis=0, return_inverse=True)
    F = inv.reshape(-1, 3)
    edges = collections.Counter(tuple(sorted(e)) for t in F for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])))
    assert set(edges.values()) == {2}                         # closed, no T-junctions
    volume = np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() / 6
    assert abs(volume - 1.75) < 1e-9                          # outward: a cube and a THC (3/4 of a cell)


def test_a_run_that_ends_in_a_through_hole_of_another_axis_is_reported():
    grid = column(["Tx", "#", "Tz"])
    _, conflicts = cell_faces(grid)
    assert conflicts and conflicts[0]["token"] == "Tx"
    assert not cell_faces(column(["Tz", "#", "Tz"]))[1]       # the same axis on both ends is fine


def test_the_vtk_has_one_four_and_five_hexahedra_and_they_share_their_faces():
    grid = column(["#", "#", "Tz", "#"])                      # the top cube is beside nothing: whole
    grid = np.concatenate([grid, np.full((1, 1, 4), "#", dtype=object)], axis=0)   # a plain column beside it
    points, hexes, kinds = hex_cells(grid)
    count = collections.Counter(k for _, k in kinds)
    assert count == {"cube": 4, "thc": 4, "run": 12, "run_column": 3}   # the top cube is also run into by the THC
    faces = collections.Counter(tuple(sorted(np.asarray(h)[list(f)])) for h in hexes
                                for f in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)))
    assert max(faces.values()) == 2
    outer = sum(1 for v in faces.values() if v == 1)
    assert outer == len(cell_faces(grid)[0])                  # what is not shared is exactly the STL's surface
    h = points[np.asarray(hexes)]
    assert (np.einsum("ij,ij->i", np.cross(h[:, 1] - h[:, 0], h[:, 3] - h[:, 0]), h[:, 4] - h[:, 0]) > 0).all()
    path = Path(tempfile.mkdtemp()) / "g.vtk"
    write_vtk(grid, path)
    text = path.read_text()
    assert f"CELLS {len(hexes)} {9 * len(hexes)}" in text and text.count("\n12\n") >= 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
