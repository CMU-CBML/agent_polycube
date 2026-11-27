"""A point-only contact passes the genus, component, cavity and pinch-edge counts; build must report it and
verify must refuse it.  Run directly; no model server.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polycube_agent.environment.workspace import Workspace          # noqa: E402
from polycube_agent.geometry.lattice import occupancy, topology      # noqa: E402
from polycube_agent.pipeline.verification import verify              # noqa: E402
from polycube_agent.tools.build.tool import run as build             # noqa: E402

CUBE = """v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 0 0 1
v 1 0 1
v 1 1 1
v 0 1 1
f 1 3 2
f 1 4 3
f 5 6 7
f 5 7 8
f 1 2 6
f 1 6 5
f 2 3 7
f 2 7 6
f 3 4 8
f 3 8 7
f 4 1 5
f 4 5 8
"""


def text_of(g):
    nx, ny, nz = g.shape
    rows = [f"# grid x={nx} y={ny} z={nz}"]
    for y in range(ny - 1, -1, -1):
        rows.append(f"layer y={y}")
        rows += [" ".join(g[x, y, z] for x in range(nx)) for z in range(nz)]
    return "\n".join(rows) + "\n"


def point_fixture():
    g = np.full((3, 3, 3), "#", dtype=object)
    for p in ((0, 0, 0), (1, 1, 1), (2, 1, 1)):
        g[p] = "."
    return g


def workspace(d, grid):
    ws = Workspace(Path(d) / "run")
    (Path(d) / "cube.obj").write_text(CUBE)
    ws.put("part.obj", "input", "test", copy_from=Path(d) / "cube.obj")
    ws.put("grids/g.txt", "program", "test", data=text_of(grid))
    return ws


def test_the_fixture_passes_every_count_the_old_verify_used():
    topo = topology(occupancy(point_fixture()))
    assert (topo["genus"], topo["components"], topo["cavities"], topo["pinch_edges"]) == (0, 1, 0, 0), topo


def test_build_reports_the_point_contact_and_verify_refuses_it():
    with tempfile.TemporaryDirectory() as d:
        ws = workspace(d, point_fixture())
        out = build(ws, "g")
        assert out.data["ok"] and out.data["genus_matches"] and out.data["edge_only_contacts"] == 0, out.data
        assert out.data["point_only_contacts"] == 1, out.data
        report = verify(ws, "<final_grid>g</final_grid>")
        assert report["result"] == "FAIL", report
        assert report["boundary_manifold"]["valid"] is False
        assert any("point-only" in r for r in report["reasons"]), report["reasons"]


def test_a_plain_block_still_passes():
    with tempfile.TemporaryDirectory() as d:
        ws = workspace(d, np.full((3, 3, 3), "#", dtype=object))
        assert build(ws, "g").data["point_only_contacts"] == 0
        report = verify(ws, "<final_grid>g</final_grid>")
        assert report["result"] == "PASS", report
        assert report["boundary_manifold"]["valid"] is True


def edge_fixture():
    g = np.full((2, 2, 2), "#", dtype=object)
    g[0, 1, 1] = g[1, 0, 1] = "."
    return np.pad(g, 1, constant_values=".")


def test_build_says_where_the_edge_and_point_contacts_are():
    with tempfile.TemporaryDirectory() as d:
        ws = workspace(d, edge_fixture())
        out = build(ws, "g").data
        assert out["edge_only_contacts"] == 4                                  # one cell edge, 4 finer segments
        assert out["edge_only_contacts_at"] == [{"solid_cells": [[1, 1, 2], [2, 2, 2]], "along": "z"}], out
        assert "point_only_contacts_at" not in out
    with tempfile.TemporaryDirectory() as d:
        ws = workspace(d, point_fixture())
        out = build(ws, "g").data
        assert out["point_only_contacts_at"] and "edge_only_contacts_at" not in out, out
        assert all(len(p["solid_cells"]) >= 2 for p in out["point_only_contacts_at"])


def test_nothing_is_added_when_there_is_no_such_contact():
    with tempfile.TemporaryDirectory() as d:
        ws = workspace(d, np.full((3, 3, 3), "#", dtype=object))
        out = build(ws, "g").data
        assert not any(k.endswith("_at") or k == "contacts_at_note" for k in out), sorted(out)


def test_armadillo_dino3_gets_the_places_of_its_edge_contacts():
    """A grid a model chose for an organic shape, taking its edge contacts for ordinary concave corners."""
    from polycube_agent.tools.build.tool import solid_contacts
    out = solid_contacts((ROOT / "tests/data/armadillo_dino3.txt").read_text())
    places = out["edge_only_contacts_at"]
    assert places and all(len(p["solid_cells"]) == 2 for p in places), places
    for p in places:                          # two solid cells diagonal across one edge: differ in exactly 2 axes
        a, b = p["solid_cells"]
        assert sum(x != y for x, y in zip(a, b)) == 2 and "xyz"["xyz".index(p["along"])] == p["along"]
        assert a["xyz".index(p["along"])] == b["xyz".index(p["along"])]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(name, "ok")
