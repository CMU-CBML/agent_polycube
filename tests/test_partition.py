"""The partition tool's hole guard, on parts built from unit cubes so every answer is known.

    python -m pytest tests/test_partition.py      or      python tests/test_partition.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polycube_agent.geometry import partition as P  # noqa: E402
from polycube_agent.geometry.mesh import facts  # noqa: E402
from polycube_agent.geometry.topology import Material, betti, euler  # noqa: E402


def cubes_to_mesh(cells):
    """Closed surface of a union of unit cubes (faces between a filled and an empty cell)."""
    filled = set(cells)
    V, idx, F = [], {}, []

    def v(p):
        if p not in idx:
            idx[p] = len(V); V.append(p)
        return idx[p]

    quads = {(-1, 0, 0): [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)], (1, 0, 0): [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)],
             (0, -1, 0): [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], (0, 1, 0): [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)],
             (0, 0, -1): [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)], (0, 0, 1): [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]}
    for (x, y, z) in cells:
        for d, quad in quads.items():
            if (x + d[0], y + d[1], z + d[2]) in filled:
                continue
            q = [v((x + a, y + b, z + c)) for a, b, c in quad]
            F += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    return np.array(V, float), np.array(F, int)


# a 3x3 plate one cube thick with a square hole in the middle, and a cube standing on one corner
PLATE = [(x, y, 0) for x in range(3) for y in range(3) if (x, y) != (1, 1)] + [(0, 0, 1)]


def setup():
    V, F = cubes_to_mesh(PLATE)
    fx = facts(V, F)
    assert fx["closed_manifold"] and fx["genus"] == 1
    mat = Material(V, F, fx["genus"], cells=30)
    assert mat.reliable
    return V, F, mat, P.initial_state(V)


def test_betti_of_simple_shapes():
    ring = np.ones((3, 3, 1), bool); ring[1, 1, 0] = False
    assert betti(ring) == (1, 1, 0) and euler(ring) == 0
    void = np.ones((5, 5, 5), bool); void[2, 2, 2] = False
    assert betti(void) == (1, 0, 1)


def test_cut_off_the_standing_cube_is_allowed():
    V, F, mat, st = setup()
    r = P.cut(V, F, mat, st, "P1", "z", 1.0)          # the plate's top face: tunnels 1 -> 1 + 0
    assert r["ok"], r


def test_cut_along_the_hole_is_refused():
    V, F, mat, st = setup()
    r = P.cut(V, F, mat, st, "P1", "x", 1.0)          # the hole's wall: opens the loop, 1 -> 0 + 0
    assert not r["ok"] and "break a hole" in r["refused"], r


# ---- regressions for the partition stage ----

def test_f1_unreliable_topology_refuses_every_cut():
    # a 3x3x3 block with a square through hole, voxelised far too coarsely: the model loses the hole
    V, F = cubes_to_mesh([(x, y, z) for x in range(3) for y in range(3) for z in range(3) if (x, y) != (1, 1)])
    mat = Material(V, F, facts(V, F)["genus"], cells=2, max_cells=2)
    assert not mat.reliable
    st = P.initial_state(V)
    r = P.cut(V, F, mat, st, "P1", "z", 1.0)
    assert not r["ok"] and r["kind"] == "topology_unreliable" and r["checks"] == mat.checks
    assert st == P.initial_state(V)                         # the state handed in is untouched


def blind_pocket():
    # a 6x5x4 block with a blind pocket x 2..4, y 2..3, z 1..4 (open at +z), and a ledge x 3..6, z 0..2 on its
    # +y side, so that x=3 and z=2 are also real faces of the part
    cells = [(x, y, z) for x in range(6) for y in range(5) for z in range(4) if not (x in (2, 3) and y == 2 and z >= 1)]
    cells += [(x, 5, z) for x in range(3, 6) for z in range(2)]
    V, F = cubes_to_mesh(cells)
    mat = Material(V, F, facts(V, F)["genus"], cells=48, max_cells=48)
    assert mat.reliable
    return V, F, mat, P.initial_state(V)


def test_f2_blind_pocket_split_lengthwise_is_refused():
    V, F, mat, st = blind_pocket()
    r = P.cut(V, F, mat, st, "P1", "x", 3.0)                # through the pocket, along its depth
    assert not r["ok"] and r["kind"] == "hole", r


def test_f2_blind_pocket_crossed_is_refused():
    V, F, mat, st = blind_pocket()
    r = P.cut(V, F, mat, st, "P1", "z", 2.0)                # across the pocket
    assert not r["ok"] and r["kind"] == "hole", r


def test_f2_pocket_walls_are_allowed():
    V, F, mat, st = blind_pocket()
    assert P.cut(V, F, mat, st, "P1", "x", 2.0)["ok"]      # the pocket's walls: it stays whole on one side
    assert P.cut(V, F, mat, st, "P1", "x", 4.0)["ok"]


def test_f2_pocket_floor_is_refused_as_opening_a_tunnel():
    # cutting on the pocket's floor leaves the walls above with no floor: the upper side gains a tunnel
    # (0 -> 0 + 1), so the pocket no longer stays whole in one piece.  Whether this should count as breaking
    # the hole is a design question; this pins down what the guard does now.
    V, F, mat, st = blind_pocket()
    r = P.cut(V, F, mat, st, "P1", "z", 1.0)
    assert not r["ok"] and r["kind"] == "tunnel", r


def test_f3_same_solid_two_tessellations_same_decision():
    # one 10x10x20 solid box, once as a single tall box and once with a seam at z=10: no face at z=10 either way
    V1, F1 = cubes_to_mesh([(0, 0, 0)]); V1 = V1 * np.array([10, 10, 20])
    V2, F2 = cubes_to_mesh([(0, 0, 0), (0, 0, 1)]); V2 = V2 * 10
    out = []
    for V, F in ((V1, F1), (V2, F2)):
        mat = Material(V, F, 0, cells=20, max_cells=20)
        out.append(P.cut(V, F, mat, P.initial_state(V), "P1", "z", 10.0))
    assert [r["ok"] for r in out] == [False, False] and {r["kind"] for r in out} == {"no_face"}, out


def test_f3_material_inside_a_narrow_piece_is_not_a_gap():
    V, F = cubes_to_mesh([(0, 0, 0)]); V = V * 10
    mat = Material(V, F, 0, cells=20, max_cells=20)
    st = P.initial_state(V)
    st["pieces"][0]["box"][0] = [0, 1]                      # a piece that is a thin slice of the cube
    r = P.cut(V, F, mat, st, "P1", "z", 5.0)
    assert not r["ok"] and r["kind"] == "no_face", r


def test_f3_a_real_gap_is_still_a_gap():
    # two separate cubes with air between them: a plane in the air is kept where it was asked
    V, F = cubes_to_mesh([(0, 0, 0), (2, 0, 0)])
    mat = Material(V, F, 0, cells=30, max_cells=30)
    r = P.cut(V, F, mat, P.initial_state(V), "P1", "x", 1.5)
    assert r["ok"] and "gap" in r["snapped"], r


def test_f4_undo_three_times_reports_what_it_did():
    import json, tempfile
    from unittest.mock import patch
    from PIL import Image
    from polycube_agent.agents.base import ToolAgent
    from polycube_agent.environment.workspace import Workspace
    from polycube_agent.models.scripted import Scripted
    V, F = cubes_to_mesh([(x, 0, z) for z in range(4) for x in range(4 - z)])   # a staircase: faces at z=1,2,3
    mat = Material(V, F, 0, cells=20, max_cells=20)
    st, piece = P.initial_state(V), "P1"
    for at in (1, 2, 3):
        r = P.cut(V, F, mat, st, piece, "z", at)
        assert r["ok"], r
        st, piece = r["state"], r["replaced_by"][1]
    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / "r")
        ws._partition, ws._partition_pictures = (V, F, mat), 0
        ws.put("partition/state.json", "program", "test", data=json.dumps(st))
        agent = ToolAgent(Scripted([{"call": "undo_cut"}] * 4 + [{"say": "done"}]), ws, ["undo_cut"], {})
        with patch.object(P, "picture", return_value=Image.new("RGB", (8, 8))):
            agent.run("Undo.")
        results = [json.loads(l)["result"] for l in (ws.root / "trajectory.jsonl").read_text().splitlines()
                   if json.loads(l)["kind"] == "tool"]
        left = len(json.loads(ws.get("partition/state.json").read_text())["history"])
    # three real undos, each on a different state, each reported as done; the fourth has nothing to undo
    assert [r["ok"] for r in results] == [True, True, True, False] and left == 0, results


def test_f4_same_query_on_the_same_state_is_stopped_before_it_runs():
    import tempfile
    from polycube_agent.agents.base import ToolAgent
    from polycube_agent.environment.workspace import Workspace
    from polycube_agent.models.scripted import Scripted
    V, F = cubes_to_mesh(PLATE)
    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / "r")
        ws.put("part.obj", "input", "test", data="".join(f"v {a} {b} {c}\n" for a, b, c in V) +
               "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F))
        calls = [{"call": "facts", "args": {}}, {"call": "facts", "args": {}}, {"call": "facts", "args": {}}]
        agent = ToolAgent(Scripted(calls + [{"say": "done"}]), ws, ["facts"], {})
        out = agent.run("Facts.")
    # the third identical call is refused and not run (it is not counted)
    assert out.tool_counts == {"facts": 2}


# ---- regressions for the piece facts ----

def test_f9_facts_keep_small_and_tall_faces():
    """A face is never dropped for being small or for sitting a whole thickness away."""
    from polycube_agent.geometry.piece_facts import _faces
    plate_with_boss = [(x, y, 0) for x in range(10) for y in range(10)] + [(0, 0, 1)]
    bar_with_column = [(x, 0, 0) for x in range(3)] + [(0, 0, z) for z in range(1, 100)]
    for cells, levels in ((plate_with_boss, [1.0, 2.0]), (bar_with_column, [1.0, 100.0])):
        V, F = cubes_to_mesh(cells)
        faces = _faces(V, F, list(zip(V.min(0), V.max(0))), [], [], 0)
        assert sorted(f["level"] for f in faces if f["facing"] == "+z") == levels


def test_f11_one_face_per_patch_and_a_widening_hole_is_marked():
    """A level holding two separate patches is listed twice, and a patch inside a hole is marked.
    A large flat face is one patch however few triangles it is made of."""
    from polycube_agent.geometry.piece_facts import _faces
    # a 6x6 plate with two blind pits, one in each half, at the same depth
    cells = [(x, y, z) for x in range(6) for y in range(6) for z in range(2)]
    cells = [c for c in cells if not (c[2] == 1 and c[1] == 2 and c[0] in (1, 4))]
    V, F = cubes_to_mesh(cells)
    faces = _faces(V, F, list(zip(V.min(0), V.max(0))), [], [], 0.1)
    top = [f for f in faces if f["facing"] == "+z"]
    assert [f["main"] for f in top] == [True, False, False], top          # one top face, two pit floors
    assert top[0]["area"] == 34.0 and {f["level"] for f in top[1:]} == {1.0}
    assert top[1]["where"] != top[2]["where"]                             # each pit placed on its own


def test_f12_a_hole_opens_only_on_the_patch_it_passes_through():
    """Two patches at one level: the hole is listed on the patch it goes through, not on both (a corner
    patch of a top face must not be told it carries a hole 5 units away)."""
    from polycube_agent.geometry.piece_facts import _faces
    cells = [(x, y, z) for x in range(6) for y in range(6) for z in range(2)]
    gone = {(1, 2, 1), (2, 2, 1), (1, 2, 0), (4, 2, 1)}       # pit A with a hole through its far end; pit B
    cells = [c for c in cells if c not in gone]
    V, F = cubes_to_mesh(cells)
    hole = {"id": "H1", "axis": "z", "centre": {"x": 1.5, "y": 2.5, "z": 0.5},
            "extent_along_axis": [0.0, 1.0], "equivalent_diameter": 1.0, "open_ends": ["-z", "+z"]}
    faces = _faces(V, F, list(zip(V.min(0), V.max(0))), [hole], ["H1"], 0.1)
    floors = {f["where"]["x"][0]: f for f in faces if f["facing"] == "+z" and f["level"] == 1.0}
    assert sorted(floors) == [2.0, 4.0], floors
    assert floors[2.0]["holes_open"] == ["H1"], floors[2.0]        # the pit the hole opens into
    assert floors[4.0]["holes_open"] == [], floors[4.0]            # same level, 2.5 units away


def test_f13_hole_openings_do_not_move_when_the_same_face_is_retessellated():
    """A flat ring round a hole reports that hole however coarsely it is cut up: measured from
    the triangles' centroids, a coarse ring missed a rim that the same surface, cut finer, found."""
    from polycube_agent.geometry.piece_facts import _faces
    hole = {"id": "H1", "axis": "z", "centre": {"x": 0.0, "y": 0.0, "z": 0.5},
            "extent_along_axis": [0.0, 1.0], "equivalent_diameter": 1.0, "open_ends": ["+z"]}
    seen = []
    for k in (1, 2, 16):                                   # the same annulus, each span cut into k
        lines = np.unique(np.concatenate([np.linspace(a, b, k + 1)
                                          for a, b in ((-10, -.5), (-.5, .5), (.5, 10))]))
        V, F = [], []
        for i in range(len(lines) - 1):
            for j in range(len(lines) - 1):
                if abs(lines[i]) < .5 + 1e-9 and abs(lines[i + 1]) < .5 + 1e-9 \
                        and abs(lines[j]) < .5 + 1e-9 and abs(lines[j + 1]) < .5 + 1e-9:
                    continue                               # the hole: a 1x1 gap at the centre
                b = len(V)
                V += [(lines[i], lines[j], 1.), (lines[i + 1], lines[j], 1.),
                      (lines[i + 1], lines[j + 1], 1.), (lines[i], lines[j + 1], 1.)]
                F += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
        faces = _faces(np.array(V, float), np.array(F, int),
                       [(-10., 10.), (-10., 10.), (0., 1.)], [hole], ["H1"], 0.1)
        top = [f for f in faces if f["facing"] == "+z"]
        seen.append((len(F), len(top), [f["holes_open"] for f in top]))
    assert [(n, h) for _, n, h in seen] == [(1, [["H1"]])] * 3, seen
    assert [t for t, _, _ in seen] == [16, 64, 4096], seen      # genuinely different tessellations


def test_f14_a_face_on_the_cut_belongs_to_the_piece_its_material_is_in():
    """A cut landing on a surface must give that surface to one side only (given to both, a base plate's top face
    became the towers' own main face, and one tower gained a pocket 99.7% of its thickness deep).  The
    offset makes the cut fall between three-decimal levels, as a measured cut does."""
    from polycube_agent.geometry.piece_facts import _faces
    cells = [(x, y, 0) for x in range(4) for y in range(4)] + [(x, y, 1) for x in (1, 2) for y in (1, 2)]
    V, F = cubes_to_mesh(cells)
    V = V + 0.00046                                        # the cut is not on a round number
    cut = 1.0 + 0.00046
    lo, hi = V.min(0), V.max(0)
    low = _faces(V, F, [(lo[0], hi[0]), (lo[1], hi[1]), (lo[2], cut)], [], [], 0.1)
    high = _faces(V, F, [(lo[0], hi[0]), (lo[1], hi[1]), (cut, hi[2])], [], [], 0.1)
    on_cut = [f for f in low if f["facing"] == "+z" and abs(f["level"] - cut) < 1e-3]
    assert len(on_cut) == 1 and on_cut[0]["main"], low     # the plate's top: material below, so it is the plate's
    assert not [f for f in high if f["facing"][1] == "z" and abs(f["level"] - cut) < 1e-3], high
    assert [f["level"] for f in high if f["facing"] == "+z"] == [2.0], high


def test_f15_check_height_on_a_huge_part_samples_coarser_instead_of_running_out_of_memory():
    # a part 10000 long: a fixed 0.2 pitch would ask for 50000^3 samples
    from polycube_agent.geometry.heights import check_height
    L = 5000.0
    V = np.array([[L, 0, 0], [-L, 0, 0], [0, L, 0], [0, -L, 0], [0, 0, L], [0, 0, -L]])
    F = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    r = check_height(V, F, "z", {"x": [-500, 500], "y": [-500, 500]})
    assert r["fallback"]["levels"] and "sampled at 0.2 " not in r["fallback"]["why"]


if __name__ == "__main__":
    test_betti_of_simple_shapes()
    test_cut_off_the_standing_cube_is_allowed()
    test_cut_along_the_hole_is_refused()
    for name, fn in list(globals().items()):
        if name.startswith("test_f"):
            fn()
            print("  ", name, "ok")
    print("partition ok")
