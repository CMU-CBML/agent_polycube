"""Named boxes and the contacts build reports between differently named parts.  The insect grids are the real
coordinate requests of an organic run; the part names are the ones its gridder gave each box in its own
analysis.  Run directly; no model server.
"""
import copy
import json

import numpy as np
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polycube_agent.environment.workspace import Workspace          # noqa: E402
from polycube_agent.tools.build.tool import run as build             # noqa: E402
from polycube_agent.tools.create_grid.tool import run as create      # noqa: E402
from polycube_agent.tools.edit_grid.tool import run as edit          # noqa: E402
from polycube_agent.tools.registry import load                       # noqa: E402

ON = {"part_labels": True}
BUILD = {"views": "all_axes", "part_contacts": True}


def ops(rows):
    out = []
    for lo, hi, value, *rest in rows:
        op = {"min": lo, "max": hi, "value": value}
        for extra in rest:
            op.update(extra)
        out.append(op)
    return out


L_ANT, R_ANT = {"part": "left antenna"}, {"part": "right antenna"}
L_FORE, R_FORE = {"part": "left foreleg"}, {"part": "right foreleg"}
ANT1 = ops([([2, 4, 1], [4, 11, 3], "#"), ([2, 1, 2], [4, 3, 3], "#"),
            ([1, 7, 0], [1, 7, 1], "#", L_ANT), ([1, 8, 0], [1, 9, 0], "#", L_ANT),
            ([5, 7, 0], [5, 7, 1], "#", R_ANT), ([5, 8, 0], [5, 9, 0], "#", R_ANT),
            ([0, 5, 1], [1, 5, 1], "#", L_FORE), ([5, 5, 1], [6, 5, 1], "#", R_FORE),
            ([1, 4, 3], [1, 4, 3], "#", {"part": "left midleg"}), ([5, 4, 3], [5, 4, 3], "#", {"part": "right midleg"}),
            ([1, 0, 3], [1, 1, 3], "#", {"part": "left hindleg"}), ([1, 0, 2], [1, 0, 2], "#", {"part": "left hindleg"}),
            ([5, 0, 3], [5, 1, 3], "#", {"part": "right hindleg"}), ([5, 0, 2], [5, 0, 2], "#", {"part": "right hindleg"})])
ANT2_EDIT = ops([([1, 7, 0], [1, 7, 0], ".", {"expect": "#"}), ([1, 8, 0], [1, 8, 0], ".", {"expect": "#"}),
                 ([1, 9, 0], [1, 9, 0], ".", {"expect": "#"}), ([5, 7, 0], [5, 7, 0], ".", {"expect": "#"}),
                 ([5, 8, 0], [5, 8, 0], ".", {"expect": "#"}), ([5, 9, 0], [5, 9, 0], ".", {"expect": "#"}),
                 ([1, 0, 2], [1, 0, 2], ".", {"expect": "#"}), ([5, 0, 2], [5, 0, 2], ".", {"expect": "#"}),
                 ([0, 7, 1], [0, 9, 1], "#", {"expect": "."}, L_ANT), ([6, 7, 1], [6, 9, 1], "#", {"expect": "."}, R_ANT)])
ANT3 = ops([([2, 4, 1], [4, 6, 3], "#"), ([3, 7, 1], [3, 7, 3], "#"), ([2, 8, 1], [4, 11, 3], "#"),
            ([2, 1, 2], [4, 3, 3], "#"),
            ([0, 6, 0], [1, 6, 1], "#", L_ANT), ([0, 7, 0], [0, 8, 0], "#", L_ANT),
            ([5, 6, 0], [6, 6, 1], "#", R_ANT), ([6, 7, 0], [6, 8, 0], "#", R_ANT),
            ([0, 5, 1], [1, 5, 1], "#", L_FORE), ([5, 5, 1], [6, 5, 1], "#", R_FORE),
            ([1, 4, 3], [1, 4, 3], "#", {"part": "left midleg"}), ([5, 4, 3], [5, 4, 3], "#", {"part": "right midleg"}),
            ([1, 0, 3], [1, 1, 3], "#", {"part": "left hindleg"}), ([5, 0, 3], [5, 1, 3], "#", {"part": "right hindleg"})])


def workspace(d):
    ws = Workspace(Path(d) / "run")
    ws.put("part.obj", "input", "test", copy_from=ROOT / "tests/data/ring.obj")
    return ws


def test_insect_ant3_joins_each_antenna_to_a_foreleg_and_ant2_does_not():
    with tempfile.TemporaryDirectory() as d:
        ws = workspace(d)
        assert create(ws, "ant1", [7, 12, 4], ".", ANT1, _options=ON).data["ok"]
        assert edit(ws, "ant2", "ant1", ANT2_EDIT, _options=ON).data["ok"]
        assert create(ws, "ant3", [7, 12, 4], ".", ANT3, _options=ON).data["ok"]
        two, three = build(ws, "ant2", _options=BUILD).data, build(ws, "ant3", _options=BUILD).data
        assert two["cells"] == 108 and three["cells"] == 106, (two["cells"], three["cells"])   # the real grids
        assert len(two["named_parts"]) == 8 and two["named_part_contacts"] == [], two["named_part_contacts"]
        pairs = {tuple(c["parts"]): c for c in three["named_part_contacts"]}
        assert set(pairs) == {("left antenna", "left foreleg"), ("right antenna", "right foreleg")}, pairs
        assert pairs[("left antenna", "left foreleg")]["shared_faces"] == 2
        # the edited candidate kept the names of the base cells it did not touch
        assert json.loads(ws.get("grid_labels/ant2.json").read_text())["left antenna"] == \
            [[0, 7, 1], [0, 8, 1], [0, 9, 1], [1, 7, 1]]


def test_names_are_optional_and_off_by_default():
    with tempfile.TemporaryDirectory() as d:
        ws = workspace(d)
        plain = [{k: v for k, v in op.items() if k != "part"} for op in ANT3]
        assert create(ws, "a", [7, 12, 4], ".", plain, _options=ON).data["ok"]           # no names at all
        assert build(ws, "a", _options=BUILD).data["named_part_contacts"] == []
        off = create(ws, "b", [7, 12, 4], ".", ANT3)                                     # option off: refused
        assert off.data["ok"] is False and "expected exactly" in off.data["error"], off.data
        assert create(ws, "c", [7, 12, 4], ".", plain).data["ok"]
        assert "named_part_contacts" not in build(ws, "c", _options={"views": "all_axes"}).data


def test_body_is_a_name_for_the_body_and_emptied_cells_lose_their_name():
    with tempfile.TemporaryDirectory() as d:
        ws = workspace(d)
        rows = copy.deepcopy(ANT3)
        rows[0]["part"] = "Body"                                         # counts as body, never reported
        assert create(ws, "a", [7, 12, 4], ".", rows, _options=ON).data["ok"]
        names = json.loads(ws.get("grid_labels/a.json").read_text())
        assert "Body" not in names and "body" not in names
        cut = [{"min": [0, 5, 1], "max": [1, 5, 1], "expect": "#", "value": ".", "part": "left foreleg"}]
        assert edit(ws, "b", "a", cut, _options=ON).data["ok"]
        assert "left foreleg" not in json.loads(ws.get("grid_labels/b.json").read_text())


def test_the_schema_offers_the_name_only_when_the_option_is_on():
    for tool in ("create_grid", "edit_grid"):
        t = load(tool)
        off, on = t.schema({}), t.schema(ON)
        item = lambda s: s["function"]["parameters"]["properties"]["operations"]["items"]    # noqa: E731
        assert "part" not in item(off)["properties"] and "part" in item(on)["properties"]
        assert "part" not in item(on)["required"]
        assert off["function"]["description"] == t.doc                                  # CAD route unchanged
        assert "differently named parts" in on["function"]["description"]


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        out.update(flat(v, pre + k + ".") if isinstance(v, dict) else {pre + k: v})
    return out


def test_an_edge_contact_lists_both_filling_and_removing_with_their_results():
    """base1: a column cell sat over a keyhole cell and met its neighbours only along edges; the model filled
    the keyhole.  Both kinds of one-cell change are listed, with what each leaves and what touches the cell."""
    from polycube_agent.geometry.contact_options import edge_contact_options
    from polycube_agent.tools.build.tool import solid_contacts
    grid = np.full((3, 1, 2), ".", dtype=object)
    grid[0, 0, 0] = grid[2, 0, 0] = grid[1, 0, 1] = "#"         # a cell over an empty one, its sides only on edges
    options, truncated = edge_contact_options(grid, [((0, 0, 0), (1, 0, 1)), ((1, 0, 1), (2, 0, 0))])
    by = {o["change"]: o for o in options}
    assert not truncated and set(by) == {"fill [1, 0, 0]", "remove [1, 0, 1]", "remove [0, 0, 0]",
                                         "remove [2, 0, 0]", "fill [0, 0, 1]", "fill [2, 0, 1]",
                                         "fill [1, 0, 0] with Ty", "fill [0, 0, 1] with Ty", "fill [2, 0, 1] with Ty"}
    assert by["fill [1, 0, 0]"]["removes_listed_contacts"] == by["remove [1, 0, 1]"]["removes_listed_contacts"] == 2
    after = by["fill [1, 0, 0]"]["after"]
    assert after["edge_only_contact_places"] == 0 and after["components"] == 1 and after["boundary_valid"]
    assert isinstance(after["genus"], int)
    assert by["remove [1, 0, 1]"]["after"]["components"] == 2               # what removing really leaves
    still = by["fill [0, 0, 1]"]["after"]                                  # one contact left: no genus claimed
    assert not still["boundary_valid"] and not isinstance(still["genus"], int) and still["edge_only_contact_places"] == 1
    kinds = [o["change"].split()[0] + (" T" if " with " in o["change"] else "") for o in options[:3]]
    assert sorted(kinds) == ["fill", "fill T", "remove"]                   # a cut list keeps every kind
    assert by["fill [1, 0, 0]"]["around_that_cell"].startswith("-x solid, +x solid")
    assert "+z solid" in by["fill [1, 0, 0]"]["around_that_cell"] and "-z outside" in by["fill [1, 0, 0]"]["around_that_cell"]
    text = "\n".join(["# grid x=3 y=1 z=2", "layer y=0", "# . #", ". # ."]) + "\n"
    assert "edge_contact_options" not in solid_contacts(text)                 # off unless the stage turns it on
    assert solid_contacts(text, True)["edge_contact_options"][0]["removes_listed_contacts"] == 2


def test_the_models_status_is_read_from_its_status_line_only():
    from polycube_agent.pipeline.verification import model_status
    assert model_status("ANALYSIS ...\nSTATUS: COMPLETE") == "COMPLETE"
    assert model_status("**STATUS:** INCOMPLETE") == "INCOMPLETE"
    assert model_status("STATUS: complete") == "COMPLETE"
    assert model_status("3. FINAL: <final_grid>a</final_grid>\n4. STATUS: COMPLETE") == "COMPLETE"
    assert model_status("**4.** STATUS: INCOMPLETE") == "INCOMPLETE"
    # finished replies that a search for the bare word would misread
    assert model_status("INCOMPLETE \u2014 no. (All objective checks pass; nothing unresolved.)") == "unparseable"
    assert model_status("INCOMPLETE? No \u2014 checks pass; final reply below.") == "unparseable"
    assert model_status("STATUS: COMPLETE\n...\nSTATUS: INCOMPLETE") == "unparseable"     # conflicting
    assert model_status("no status line") == "unparseable"
    for name in ("grid_cad", "grid_organic"):
        text = (ROOT / f"polycube_agent/prompts/{name}.md").read_text()
        assert "`STATUS: COMPLETE` or `STATUS: INCOMPLETE`" in text and "begin the final reply with" not in text


def test_sections_come_one_picture_per_position_and_never_sample_outside_the_part():
    from polycube_agent.tools.section.tool import run as section
    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / "run")
        ws.put("part.obj", "input", "test", copy_from=ROOT / "tests/data/ring.obj")
        out = section(ws, axis="z", frac=[0.25, 0.5, 0.75])
        assert out.data["ok"] and len(out.images) == 3                       # three pictures, not one stack
        refused = section(ws, axis="z", frac=[0.1, 0.2, 0.3, 0.4])
        assert not refused.data["ok"] and refused.budget_exempt and "at most 3" in refused.data["error"]
        top = section(ws, axis="z", frac=[1.0]).data["sections"][0]
        assert top["sampled_at"] < top["at"] and "below" in top["sampled_side"]
        assert top["material_fraction_of_bbox_section"] > 0                   # the top face, not outside air
        low = section(ws, axis="z", frac=[0.0]).data["sections"][0]
        assert low["sampled_at"] > low["at"] and "above" in low["sampled_side"]
        assert not ws.audit()


def test_candidate_section_never_joins_halves_the_model_did_not_pair_and_thin_parts_stay_inside():
    from polycube_agent.geometry.mesh import load_obj
    from polycube_agent.geometry.section import section_panels
    from polycube_agent.tools.candidate_section.tool import run as look
    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / "run")
        ws.put("part.obj", "input", "test", copy_from=ROOT / "tests/data/ring.obj")
        rows = ["# # #", "# Tz #", "# # #"]
        ws.put("grids/c1.txt", "model", "test", data=("# grid x=3 y=1 z=3\nlayer y=0\n" + "\n".join(rows) + "\n").encode())
        V, _ = load_obj(ws.get("part.obj"))
        lo, hi = float(V[:, 2].min()), float(V[:, 2].max())
        # pair 1: candidate fine, source outside; pair 2: candidate outside, source fine -> refused, nothing drawn
        out = look(ws, grid="c1", axis="z", at=[1.5, 9], source_at=[hi + 5, (lo + hi) / 2])
        assert not out.data["ok"] and out.images == [] and out.budget_exempt
        assert [b["pair"] for b in out.data["invalid_pairs"]] == [0, 1]
        good = look(ws, grid="c1", axis="z", at=[1.5, 2.5], source_at=[(lo + hi) / 2, hi])
        assert good.data["ok"] and len(good.images) == 2
        # a part 0.00001 thick: every cut along its thin axis stays inside it
        thin = Path(d) / "thin.obj"
        thin.write_text("\n".join(f"v {x} {y} {z}" for z in (0, 0.00001) for y in (0, 1) for x in (0, 1)) + "\n"
                        "f 1 3 4 2\nf 5 6 8 7\nf 1 2 6 5\nf 3 7 8 4\nf 1 5 7 3\nf 2 4 8 6\n")
        Vt, Ft = load_obj(thin)
        for at in (0.0, 0.000005, 0.00001):
            _, infos = section_panels(Vt, Ft, "z", at=[at])
            assert 0 < infos[0]["sampled_at"] < 0.00001 and infos[0]["material_fraction_of_bbox_section"] > 0.9, infos


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(name, "ok")
