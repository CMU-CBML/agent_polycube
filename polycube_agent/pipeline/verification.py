"""Objective checks only; neither table matching nor visual acceptance."""
import json
import re
import numpy as np
from polycube_agent.geometry.lattice import parse_layers, occupancy, topology
from polycube_agent.geometry.manifold import defects
from polycube_agent.geometry.mesh import load_obj, facts
from polycube_agent.environment.workspace import _sha
from polycube_agent.tools._structured_grid import NAME


def built_grid(ws, name):
    """A selection is bound to recorded bytes and their successful build, not recency."""
    if not NAME.fullmatch(name):
        raise ValueError('invalid final grid name')
    grid_path, result_path = f'grids/{name}.txt', f'builds/{name}/result.json'
    for rel in (grid_path, result_path, f'builds/{name}/{name}.stl'):
        if _sha(ws.get(rel)) != ws.manifest[rel]['sha256']:
            raise ValueError(f'{rel}: changed after recording')
    result = json.loads(ws.get(result_path).read_text())
    if not result.get('ok'):
        raise ValueError('selected candidate has no successful build')
    if ws.manifest[result_path].get('grid_sha256') != ws.manifest[grid_path]['sha256']:
        raise ValueError('selected build does not match the recorded grid')
    return parse_layers(ws.get(grid_path).read_text())


def final_grid(ws, answer):
    """The candidate the answer selects with <final_grid>name</final_grid>: exactly one selection, of a grid that was
    saved and successfully built and has not changed since.  Never falls back to another candidate or the most
    recent build.  A grid also written out in the answer must be the selected one."""
    selected = re.findall(r'<final_grid>\s*([A-Za-z0-9_-]{1,40})\s*</final_grid>', answer)
    if len(selected) != 1 or answer.count('<final_grid') != 1 or answer.count('</final_grid>') != 1:
        raise ValueError('provide exactly one <final_grid>name</final_grid> selection')
    grid = built_grid(ws, selected[0])
    written = [parse_layers(block) for block in re.findall(r"```[^\n]*\n(.*?)```", answer, re.S)
               if re.search(r"grid\s+x=", block)]
    if written and (len(written) != 1 or not np.array_equal(written[0], grid)):
        raise ValueError('inline grid conflicts with the selected candidate')
    return selected[0]


# an optional list number ("4. STATUS: COMPLETE": the task book numbers its final-reply items)
STATUS = re.compile(r"^\W*(?:\d+[.)]\s*)?\W*STATUS\W*(COMPLETE|INCOMPLETE)\b", re.I | re.M)


def model_status(answer):
    """The model's own claim, read from its STATUS line only: COMPLETE, INCOMPLETE, or unparseable when the line
    is missing or two lines disagree.  A search for the bare word would read 'INCOMPLETE - no. (All objective
    checks pass ...)' as a declaration; an unparseable status is recorded as such, never taken either way."""
    found = {m.group(1).upper() for m in STATUS.finditer(answer)}
    return found.pop() if len(found) == 1 else "unparseable"


def verify(ws, answer, *, name=None):
    reasons = []
    status = model_status(answer)
    incomplete = status == "INCOMPLETE"
    report = {"result": "FAIL", "incomplete": incomplete, "model_status": status, "model_answer": answer,
              "scope": "format and objective topology only; not visual acceptance; model_status is the model's "
                       "own claim, kept apart from the objective checks"}
    try:
        name = name or final_grid(ws, answer)
        grid = parse_layers(ws.get(f"grids/{name}.txt").read_text())
        # Deterministic export: the model need not retype the selected grid.
        ws.put('verify/selected_grid.txt', 'program', 'pipeline.verify',
               copy_from=ws.get(f'grids/{name}.txt'), selected=name,
               grid_sha256=ws.manifest[f'grids/{name}.txt']['sha256'])
        occ = occupancy(grid)
        if not occ.any():
            raise ValueError("grid has no solid cells")
        topo = topology(occ)
        source = facts(*load_obj(ws.get("part.obj")))
        report.update(grid=name, topology=topo, source_genus=source["genus"])
        for field, expected in (("components", 1), ("cavities", 0), ("pinch_edges", 0), ("genus", source["genus"])):
            if topo[field] != expected:
                reasons.append(f"{field}: {topo[field]} != {expected}")
        # the counts above miss a point-only contact (a 3x3x3 block with three cells cleared passes all four);
        # the exact boundary test does not
        boundary = defects(occ)
        report["boundary_manifold"] = {k: boundary[k] for k in ("valid", "edge_count", "vertex_count",
                                                                "point_only_vertex_count")}
        if not boundary["valid"]:
            reasons.append(f"boundary is not a manifold: {boundary['point_only_vertex_count']} point-only "
                           f"contacts, {boundary['vertex_count']} non-manifold vertices, "
                           f"{boundary['edge_count']} non-manifold edges")
        if not source["closed_manifold"]:
            reasons.append("source is not a closed manifold")
    except (ValueError, KeyError, OSError) as exc:
        reasons.append(str(exc))
    if incomplete:
        reasons.append("model declared STATUS: INCOMPLETE")
    report.update(result="FAIL" if reasons else "PASS", reasons=reasons)
    ws.put("verify/result.json", "program", "pipeline.verify", data=json.dumps(report, indent=1))
    return report
