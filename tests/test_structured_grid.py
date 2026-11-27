"""Offline coordinate compilation, immutable editing and final-selection regressions."""
import copy
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polycube_agent.environment.workspace import Workspace
from polycube_agent.geometry.lattice import occupancy, parse_layers, topology
from polycube_agent.pipeline.verification import final_grid, verify
from polycube_agent.tools._structured_grid import serialize
from polycube_agent.tools.registry import load


def op(lo, hi, value, expect=None):
    item = {'min': lo, 'max': hi, 'value': value}
    if expect is not None:
        item['expect'] = expect
    return item


def grid(ws, name):
    return parse_layers(ws.get(f'grids/{name}.txt').read_text())


def rejected_without_writes(ws, tool, **request):
    before = copy.deepcopy(ws.manifest)
    files = {p.relative_to(ws.root): p.read_bytes() for p in ws.root.rglob('*') if p.is_file()}
    result = load(tool).run(ws, **request).data
    assert not result['ok'] and result['saved'] is False, result
    assert ws.manifest == before
    assert {p.relative_to(ws.root): p.read_bytes() for p in ws.root.rglob('*') if p.is_file()} == files


def test_create_axes_templates_receipts_and_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / 'run')
        operations = [op([1, 1, 0], [1, 2, 2], 'Tz'), op([4, 3, 1], [4, 3, 1], 'Ty')]
        r = load('create_grid').run(ws, 'a', [5, 4, 3], '#', operations).data
        expected = np.full((5, 4, 3), '#', dtype=object)
        expected[1, 1:3, :] = 'Tz'
        expected[4, 3, 1] = 'Ty'
        assert r['ok'] and r['changed_cells'] == 7
        assert r['operations'][0]['before_counts'] == {'#': 6}
        assert np.array_equal(grid(ws, 'a'), expected)
        assert serialize(expected) == ws.get('grids/a.txt').read_text()
        assert json.loads(ws.get('grid_specs/a.json').read_text())['operations'] == operations
        assert ws.manifest['grids/a.txt']['source'] == 'program'
        assert ws.manifest['grid_specs/a.json']['source'] == 'model'
        assert ws.audit() == []


def test_create_rejects_bad_requests_without_side_effects():
    good = {'name': 'a', 'size': [3, 3, 3], 'fill': '#', 'operations': []}
    mutations = [
        {'name': '../escape'}, {'name': None}, {'size': [True, 3, 3]}, {'size': [3.0, 3, 3]},
        {'size': [0, 3, 3]}, {'size': [1000, 1000, 1000]}, {'size': [3, 3]},
        {'fill': 'bad'}, {'operations': None}, {'surprise': 1},
        {'operations': [op([-1, 0, 0], [0, 0, 0], '.')]},
        {'operations': [op([0, 0, 0], [3, 0, 0], '.')]},
        {'operations': [op([2, 0, 0], [1, 0, 0], '.')]},
        {'operations': [op([0, 0, 0], [0, 0, 0], 'Tq')]},
        {'operations': [op([0, 0, 0], [0, 0, 0], '.', '#')]},
        {'operations': [op([0, 0, 0], [1, 1, 1], '.'), op([1, 1, 1], [2, 2, 2], '.')]},
        {'operations': [op([0, 0, 0], [0, 0, 0], '.')] * 1001},
    ]
    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / 'run')
        for changes in mutations:
            rejected_without_writes(ws, 'create_grid', **{**good, **changes})
        assert load('create_grid').run(ws, **good).data['ok']
        rejected_without_writes(ws, 'create_grid', **good)


def test_edit_immutable_local_atomic_expect_and_lineage():
    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / 'run')
        load('create_grid').run(ws, 'a', [4, 3, 2], '#', [])
        before = ws.get('grids/a.txt').read_bytes()
        request = {'name': 'b', 'base': 'a', 'operations': [op([1, 1, 0], [1, 1, 1], 'Tz', '#')]}
        r = load('edit_grid').run(ws, **request).data
        assert r['ok'] and r['changed_cells'] == 2
        assert ws.get('grids/a.txt').read_bytes() == before
        expected = grid(ws, 'a'); expected[1, 1, :] = 'Tz'
        assert np.array_equal(grid(ws, 'b'), expected)
        assert ws.manifest['grids/b.txt']['base_sha256'] == ws.manifest['grids/a.txt']['sha256']
        rejected_without_writes(ws, 'edit_grid', **request)
        for base, ops in [
            ('missing', []), ('../a', []),
            ('b', [op([1, 1, 0], [1, 1, 1], '.', '#')]),
            ('b', [op([0, 0, 0], [0, 0, 0], '.', '#'), op([1, 1, 0], [1, 1, 1], '.', '#')]),
            ('a', [op([0, 0, 0], [0, 0, 0], '.')]),
            ('a', [op([0, 0, 0], [0, 0, 0], '.', '#')] * 2),
        ]:
            rejected_without_writes(ws, 'edit_grid', name='c', base=base, operations=ops)
        # Branch from an older candidate: not implicitly from the latest one.
        assert load('edit_grid').run(ws, 'c', 'a', [op([2, 0, 0], [2, 0, 0], '.', '#')]).data['ok']
        assert grid(ws, 'c')[1, 1, 0] == '#'
        assert ws.audit() == []


def test_coordinate_plan_expands_without_row_counting():
    # Geometry regression derived from the failed research run's explicit plan.
    # No reference answer is exposed to the runtime or model prompt.
    operations = [op([x, 1, 0], [x + 1, 2, 3], '.') for x in (3, 22)]
    operations += [op([x, 1, 1], [x + 1, 2, 2], '.') for x in (0, 25)]
    operations += [op([x, y, 2], [x, y, 2], '.') for x in (1, 25) for y in (0, 3)]
    operations += [op([x, 3, 2], [x, 3, 2], 'Ty') for x in (2, 24)]
    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / 'run')
        assert load('create_grid').run(ws, 'plan', [27, 4, 4], '#', operations).data['ok']
        g = grid(ws, 'plan')
        expected = np.full((27, 4, 4), '#', dtype=object)
        for x in (3, 4, 22, 23): expected[x, 1:3, :] = '.'
        for x in (0, 1, 25, 26): expected[x, 1:3, 1:3] = '.'
        for x in (1, 25): expected[x, 0, 2] = expected[x, 3, 2] = '.'
        for x in (2, 24): expected[x, 3, 2] = 'Ty'
        assert np.array_equal(g, expected)
        t = topology(occupancy(g))
        assert (t['genus'], t['components'], t['cavities'], t['pinch_edges']) == (6, 1, 0, 0)


def test_selection_exact_built_candidate_and_no_retyping():
    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / 'run')
        ws.put('part.obj', 'input', 'test', copy_from=ROOT / 'tests/data/ring.obj')
        for name, fill in [('hole', 'Tz'), ('solid', '#'), ('unbuilt', 'Tz')]:
            load('create_grid').run(ws, name, [1, 1, 1], fill, [])
            if name != 'unbuilt': assert load('build').run(ws, name).data['ok']
        selection = '<final_grid>hole</final_grid>'
        assert final_grid(ws, selection) == 'hole'  # not latest build (solid)
        assert verify(ws, selection)['result'] == 'PASS'
        assert ws.get('verify/selected_grid.txt').read_bytes() == ws.get('grids/hole.txt').read_bytes()
        for answer in [
            '<final_grid>unbuilt</final_grid>', '<final_grid>missing</final_grid>',
            selection * 2, '<final_grid>../hole</final_grid>', '<final_grid>hole',
            selection + '\n```\n' + ws.get('grids/solid.txt').read_text() + '```',
            'Final grid: solid\n```\n' + ws.get('grids/hole.txt').read_text() + '```',
        ]:
            assert verify(ws, answer)['result'] == 'FAIL', answer
        assert verify(ws, selection + '\nSTATUS: INCOMPLETE')['result'] == 'FAIL'
        assert verify(ws, 'INCOMPLETE - no. (All objective checks pass.)\n' + selection)['result'] == 'PASS'
        assert verify(ws, '<final_grid>solid</final_grid>')['result'] == 'FAIL'
        assert ws.audit() == []
        ws.get('grids/hole.txt').write_text(ws.get('grids/solid.txt').read_text())
        assert verify(ws, selection)['result'] == 'FAIL'
        rejected_without_writes(ws, 'edit_grid', name='mutant', base='hole', operations=[])


def test_selection_rejects_stale_build_binding():
    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / 'run')
        ws.put('part.obj', 'input', 'test', copy_from=ROOT / 'tests/data/ring.obj')
        load('create_grid').run(ws, 'a', [1, 1, 1], 'Tz', [])
        load('build').run(ws, 'a')
        ws.put('grids/a.txt', 'input', 'test', data=serialize(np.full((1, 1, 1), '#', dtype=object)))
        result = verify(ws, '<final_grid>a</final_grid>')
        assert result['result'] == 'FAIL' and 'does not match' in result['reasons'][0]


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(name, 'ok')
