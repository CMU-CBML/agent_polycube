"""Immediate syntax feedback and build accounting; no model server or source CAD required."""
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polycube_agent.agents.base import ToolAgent
from polycube_agent.environment.workspace import Workspace
from polycube_agent.geometry.lattice import GridFormatError, parse_layers
from polycube_agent.models.base import ToolCall
from polycube_agent.models.scripted import Scripted

GRID = '# grid x=1 y=1 z=1\nlayer y=0\nTz\n'


def test_all_row_errors_reported_without_repair():
    text = '# grid x=2 y=2 z=2\nlayer y=1\n# # #\nwat\nlayer y=0\n#\n. .\n'
    try:
        parse_layers(text)
    except GridFormatError as exc:
        assert exc.errors == ['line 3: 3 tokens, expected 2', 'line 4: 1 tokens, expected 2',
                              "line 4: unknown tokens ['wat']", 'line 6: 1 tokens, expected 2']
    else:
        raise AssertionError('malformed rows accepted')


def test_dimension_layer_and_token_rejections():
    bad = ['', GRID.replace('x=1', 'x=0'), GRID.replace('x=1', 'x=250001'),
           GRID.replace('layer y=0', 'layer y=1'), GRID + 'layer y=0\nTz\n',
           GRID.replace('Tz', ''), GRID + '#\n', GRID.replace('y=1 z=1', 'y=2 z=1'),
           'layer y=0\nTz\n', '# grid x=1 y=1 z=1\nTz\n', GRID.replace('Tz', 'Bz')]
    for text in bad:
        try:
            parse_layers(text)
        except GridFormatError:
            pass
        else:
            raise AssertionError(text)
    # Existing legal conventions remain accepted: pre-layer comments, blank lines, layer order.
    text = '# legend\n# grid x=2 y=2 z=1\n\nlayer y=0\nTx Ty\nlayer y=1\n. #\n'
    a = parse_layers(text)
    assert a.shape == (2, 2, 1)
    assert a[:, 0, 0].tolist() == ['Tx', 'Ty']
    assert a[:, 1, 0].tolist() == ['.', '#']


def test_error_feedback_is_bounded():
    from polycube_agent.tools._structured_grid import format_failure
    text = '# grid x=1 y=1 z=60\nlayer y=0\n' + '# #\n' * 60
    try:
        parse_layers(text)
    except GridFormatError as exc:
        reply = format_failure(exc)
    assert reply['error_count'] == 60 and len(reply['errors']) == 50 and reply['errors_truncated']


def test_build_syntax_rejections_do_not_spend_geometry_budget():
    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / 'run')
        agent = ToolAgent(Scripted([]), ws, ['build'], {'per_tool': {'build': 1}})
        counts = Counter()
        call = lambda name: agent.call(ToolCall('c', 'build', json.dumps({'name': name})), counts)
        # Legacy malformed grids may still exist in a workspace; never rewrite them.
        ws.put('grids/old.txt', 'model', 'test', data=GRID.replace('Tz', 'Tz #'))
        with patch('polycube_agent.tools.build.tool.evaluate') as evaluate:
            for name in ('../escape', 'missing', 'old'):
                reply = call(name)
                assert not reply.data['ok'] and reply.budget_exempt
                assert counts['build'] == 0
            evaluate.assert_not_called()
        assert ws.get('grids/old.txt').read_text() == GRID.replace('Tz', 'Tz #')
        # Geometry failures are deliberately not exempt; no unlimited search.
        ws.put('grids/empty.txt', 'model', 'test', data=GRID.replace('Tz', '.'))
        ws.put('part.obj', 'input', 'test', copy_from=ROOT / 'tests/data/ring.obj')
        with patch('polycube_agent.tools.build.tool.evaluate', side_effect=ValueError('empty geometry')) as evaluate:
            reply = call('empty')
            assert not reply.data['ok'] and not reply.budget_exempt and counts['build'] == 1
            assert not call('empty').data['ok']
            assert evaluate.call_count == 1


def test_rejected_arguments_remain_in_trajectory_not_saved_candidates():
    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / 'run')
        bad = {'name': 'a', 'size': [1, 1, 1], 'fill': 'Q', 'operations': []}
        good = {**bad, 'fill': 'Tz'}
        model = Scripted([{'call': 'create_grid', 'args': bad}, {'call': 'create_grid', 'args': good},
                          {'say': 'done'}])
        out = ToolAgent(model, ws, ['create_grid'], {'max_steps': 3}).run('test')
        assert out.status == 'done'
        records = [json.loads(line) for line in ws.get('trajectory.jsonl').read_text().splitlines()]
        writes = [r for r in records if r['kind'] == 'tool']
        assert json.loads(writes[0]['arguments'])['fill'] == 'Q' and not writes[0]['result']['ok']
        assert writes[1]['result']['format_valid'] is True

