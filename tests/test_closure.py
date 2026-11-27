"""Deterministic acceptance checks for build, tools, bridge, verify and the agent loop.
Run directly; no model server needed.
"""
import copy
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polycube_agent.environment.workspace import Workspace
from polycube_agent.geometry.lattice import parse_layers, occupancy, topology
from polycube_agent.models.scripted import Scripted
from polycube_agent.agents.base import ToolAgent
from polycube_agent.models.base import ToolCall
from polycube_agent.pipeline.stages import run_pipeline
from polycube_agent.pipeline.verification import verify

GRID = '# grid x=1 y=1 z=1\nlayer y=0\nTz\n'
ANSWER = 'Final grid: attempt1\n```\n' + GRID + '```'


def test_parser_and_templates():
    for text in ('', '# grid x=0 y=1 z=1\n', GRID.replace('Tz', 'bad'),
                 GRID.replace('Tz', 'Tz #'), GRID + 'layer y=0\nTz\n', GRID.replace('Tz', '')):
        try:
            parse_layers(text)
        except ValueError:
            pass
        else:
            raise AssertionError(text)
    for token, genus in (('#', 0), ('Tz', 1), ('Tx', 1), ('Ty', 1)):
        topo = topology(occupancy(parse_layers(GRID.replace('Tz', token))))
        assert topo['genus'] == genus and topo['components'] == 1 and topo['pinch_edges'] == 0


class Spy(Scripted):
    def __init__(self, turns):
        super().__init__(turns)
        self.requests = []

    def reply(self, messages, tools, max_tokens):
        self.requests.append((copy.deepcopy(messages), copy.deepcopy(tools)))
        return super().reply(messages, tools, max_tokens)


def test_budget_preserved_on_resume_and_state_fingerprint():
    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / 'run')
        grid = lambda n: {'name': n, 'size': [1, 1, 1], 'fill': 'Tz', 'operations': []}
        m = Scripted([{'call':'create_grid','args':grid('a')}, {'say':'done'},
                      {'call':'create_grid','args':grid('b')}, {'say':'done'}])
        a = ToolAgent(m, ws, ['create_grid'], {'per_tool': {'create_grid': 1}})
        call = ToolCall('x', 'create_grid', json.dumps(grid('a')))
        before = a.call_key(call)
        a.run('write')
        assert a.call_key(call) != before
        a.run('continue', resume=True)
        assert 'grids/b.txt' not in ws.manifest


def test_call_failure_has_no_retry():
    class Broken:
        n = 0
        def reply(self, *args):
            self.n += 1
            raise OSError('disconnected')
    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / 'run')
        model = Broken()
        out = ToolAgent(model, ws, [], {}).run('test')
        assert out.status == 'call_failed' and model.n == 1
        assert 'call_failed' in ws.get('trajectory.jsonl').read_text()


def test_stage_failure_is_preserved():
    with tempfile.TemporaryDirectory() as d:
        ws=Workspace(Path(d)/'run')
        result=run_pipeline(ws,{'pipeline':['load_part','bridge']},{'part':Path(d)/'missing.obj'})
        assert len(result)==1 and result[0]['status']=='stage_failed'
        assert 'FileNotFoundError' in ws.get('pipeline/load_part_error.txt').read_text()
        assert ws.audit()==[]


def test_objective_defects_fail_without_fact_grading():
    cases=[]
    a=np.full((3,1,1),'.',dtype=object);a[0,0,0]=a[2,0,0]='#'
    cases.append(('disconnected',a,'components'))
    a=np.full((3,3,3),'#',dtype=object);a[1,1,1]='.'
    cases.append(('cavity',a,'cavities'))
    a=np.full((2,2,1),'.',dtype=object);a[0,0,0]=a[1,1,0]='#'
    cases.append(('pinch',a,'pinch_edges'))
    with tempfile.TemporaryDirectory() as d:
        ws=Workspace(Path(d)/'run')
        ws.put('part.obj','input','test',copy_from=ROOT/'tests/data/ring.obj')
        for name,a,field in cases:
            nx,ny,nz=a.shape
            lines=[f'# grid x={nx} y={ny} z={nz}']
            for y in range(ny-1,-1,-1):
                lines.append(f'layer y={y}')
                lines.extend(' '.join(a[:,y,z]) for z in range(nz))
            ws.put(f'grids/{name}.txt','model','test',data='\n'.join(lines)+'\n')
            result=verify(ws,'',name=name)
            assert result['result']=='FAIL' and any(s.startswith(field+':') for s in result['reasons']),result


def test_budget_leaves_room_for_what_the_last_turn_wrote():
    """The next prompt carries the previous turn's thinking, so the budget must shrink by what was just
    written, not by a fixed margin (a 70,075-token prompt after a 65,443-token reply leaves no room in 131,072)."""
    from polycube_agent.models.base import Model, Reply

    class Recorder(Model):
        name = 'recorder'

        def __init__(self):
            self.asked = []

        def reply(self, messages, tools, max_tokens):
            self.asked.append(max_tokens)
            if len(self.asked) == 1:            # a first turn that writes almost the whole budget
                return Reply('', None, [ToolCall('c1', 'create_grid',
                                                 json.dumps({'name': 'a', 'size': [1, 1, 1], 'fill': 'Tz',
                                                             'operations': []}))],
                             'tool_calls', prompt_tokens=9000, completion_tokens=60000)
            return Reply('done', None, [], 'stop', prompt_tokens=70000, completion_tokens=10)

    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / 'run')
        model = Recorder()
        ToolAgent(model, ws, ['create_grid'],
                  {'max_tokens': 65536, 'context_length': 131072, 'max_steps': 3}).run('task')
    assert model.asked[0] == 65536, model.asked
    room = 131072 - 9000 - 60000                      # prompt of that turn + what it wrote
    assert model.asked[1] <= room, (model.asked, room)
    assert model.asked[1] == room - 4000, (model.asked, room)


def test_resume_keeps_the_room_left():
    """A resumed run talks to the same conversation, so the budget must carry the room left with it
    (a reply asking for 65536 against a 93k prompt is refused)."""
    from polycube_agent.models.base import Model, Reply

    class Recorder(Model):
        name = 'recorder'

        def __init__(self):
            self.asked = []

        def reply(self, messages, tools, max_tokens):
            self.asked.append(max_tokens)
            return Reply('done', None, [], 'stop', prompt_tokens=93000, completion_tokens=500)

    with tempfile.TemporaryDirectory() as d:
        ws = Workspace(Path(d) / 'run')
        model = Recorder()
        agent = ToolAgent(model, ws, [], {'max_tokens': 65536, 'context_length': 131072, 'max_steps': 1})
        agent.run('task')
        agent.run('a follow-up message', resume=True)
    assert model.asked[0] == 65536, model.asked
    assert model.asked[1] == 131072 - 93000 - 500 - 4000, model.asked
    assert model.asked[1] + 93000 <= 131072, model.asked


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(name, 'ok')
