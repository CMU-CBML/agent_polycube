"""Detection-language and parameter-domain contract regression, without a model server."""
import copy
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polycube_agent.geometry.hole_evidence import introduction, semantics, crossing_note
from polycube_agent.geometry.mesh import load_obj, facts
from polycube_agent.geometry.piece_facts import as_markdown


def test_evidence_language_does_not_reclassify_or_invent_absence():
    records = [{'id': 'H1', 'kind': 'through'}, {'id': 'H2', 'kind': 'through'}]
    before = copy.deepcopy(records)
    text = '\n'.join(introduction('test', records, 1, 'test detector', candidates=5))
    assert '2 holes listed (2 through, 0 blind)' in text and '5 candidate openings' in text
    assert 'not listed, so the list is not complete' in text and records == before
    assert 'does not establish' in crossing_note(False)
    assert 'share space' in crossing_note(True)
    assert 'not guaranteed' in semantics('test')['completeness']


def test_the_report_lists_confirmed_holes_and_counts_the_candidates():
    from polycube_agent.geometry import holes_voxel
    V, F = load_obj(ROOT / 'tests/data/ring.obj')
    measured = facts(V, F)
    raw = holes_voxel.find_holes(V[F], 0.15)
    with patch.object(holes_voxel, 'find_holes', return_value=raw):
        table, md, sheet = holes_voxel.report('ring', V[F], measured, 0.15, size=120)
    assert table['mesh_genus'] == measured['genus']
    assert table['through_holes'] == sum(h['kind'] == 'through' for h in table['holes'])
    assert 'interpretation' in table
    assert table['candidates_found'] == len(raw[0]) > 0 and 0 < table['holes_found'] <= len(raw[0])
    assert 'kind (confirmed)' in md and 'not listed' in md and 'not complete' in md
    assert 'does not establish' in md
    assert sheet.width == 480


def test_bridge_does_not_turn_estimates_back_into_facts():
    data = {'pieces': [{'id': 'P1', 'material_span': {a: [0, 1] for a in 'xyz'},
                       'holes': [{'id': 'H1', 'kind': 'through', 'axis': 'x'}],
                       'solid_share_of_span': 0.8, 'empty_regions': [],
                       'faces': [{'facing': '+x', 'level': 1, 'where': {'y': [0, 1], 'z': [0, 1]},
                                  'main': True, 'at_piece_edge': False, 'holes_open': ['H1'],
                                  'around_hole': ['H1']}]}], 'contacts': []}
    before = copy.deepcopy(data)
    text = as_markdown(data)
    assert 'inferred through' in text and 'candidate hole openings associated here' in text
    assert 'interior/widening of hole candidates' in text
    assert 'not independently verified' in text and data == before
    data['pieces'][0]['holes'] = []
    assert '- hole candidates: none detected' in as_markdown(data)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(name, 'ok')
