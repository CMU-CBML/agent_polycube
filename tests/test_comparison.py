"""Offline regressions for proportion-preserving source/candidate feedback."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polycube_agent.geometry.compare import comparison, VIEWS

SOURCE = np.array([[[0., 0., 0.], [100., 25., 0.], [0., 0., 5.]]])


def render_probe(candidate, mapping=('+x', '+y', '+z')):
    calls = []

    def probe(tris, colours, centre, span, title, forward, up, size, *, depth_test=False, lines=None):
        assert depth_test and (lines is None) == title.startswith('SOURCE')   # THC lines on the polycube only
        calls.append(dict(tris=tris.copy(), centre=np.array(centre), span=span,
                          title=title, forward=forward))
        return Image.new('RGB', (size, size), 'red' if title.startswith('SOURCE') else 'blue')

    rep = dict(case='probe', frame_identity={'polycube_axis_from_obj': mapping},
               polycube_origin=[0, 0, 0], cells=[], grid_xyz=[8, 8, 3], polycube_cell_count=1,
               polycube_topology=dict(genus=0, components=1, cavities=0, pinch_edges=0))
    with patch('polycube_agent.geometry.compare.read_obj', return_value=SOURCE), \
         patch('polycube_agent.geometry.compare.read_stl', return_value=candidate), \
         patch('polycube_agent.geometry.compare.panel', side_effect=probe):
        picture = comparison('unused.obj', 'unused.stl', rep)
    return picture, calls


def test_source_is_not_changed_by_grid_aspect_ratio():
    pc1 = SOURCE * [0.08, 0.32, 0.6]
    pc2 = SOURCE * [0.04, 0.04, 2.]
    _, first = render_probe(pc1)
    _, second = render_probe(pc2)
    for a, b in zip(first[:6], second[:6]):
        np.testing.assert_array_equal(a['tris'], SOURCE)
        np.testing.assert_array_equal(a['tris'], b['tris'])
        np.testing.assert_array_equal(a['centre'], [50, 12.5, 2.5])
        assert a['span'] == b['span'] == 100
    np.testing.assert_allclose(first[6]['tris'], pc1)
    np.testing.assert_allclose(second[6]['tris'], pc2)
    assert first[6]['span'] == 8 and second[6]['span'] == 10


def test_opposite_iso_back_view_and_pair_layout():
    pic, calls = render_probe(SOURCE)
    assert len(VIEWS) == 6 and len(calls) == 12
    assert tuple(-np.array(VIEWS[0][1])) == VIEWS[1][1]
    assert (0, 0, 1) in [v[1] for v in VIEWS]  # camera on -z
    assert (0, 0, -1) in [v[1] for v in VIEWS]  # camera on +z
    for k in range(6):
        assert calls[k]['forward'] == calls[k + 6]['forward']
        x = (k % 3) * 340 + 170
        y = 88 + 2 * (k // 3) * 340 + 170
        assert pic.getpixel((x, y)) == (255, 0, 0)
        assert pic.getpixel((x, y + 340)) == (0, 0, 255)
    assert pic.size == (1020, 1474)


def test_signed_axis_mapping_only_reorients_source():
    _, calls = render_probe(SOURCE, ('-z', '+x', '+y'))
    np.testing.assert_array_equal(calls[0]['tris'], np.stack([-SOURCE[..., 2], SOURCE[..., 0],
                                                             SOURCE[..., 1]], axis=-1))
    assert calls[0]['span'] == 100


def test_pixel_visibility_does_not_use_triangle_centre():
    from polycube_agent.geometry.render import panel
    # Same screen triangle: the sloping red face is in front at the bottom, behind at the top.
    # A whole-triangle painter necessarily gets one of those regions wrong.
    tris = np.array([[[-1., -1., -1.], [1., -1., -1.], [0., 1., 2.]],
                     [[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]]])
    pic = panel(tris, [(255, 0, 0), (0, 0, 255)], np.zeros(3), 2., '',
                (0, 0, 1), (0, 1, 0), 200, depth_test=True)
    bottom, top = pic.getpixel((100, 160)), pic.getpixel((100, 80))
    assert bottom[0] > 0 and bottom[2] == 0, bottom
    assert top[2] > 0 and top[0] == 0, top
    reverse = panel(tris[::-1], [(0, 0, 255), (255, 0, 0)], np.zeros(3), 2., '',
                    (0, 0, 1), (0, 1, 0), 200, depth_test=True)
    np.testing.assert_array_equal(np.array(pic), np.array(reverse))


def test_a_through_hole_cell_shows_its_four_hexahedra_only_on_faces_turned_to_the_camera():
    """The build pictures draw a THC as the four hexahedra it is made of (the few-shot cards show it so):
    four lines on each opening face from the face's corners to the opening's corners; drawing only."""
    from polycube_agent.geometry.compare import thc_lines
    from polycube_agent.geometry.render import LINE_INK, panel
    rep = {'polycube_origin': [0, 0, 0], 'cells': [{'cell': [0, 0, 0], 'type': 'through_hole', 'axis': 'z'},
                                                   {'cell': [1, 0, 0], 'type': 'cube'}]}
    lines = thc_lines(rep)
    assert lines.shape == (8, 3, 3)                                      # 4 lines on each of the two z faces
    front = lines[lines[:, 2, 2] > 0]
    assert np.allclose(front[:, 0, 2], 1) and np.allclose(front[:, 1, 2], 1)
    assert {tuple(p) for p in front[:, 0, :2]} == {(0, 0), (1, 0), (1, 1), (0, 1)}
    assert {tuple(p) for p in front[:, 1, :2]} == {(.25, .25), (.75, .25), (.75, .75), (.25, .75)}
    face = np.array([[[0., 0., 1.], [1., 0., 1.], [1., 1., 1.]], [[0., 0., 1.], [1., 1., 1.], [0., 1., 1.]]])
    ink = lambda pic: int((np.array(pic) == LINE_INK).all(axis=2).sum())
    seen = panel(face, [(200, 200, 200)] * 2, np.array([.5, .5, 1.]), 1., '', (0, 0, -1), (0, 1, 0), 200,
                 depth_test=True, lines=lines)
    edge_on = panel(face, [(200, 200, 200)] * 2, np.array([.5, .5, 1.]), 1., '', (0, -1, 0), (0, 0, -1), 200,
                    depth_test=True, lines=lines)
    plain = panel(face, [(200, 200, 200)] * 2, np.array([.5, .5, 1.]), 1., '', (0, 0, -1), (0, 1, 0), 200,
                  depth_test=True)
    assert ink(seen) > 100 and ink(plain) == 0 and ink(edge_on) == 0


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(name, 'ok')
