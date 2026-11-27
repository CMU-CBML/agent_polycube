"""Offline budget regressions: python tests/test_token_budget.py (no model calls)."""
import json
import base64
import io
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polycube_agent.agents.base import ToolAgent, input_reserve
from polycube_agent.environment.workspace import Workspace
from polycube_agent.models.base import Model, Reply
from polycube_agent.models.openai_compatible import OpenAICompatible
from polycube_agent.agents.token_budget import qwen_image_tokens, image_reserve, validate_image_policy
from PIL import Image

POLICY = dict(kind='qwen_vl', patch_size=16, merge_size=2, min_pixels=65536, max_pixels=16777216)


def embedded_image(width, height):
    buf = io.BytesIO()
    Image.new('RGB', (width, height)).save(buf, format='PNG')
    return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' +
            base64.b64encode(buf.getvalue()).decode()}}


class Recorder(Model):
    def __init__(self, replies):
        self.replies = iter(replies)
        self.budgets = []

    def reply(self, messages, tools, max_tokens):
        self.budgets.append(max_tokens)
        return next(self.replies)


def test_clevis_resume_and_full_allowance():
    with tempfile.TemporaryDirectory() as d:
        model = Recorder([Reply('done', None, prompt_tokens=88868, completion_tokens=3596),
                          Reply('done', None)])
        agent = ToolAgent(model, Workspace(Path(d) / 'run'), [], {'max_tokens': 65536})
        agent.run('task')
        agent.run('review differences', resume=True)
        assert model.budgets == [65536, 34608], model.budgets
        assert 93037 + model.budgets[1] <= 131072  # observed failed request's actual input


def test_large_resume_text_is_not_hidden_in_fixed_margin():
    with tempfile.TemporaryDirectory() as d:
        model = Recorder([Reply('done', None, prompt_tokens=60000, completion_tokens=1000),
                          Reply('done', None)])
        agent = ToolAgent(model, Workspace(Path(d) / 'run'), [], {'max_tokens': 65536})
        agent.run('task')
        agent.run('\u6d4b' * 10000, resume=True)   # a three-byte character
        assert 0 < model.budgets[1] < 131072 - 61000 - 30000, model.budgets


def test_exhausted_context_never_makes_a_model_call():
    with tempfile.TemporaryDirectory() as d:
        model = Recorder([Reply('done', None, prompt_tokens=127000, completion_tokens=1000)])
        agent = ToolAgent(model, Workspace(Path(d) / 'run'), [], {'max_tokens': 65536})
        agent.run('task')
        out = agent.run('review', resume=True)
        assert out.status == 'context_full' and out.steps == 0
        assert len(model.budgets) == 1


def test_positive_room_is_not_rounded_up_to_1024():
    with tempfile.TemporaryDirectory() as d:
        model = Recorder([Reply('done', None, prompt_tokens=126000, completion_tokens=1000),
                          Reply('done', None)])
        agent = ToolAgent(model, Workspace(Path(d) / 'run'), [], {'max_tokens': 65536})
        agent.run('task')
        agent.run('review', resume=True)
        assert model.budgets[1] == 72, model.budgets


def test_first_prompt_and_missing_usage_are_counted():
    with tempfile.TemporaryDirectory() as d:
        model = Recorder([Reply('done', 'r' * 10000), Reply('done', None)])
        agent = ToolAgent(model, Workspace(Path(d) / 'run'), [], {'max_tokens': 65536})
        agent.run('x' * 80000)
        agent.run('continue', resume=True)
        assert 0 < model.budgets[0] < 51072
        assert model.budgets[1] < model.budgets[0] - 10000


def test_image_payload_is_reserved_not_counted_as_base64():
    small = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,abc'}}]
    large = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + 'a' * 1000000}}]
    assert input_reserve(small, 16384) == input_reserve(large, 16384)
    assert input_reserve(small * 3, 16384) >= 3 * 16384
    with tempfile.TemporaryDirectory() as d:
        model = Recorder([Reply('done', None, prompt_tokens=60000, completion_tokens=1000),
                          Reply('done', None)])
        agent = ToolAgent(model, Workspace(Path(d) / 'run'), [], {'max_tokens': 65536})
        agent.run('task')
        agent.messages.append({'role': 'user', 'content': small * 3})
        agent.run('continue', resume=True)
        assert 0 < model.budgets[1] < 131072 - 61000 - 3 * 16384


def test_oversized_first_prompt_stops_and_fresh_run_resets_usage():
    with tempfile.TemporaryDirectory() as d:
        model = Recorder([Reply('done', None, prompt_tokens=120000, completion_tokens=100),
                          Reply('done', None)])
        agent = ToolAgent(model, Workspace(Path(d) / 'run'), [], {'max_tokens': 65536})
        assert agent.run('x' * 140000).status == 'context_full'
        assert model.budgets == []
        agent.run('task')
        agent.run('new independent task')
        assert model.budgets == [65536, 65536]


def test_sampling_cannot_override_request_budget():
    captured = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return json.dumps({'choices': [{'message': {'content': 'done'},
                                           'finish_reason': 'stop'}]}).encode()

    def open_request(req, **kwargs):
        captured.append(json.loads(req.data))
        return Response()

    model = OpenAICompatible('http://unused/v1', 'test', {'max_tokens': 65536})
    with patch('urllib.request.urlopen', side_effect=open_request):
        model.reply([], [], 72)
    assert captured[0]['max_tokens'] == 72


def test_qwen_grid_counts_depend_on_dimensions_and_pixel_limits():
    assert qwen_image_tokens(1344, 1344, POLICY) == 1764
    assert qwen_image_tokens(1344, 896, POLICY) == 1176
    assert qwen_image_tokens(100, 100, POLICY) == 64  # processor upscales to minimum pixel area
    assert qwen_image_tokens(32, 32, POLICY) == 64
    assert qwen_image_tokens(8192, 4096, POLICY) <= 16384  # processor maximum pixel area
    item = embedded_image(1344, 896)
    count, info = image_reserve(item, 16384, POLICY)
    assert count == 1178 and info['visual_tokens'] == 1176
    # The transmitted image may already have been downscaled by image_part.
    from polycube_agent.agents.base import image_part
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / 'large.png'
        Image.new('RGB', (3000, 2000)).save(path)
        _, info = image_reserve(image_part(path, 1344), 16384, POLICY)
        assert (info['width'], info['height'], info['visual_tokens']) == (1344, 896, 1176)


def test_bearing_five_images_no_longer_force_small_output_budget():
    details = {}
    actual_sizes = [(1344, 1344), (1344, 1344), (598, 1344), (730, 142), (730, 186)]
    input_reserve([embedded_image(w, h) for w, h in actual_sizes], 16384, POLICY, details)
    assert details['image_tokens'] == 4566
    assert 105134 - 5 * 16384 + details['image_tokens'] == 27780
    with tempfile.TemporaryDirectory() as d:
        model = Recorder([Reply('done', None, prompt_tokens=6798, completion_tokens=12934),
                          Reply('done', None)])
        ws = Workspace(Path(d) / 'run')
        agent = ToolAgent(model, ws, [], {'max_tokens': 65536, 'image_token_policy': POLICY})
        agent.run('task')
        # Even five square images at our maximum side are much less than 5 * 16384.
        agent.messages.append({'role': 'user', 'content': [embedded_image(1344, 1344)] * 5})
        agent.run('x' * 3500, resume=True)
        assert model.budgets == [65536, 65536], model.budgets
        budgets = [json.loads(s) for s in ws.get('trajectory.jsonl').read_text().splitlines()
                   if json.loads(s)['kind'] == 'budget']
        estimate = budgets[-1]['input_estimate']
        assert estimate['image_tokens'] == 5 * 1766 and len(estimate['images']) == 5


def test_unknown_or_invalid_images_fall_back_without_fetching():
    for item in [{'type': 'image_url', 'image_url': {'url': 'https://unused/image.png'}},
                 {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,bad'}},
                 {'type': 'image_url'}]:
        with patch('urllib.request.urlopen', side_effect=AssertionError('unexpected network')):
            count, info = image_reserve(item, 16384, POLICY)
        assert count == 16384 and info['method'] == 'fixed_fallback'
    assert image_reserve(embedded_image(32, 32), 12345, None)[0] == 12345
    for policy in [{**POLICY, 'kind': 'unknown'}, {**POLICY, 'patch_size': 0},
                   {**POLICY, 'min_pixels': POLICY['max_pixels'] + 1}]:
        try:
            validate_image_policy(policy)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid policy accepted')


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(name, 'ok')
