"""The provider-facing layer: replies in the formats different OpenAI-compatible servers use, the request body,
model files capping stage limits, the plain image estimate, and --check-model against a fake server."""

import io
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polycube_agent.agents.token_budget import image_reserve, validate_image_policy  # noqa: E402
from polycube_agent.models.check import check, picture  # noqa: E402
from polycube_agent.models.openai_compatible import build_request, parse_response  # noqa: E402
from polycube_agent.models.settings import use_model  # noqa: E402


def answer(message, finish="tool_calls", usage=True):
    out = {"choices": [{"message": message, "finish_reason": finish}]}
    if usage:
        out["usage"] = {"prompt_tokens": 10, "completion_tokens": 5}
    return out


CALL = {"id": "c1", "type": "function", "function": {"name": "views", "arguments": "{\"axis\": \"z\"}"}}


def test_sglang_qwen_reply_reads_as_before():
    r = parse_response(answer({"content": "", "reasoning_content": "look first", "tool_calls": [CALL]}))
    assert (r.content, r.reasoning, r.finish_reason) == ("", "look first", "tool_calls")
    assert [(c.id, c.name, c.arguments) for c in r.tool_calls] == [("c1", "views", "{\"axis\": \"z\"}")]
    assert (r.prompt_tokens, r.completion_tokens) == (10, 5)


def test_thinking_under_reasoning_or_in_think_tags():
    assert parse_response(answer({"content": "x", "reasoning": "r"}, "stop")).reasoning == "r"
    r = parse_response(answer({"content": "<think>\nplan\n</think>\n\nanswer"}, "stop"))
    assert (r.reasoning, r.content) == ("plan", "answer")
    r = parse_response(answer({"content": "no thinking here"}, "stop"))
    assert (r.reasoning, r.content) == (None, "no thinking here")


def test_object_arguments_missing_id_null_and_list_content():
    call = {"type": "function", "function": {"name": "build", "arguments": {"name": "a1"}}}
    r = parse_response(answer({"content": None, "tool_calls": [call]}, usage=False))
    assert r.content == "" and json.loads(r.tool_calls[0].arguments) == {"name": "a1"}
    assert r.tool_calls[0].id and (r.prompt_tokens, r.completion_tokens) == (0, 0)
    assert parse_response(answer({"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
                                 "stop")).content == "ab"


def test_error_inside_a_200_reply_is_raised_with_its_message():
    for out in ({"error": {"message": "model not found"}}, {"choices": []}):
        try:
            parse_response(out)
        except RuntimeError as exc:
            assert "model not found" in str(exc) or "no choices" in str(exc)
        else:
            raise AssertionError("an error reply must raise")


def test_request_body_defaults_match_the_local_server_and_options_change_only_their_part():
    turns = [{"role": "user", "content": "go"},
             {"role": "assistant", "content": "", "reasoning_content": "r", "tool_calls": [CALL]}]
    body = build_request("m", turns, [], 99, {"temperature": 1.0, "max_tokens": 5})
    assert body["max_tokens"] == 99 and body["messages"] is turns and body["temperature"] == 1.0
    body = build_request("m", turns, [], 99, {}, max_tokens_field="max_completion_tokens", send_reasoning=False)
    assert body["max_completion_tokens"] == 99 and "max_tokens" not in body
    assert "reasoning_content" not in body["messages"][1] and turns[1]["reasoning_content"] == "r"


def test_model_file_caps_stage_limits_and_replaces_the_image_policy():
    config = json.loads((ROOT / "config" / "cad.json").read_text())
    policy = {"kind": "pixels", "pixels_per_token": 750, "per_image": 0}
    out = use_model(config, {"kind": "openai_compatible", "base_url": "u", "name": "n",
                             "limits": {"context_length": 100000, "max_tokens": 50000, "image_token_policy": policy}})
    grid, part = out["stages"]["gridder"]["limits"], out["stages"]["partitioner"]["limits"]
    assert (grid["context_length"], grid["max_tokens"]) == (100000, 50000)
    assert (part["context_length"], part["max_tokens"]) == (100000, 32768)      # the smaller of the two
    assert grid["image_token_policy"] == policy and "limits" not in out["model"]
    assert config["stages"]["gridder"]["limits"]["context_length"] == 204800   # the original is not changed
    same = use_model(config, json.loads((ROOT / "config" / "models" / "local_sglang.json").read_text()))
    assert same["stages"] == config["stages"]


def test_pixel_policy_estimate():
    policy = {"kind": "pixels", "pixels_per_token": 750, "per_image": 85}
    validate_image_policy(policy)
    tokens, info = image_reserve(picture(), 16384, policy)
    assert tokens == math.ceil(256 * 256 / 750) + 85 and info["method"] == "pixels"


class Server:
    """A fake endpoint: answers turn 1 with a tool call, and records every request."""

    def __init__(self, first, second_status=200):
        self.first, self.second_status, self.bodies = first, second_status, []

    def __call__(self, req, timeout):
        self.bodies.append(json.loads(req.data))
        if len(self.bodies) == 1:
            return io.BytesIO(json.dumps(self.first).encode())
        if self.second_status != 200:
            import urllib.error
            raise urllib.error.HTTPError(req.full_url, 400, "bad", {}, io.BytesIO(b"reasoning_content not allowed"))
        return io.BytesIO(json.dumps(answer({"content": "done"}, "stop")).encode())


MODEL = {"kind": "openai_compatible", "base_url": "http://fake/v1", "name": "m", "sampling": {}}
RED = {"id": "c1", "type": "function", "function": {"name": "report_colour", "arguments": "{\"colour\": \"red\"}"}}


def test_check_model_passes_on_a_compatible_server():
    server = Server(answer({"content": "", "reasoning_content": "a red square", "tool_calls": [RED]}))
    with patch("urllib.request.urlopen", server):
        report = check(MODEL)
    assert report["problems"] == [] and report["turn_2"]["ok"] and report["turn_1"]["thinking"] == "reasoning_content"
    assert server.bodies[1]["messages"][1]["reasoning_content"] == "a red square"


def test_check_model_names_the_setting_to_change():
    server = Server(answer({"content": "", "reasoning_content": "r", "tool_calls": [RED]}), second_status=400)
    with patch("urllib.request.urlopen", server):
        report = check(MODEL)
    assert not report["turn_2"]["ok"] and any("send_reasoning" in p for p in report["problems"])
    with patch("urllib.request.urlopen", Server(answer({"content": "it is red"}, "stop"))):
        report = check(MODEL)
    assert any("no tool call" in p for p in report["problems"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
