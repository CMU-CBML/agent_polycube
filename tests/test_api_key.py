"""model.api_key_env: the key is read from the environment and sent as a bearer token; no key, no header."""

import io
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polycube_agent.models.openai_compatible import OpenAICompatible  # noqa: E402

ANSWER = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
          "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
VAR = "POLYCUBE_TEST_KEY"


def sent_headers(model):
    seen = {}

    def fake_urlopen(req, timeout):
        seen.update({k.lower(): v for k, v in req.header_items()})
        return io.BytesIO(json.dumps(ANSWER).encode())

    with patch("urllib.request.urlopen", fake_urlopen):
        assert model.reply([{"role": "user", "content": "hi"}], [], 16).content == "ok"
    return seen


def test_key_from_environment_is_sent():
    with patch.dict(os.environ, {VAR: "secret"}):
        model = OpenAICompatible("https://example.invalid/v1", "m", {}, api_key_env=VAR)
    assert sent_headers(model)["authorization"] == "Bearer secret"


def test_no_key_configured_sends_no_header():
    assert "authorization" not in sent_headers(OpenAICompatible("http://127.0.0.1:1/v1", "m", {}))


def test_missing_variable_stops_before_any_call():
    env = {k: v for k, v in os.environ.items() if k != VAR}
    with patch.dict(os.environ, env, clear=True):
        try:
            OpenAICompatible("https://example.invalid/v1", "m", {}, api_key_env=VAR)
        except ValueError as exc:
            assert VAR in str(exc)
        else:
            raise AssertionError("a missing key variable must stop the run")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
