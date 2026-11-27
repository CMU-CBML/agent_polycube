"""A model served behind an OpenAI-compatible endpoint (SGLang, vLLM, a hosted API, ...), called with the standard
library.

Providers that call themselves OpenAI-compatible still differ in small ways, and everything that depends on the
provider is kept in two functions:

    build_request(...)    the JSON body sent for one turn
    parse_response(...)   one reply read back from the JSON the server returned

Both already accept the common variants (see their docstrings).  If a provider needs something else, these two
functions are the place to change; nothing outside this file reads or writes the wire format.  Before a long run,
`python run.py --check-model MODEL.json` sends two small requests and reports what came back.

Only what the chat-completions request needs is sent, so the whole exchange can be read in the trajectory.
Sampling settings come from the config; nothing here chooses them.

A call is made once.  There is no automatic retry, and the timeout is long enough for a full max_tokens
generation, because a silent retry destroys the run it is meant to save: an SDK's default timeout and retries
resend a long generation with its work thrown away, and the run then reads exactly like a model that cannot stop
thinking.  A failed call raises, the run stops, and a person decides whether to run it again.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

from .base import Model, Reply, ToolCall

THINK = re.compile(r"^\s*<think>(.*?)</think>\s*", re.S)


def build_request(name: str, messages: list[dict], tools: list[dict], max_tokens: int, sampling: dict, *,
                  max_tokens_field: str = "max_tokens", send_reasoning: bool = True) -> dict:
    """The request body for one turn.

    - `sampling` is sent as it is (temperature, top_p, and any server-specific keys the config adds).
    - The output limit goes in `max_tokens_field`: "max_tokens" for most servers, "max_completion_tokens" for
      APIs that refuse the older name.  The agent's per-turn limit always wins over one written in `sampling`.
    - Earlier replies keep their thinking in `reasoning_content` (the agent hands its own thinking back, as in the
      paper).  With send_reasoning=False it is left out, for providers that refuse that field.
    """
    body = {k: v for k, v in sampling.items() if k not in ("max_tokens", "max_completion_tokens")}
    sent = messages
    if not send_reasoning:
        sent = [{k: v for k, v in m.items() if k != "reasoning_content"} if m.get("role") == "assistant" else m
                for m in messages]
    body.update({"model": name, "messages": sent, "tools": tools, "tool_choice": "auto",
                 max_tokens_field: max_tokens})
    return body


def _text(value) -> str:
    """Message content as text: a string, null, or a list of parts ({"type": "text", "text": ...})."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in value)
    return str(value)


def parse_response(out: dict, step_hint: str = "") -> Reply:
    """One reply from the server's JSON.

    - An error the server reports inside a 200 response ({"error": ...}) is raised with the server's message.
    - Thinking is read from `reasoning_content` (SGLang, vLLM, Qwen and DeepSeek APIs) or `reasoning` (other vLLM
      versions, OpenRouter); if neither is there and the text starts with <think>...</think>, that part is taken
      as the thinking and removed from the text.  A model that returns no thinking gives None.
    - Tool-call arguments may come as JSON text or as an object; a missing call id is made up.
    - Missing usage counts are 0; the agent then estimates the next turn's input in full.
    """
    if not isinstance(out, dict):
        raise RuntimeError(f"model server returned something other than a JSON object: {str(out)[:300]}")
    if out.get("error") and not out.get("choices"):
        err = out["error"]
        raise RuntimeError(f"model server error: {err.get('message', err) if isinstance(err, dict) else err}"[:600])
    choices = out.get("choices") or []
    if not choices:
        raise RuntimeError(f"model server returned no choices: {json.dumps(out)[:300]}")
    choice = choices[0]
    msg = choice.get("message") or {}
    content = _text(msg.get("content"))
    reasoning = msg.get("reasoning_content")
    if reasoning is None:
        reasoning = msg.get("reasoning")
    reasoning = _text(reasoning) if reasoning is not None else None
    if not reasoning:
        found = THINK.match(content)
        if found:
            reasoning, content = found.group(1).strip(), content[found.end():]
    calls = []
    for i, c in enumerate(msg.get("tool_calls") or []):
        fn = c.get("function") or {}
        args = fn.get("arguments")
        if args is None or args == "":
            args = "{}"
        elif not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        calls.append(ToolCall(c.get("id") or f"call_{step_hint}{i}", fn.get("name", ""), args))
    usage = out.get("usage") or {}
    return Reply(content=content, reasoning=reasoning or None, tool_calls=calls,
                 finish_reason=choice.get("finish_reason") or "stop",
                 prompt_tokens=usage.get("prompt_tokens") or 0, completion_tokens=usage.get("completion_tokens") or 0)


class OpenAICompatible(Model):
    def __init__(self, base_url: str, model: str, sampling: dict, timeout: float = 3600.0,
                 api_key_env: str | None = None, max_tokens_field: str = "max_tokens", send_reasoning: bool = True):
        # 3600s: at ~60 tok/s a 65k-token generation takes ~18 minutes, and a timeout here is a
        # failure to report, never something to paper over by asking again
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.name = model
        self.sampling = dict(sampling)
        self.timeout = timeout
        if max_tokens_field not in ("max_tokens", "max_completion_tokens"):
            raise ValueError("model.max_tokens_field must be 'max_tokens' or 'max_completion_tokens'")
        self.max_tokens_field = max_tokens_field
        self.send_reasoning = send_reasoning
        self.calls = 0
        # a hosted API needs a key; the config names the environment variable holding it, so the key itself
        # is never written into the config or the run's copy of it
        self.api_key = None
        if api_key_env:
            self.api_key = os.environ.get(api_key_env)
            if not self.api_key:
                raise ValueError(f"environment variable {api_key_env} (model.api_key_env) is not set or empty")

    def reply(self, messages: list[dict], tools: list[dict], max_tokens: int) -> Reply:
        body = build_request(self.name, messages, tools, max_tokens, self.sampling,
                             max_tokens_field=self.max_tokens_field, send_reasoning=self.send_reasoning)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"model server said {exc.code}: {exc.read().decode(errors='replace')[:500]}") from exc
        try:
            out = json.loads(raw)
        except ValueError as exc:
            raise RuntimeError(f"model server returned non-JSON: {raw[:300]!r}") from exc
        self.calls += 1
        self.last_raw = out                       # for --check-model's report; the agent reads only the Reply
        return parse_response(out, f"{self.calls}_")


def make_model(cfg: dict):
    """The model a config's "model" block describes."""
    kind = cfg["kind"]
    if kind == "openai_compatible":
        return OpenAICompatible(cfg["base_url"], cfg["name"], cfg.get("sampling", {}),
                                timeout=cfg.get("timeout", 3600.0), api_key_env=cfg.get("api_key_env"),
                                max_tokens_field=cfg.get("max_tokens_field", "max_tokens"),
                                send_reasoning=cfg.get("send_reasoning", True))
    if kind == "scripted":
        from .scripted import Scripted
        return Scripted(cfg["turns"])
    raise ValueError(f"unknown model kind {kind!r}")
