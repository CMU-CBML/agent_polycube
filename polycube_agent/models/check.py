"""A two-request check of a model endpoint before a long run: `python run.py --check-model [MODEL.json]`.

Turn 1 sends a small picture and one tool and asks for the colour of the square through that tool.  Turn 2 sends
the tool's result back the way the agent does (with the model's thinking when send_reasoning is on) and asks for a
short answer.  The report says what came back and, for each problem found, which setting or function to change.
Passing it does not mean the model will build good polycubes; it means the run will not fail on the wire format.
"""

from __future__ import annotations

import base64
import io
import json

from PIL import Image, ImageDraw

from .openai_compatible import make_model

TOOL = {"type": "function", "function": {
    "name": "report_colour", "description": "Report the colour of the square in the picture.",
    "parameters": {"type": "object", "properties": {"colour": {"type": "string"}}, "required": ["colour"]}}}


def picture() -> dict:
    img = Image.new("RGB", (256, 256), "white")
    ImageDraw.Draw(img).rectangle((64, 64, 192, 192), fill=(220, 30, 30))
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}}


def where_thinking(raw: dict) -> str:
    msg = ((raw or {}).get("choices") or [{}])[0].get("message") or {}
    for field in ("reasoning_content", "reasoning"):
        if msg.get(field):
            return field
    text = msg.get("content") if isinstance(msg.get("content"), str) else ""
    return "<think> tags in the text" if text.lstrip().startswith("<think>") else "none returned"


def check(model_cfg: dict, max_tokens: int = 8192) -> dict:
    try:
        model = make_model(model_cfg)
    except (KeyError, ValueError) as exc:
        return {"endpoint": model_cfg.get("base_url"), "model": model_cfg.get("name"),
                "problems": [f"the model settings are not usable: {exc}"]}
    report = {"endpoint": getattr(model, "url", None), "model": getattr(model, "name", None), "problems": []}
    problems = report["problems"]
    messages = [{"role": "user", "content": [
        {"type": "text", "text": "What colour is the square in this picture? Answer by calling report_colour."},
        picture()]}]
    try:
        first = model.reply(messages, [TOOL], max_tokens)
    except Exception as exc:                                    # the report is the point; nothing is retried
        text = str(exc)
        report["turn_1"] = {"ok": False, "error": text[:600]}
        if "max_tokens" in text:
            problems.append('the server may want "max_tokens_field": "max_completion_tokens" in the model file')
        if any(w in text.lower() for w in ("unrecognized", "unknown", "unsupported", "not supported", "extra")):
            problems.append("a sampling key may not be accepted: keep only what the provider documents in sampling")
        if "401" in text or "403" in text:
            problems.append("authentication failed: check api_key_env and that the variable holds a valid key")
        if not problems:
            problems.append("the first request failed; the error above is the server's own message")
        return report
    raw = getattr(model, "last_raw", None)
    call = first.tool_calls[0] if first.tool_calls else None
    colour = ""
    if call:
        try:
            colour = str(json.loads(call.arguments).get("colour", ""))
        except (ValueError, AttributeError):
            problems.append(f"tool arguments are not a JSON object: {call.arguments[:200]!r} (see parse_response)")
    report["turn_1"] = {"ok": True, "finish_reason": first.finish_reason, "tool_called": bool(call),
                        "tool_name": call.name if call else None, "colour": colour,
                        "thinking": where_thinking(raw) if raw is not None else "unknown",
                        "usage": {"prompt_tokens": first.prompt_tokens, "completion_tokens": first.completion_tokens},
                        "text": first.content[:300]}
    if not call:
        problems.append("no tool call: the model or endpoint may not support tool calling (or ran out of tokens; "
                        f"finish_reason={first.finish_reason})")
        return report
    if "red" not in colour.lower():
        problems.append(f"the colour came back as {colour!r}, not red: the model may not see images")
    if not (first.prompt_tokens and first.completion_tokens):
        problems.append("no usage counts: the run still works, estimating every turn's input in full (more cautious)")
    turn = {"role": "assistant", "content": first.content,
            "tool_calls": [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                           for c in first.tool_calls]}
    if first.reasoning:
        turn["reasoning_content"] = first.reasoning
    messages += [turn] + [{"role": "tool", "tool_call_id": c.id, "content": json.dumps({"ok": True})}
                          for c in first.tool_calls]
    messages.append({"role": "user", "content": [{"type": "text", "text": "Reply with the single word: done."}]})
    try:
        second = model.reply(messages, [TOOL], max_tokens)
        report["turn_2"] = {"ok": True, "finish_reason": second.finish_reason, "text": second.content[:200],
                            "thinking_sent_back": bool(first.reasoning and getattr(model, "send_reasoning", True))}
    except Exception as exc:
        text = str(exc)
        report["turn_2"] = {"ok": False, "error": text[:600]}
        if first.reasoning and getattr(model, "send_reasoning", True) and "reason" in text.lower():
            problems.append('the server refused the thinking sent back with the tool result: set '
                            '"send_reasoning": false in the model file (the paper\'s runs send it back)')
        else:
            problems.append("the second turn (a tool result sent back) failed; see the server's message")
    return report
