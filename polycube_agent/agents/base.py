"""The tool-calling loop every agent in this project runs.

    send the conversation and the tools  ->  the model replies
    reply has tool calls                 ->  run each on the workspace, send the results back, repeat
    reply has none                       ->  that reply is the agent's answer

What the loop guards against, each seen in real runs:
  thinking cut off by max_tokens before any call     -> ends as "cut_off", never taken as an answer
  the prompt outgrowing the context                  -> ends as "context_full"
  the same call made again and again                 -> warned at the 3rd, ended as "stuck" at the 6th
  a tool used more often than the config allows      -> refused with the reason
The model's thinking is sent back with its turn: Qwen3.8's template otherwise renders the turn with an
empty think block, as if it had not thought, and the model starts over.

Everything sent and received is appended to trajectory.jsonl in the run directory.
"""

from __future__ import annotations

import base64
import io
import json
import time
from collections import Counter
from dataclasses import dataclass

from PIL import Image

from polycube_agent.models.base import Model
from polycube_agent.tools.registry import Result, load
from polycube_agent.agents.token_budget import input_reserve, validate_image_policy


@dataclass
class Outcome:
    status: str          # done | cut_off | context_full | max_steps | stuck | call_failed
    answer: str
    steps: int
    tool_counts: dict


def image_part(path, max_side: int) -> dict:
    img = Image.open(path).convert("RGB")
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}}


class ToolAgent:
    """One agent: a role name, a model, a set of tools, and limits.  Roles subclass this (see partitioner.py)."""

    role = "agent"

    def __init__(self, model: Model, ws, tools: list[str], limits: dict, tool_options: dict | None = None):
        self.model, self.ws = model, ws
        self.tools = {name: load(name) for name in tools}
        self.tool_options = tool_options or {}               # per tool, set by the stage's config
        # budgets shared by several tools, e.g. {"measure": {"tools": ["section", "check_height"], "max": 20}}
        self.shared = limits.get("shared", {})
        self.max_steps = limits.get("max_steps", 40)
        self.max_tokens = limits.get("max_tokens", 32768)
        self.context_length = limits.get("context_length", 131072)
        self.image_max = limits.get("image_max", 1344)
        self.per_tool = limits.get("per_tool", {})          # e.g. {"cut": 16, "build": 8}
        self.last_prompt = self.last_written = 0            # carried across a resume, see run()
        self.accounted_messages = 0
        self.context_reserve = limits.get("context_reserve", 4000)
        self.image_token_reserve = limits.get("image_token_reserve", 16384)
        self.image_token_policy = limits.get("image_token_policy")
        validate_image_policy(self.image_token_policy)
        if (self.context_length <= 0 or self.max_tokens <= 0 or
                self.context_reserve < 0 or self.image_token_reserve <= 0):
            raise ValueError("invalid context/output/reserve limits")
        self.log = ws.root / "trajectory.jsonl"

    # -- recording -------------------------------------------------------------------------------------
    def record(self, kind: str, **data) -> None:
        with self.log.open("a") as f:
            f.write(json.dumps({"t": time.time(), "agent": self.role, "kind": kind, **data}, ensure_ascii=False) + "\n")
        self.ws.put("trajectory.jsonl", "program", "agents.base", data=None)

    # -- the loop --------------------------------------------------------------------------------------
    def run(self, task: str, attach: list[str] = (), *, resume: bool = False) -> Outcome:
        content = [{"type": "text", "text": task}] + [image_part(self.ws.get(a), self.image_max) for a in attach]
        messages = self.messages if resume else []
        messages.append({"role": "user", "content": content})
        self.messages = messages
        schemas = [t.schema(self.tool_options.get(name, {})) for name, t in self.tools.items()]
        self.record("start", tools=list(self.tools), attach=list(attach), task_chars=len(task))
        counts: Counter = self.counts if resume else Counter()
        self.counts = counts
        last_call, repeats = None, 0
        # a resumed run keeps talking to the same conversation, so the room left must carry over too;
        # starting it at zero asked for the whole budget against a 93k prompt and the server refused
        # the call outright
        last_prompt = self.last_prompt if resume else 0
        last_written = self.last_written if resume else 0
        accounted = self.accounted_messages if resume else 0

        for step in range(1, self.max_steps + 1):
            estimate_details = {}
            if last_prompt:
                # The server counted the previous prompt; completion usage covers the appended assistant
                # turn. Only tool results/images or the new resume message remain unaccounted for.
                extra = input_reserve(messages[accounted:], self.image_token_reserve,
                                      self.image_token_policy, estimate_details)
                occupied = last_prompt + last_written + max(self.context_reserve, extra)
                basis = "previous_usage_plus_pending_estimate"
            else:
                # First call, or missing usage: estimate the WHOLE request rather than treating it as
                # empty or reusing stale usage. This includes tool schemas and retained reasoning.
                occupied = input_reserve({"messages": messages, "tools": schemas},
                                         self.image_token_reserve, self.image_token_policy,
                                         estimate_details) + self.context_reserve
                basis = "full_input_estimate"
            remaining = self.context_length - occupied
            budget = min(self.max_tokens, remaining)
            self.record("budget", step=step, context_length=self.context_length,
                        occupied_estimate=occupied, remaining=remaining, max_tokens=max(0, budget),
                        basis=basis, previous_prompt_tokens=last_prompt,
                        previous_completion_tokens=last_written,
                        input_estimate=estimate_details, image_token_policy=self.image_token_policy)
            if budget <= 0:
                self.record("context_full", step=step, error="no output room under the input estimate")
                return Outcome("context_full", "", step - 1, dict(counts))
            try:
                reply = self.model.reply(messages, schemas, budget)
            except (RuntimeError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                if "context" in str(exc).lower() or "too long" in str(exc).lower():
                    self.record("context_full", step=step, error=str(exc)[:400])
                    return Outcome("context_full", "", step, dict(counts))
                self.record("call_failed", step=step, error=str(exc)[:500])
                return Outcome("call_failed", "", step, dict(counts))
            # Missing either usage count invalidates the incremental estimate; recount all retained
            # messages conservatively next time. Never use an older prompt count for a newer turn.
            last_prompt = reply.prompt_tokens if reply.prompt_tokens > 0 and reply.completion_tokens > 0 else 0
            last_written = reply.completion_tokens or 0
            self.last_prompt, self.last_written = last_prompt, last_written
            self.record("reply", step=step, content=reply.content, reasoning=reply.reasoning,
                        calls=[(c.name, c.arguments) for c in reply.tool_calls], finish=reply.finish_reason,
                        prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens)

            turn = {"role": "assistant", "content": reply.content}
            if reply.reasoning:
                turn["reasoning_content"] = reply.reasoning
            if reply.tool_calls:
                turn["tool_calls"] = [{"id": c.id, "type": "function",
                                       "function": {"name": c.name, "arguments": c.arguments}} for c in reply.tool_calls]
            messages.append(turn)
            accounted = self.accounted_messages = len(messages)

            if not reply.tool_calls:
                if reply.finish_reason == "length":
                    self.record("cut_off", step=step, max_tokens=budget)
                    return Outcome("cut_off", reply.content, step, dict(counts))
                return Outcome("done", reply.content, step, dict(counts))

            images: list[str] = []
            for call in reply.tool_calls:
                # judged before the tool runs, so a call that is refused never acts: the same tool, the same
                # arguments (as parsed, not as typed) and the same state it reads mean the same answer
                here = self.call_key(call)
                repeats = repeats + 1 if here == last_call else 0
                last_call = here
                if repeats >= 2:
                    result = Result({"ok": False, "kind": "repeated", "error": f"you have made this exact call "
                                     f"{repeats + 1} times on the same state and the answer will not change; do "
                                     "something different or give your answer"})
                else:
                    result = self.call(call, counts)
                self.record("tool", step=step, name=call.name, arguments=call.arguments, result=result.data,
                            images=result.images)
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": json.dumps(result.data, ensure_ascii=False)})
                images += result.images
            if images:
                messages.append({"role": "user", "content": [{"type": "text", "text": "Pictures returned by the tools above, in order:"}]
                                 + [image_part(self.ws.get(n), self.image_max) for n in images]})
            if repeats >= 5:
                self.record("stuck", step=step, call=last_call[0])
                return Outcome("stuck", "", step, dict(counts))
        return Outcome("max_steps", "", self.max_steps, dict(counts))

    def call_key(self, call) -> tuple:
        try:
            args = json.dumps(json.loads(call.arguments or "{}"), sort_keys=True)
        except json.JSONDecodeError:
            args = call.arguments
        tool = self.tools.get(call.name)
        import fnmatch
        patterns = tool.state_files if tool else ()
        state = tuple((f, rec.get("sha256")) for f, rec in sorted(self.ws.manifest.items())
                      if any(fnmatch.fnmatchcase(f, pattern) for pattern in patterns))
        return call.name, args, state

    def call(self, call, counts: Counter) -> Result:
        tool = self.tools.get(call.name)
        if tool is None:
            return Result({"ok": False, "error": f"no tool {call.name!r}; tools here: {', '.join(self.tools)}"})
        try:
            args = json.loads(call.arguments or "{}")
        except json.JSONDecodeError as exc:
            return Result({"ok": False, "error": f"arguments are not valid JSON: {exc}"})
        if not isinstance(args, dict):
            return Result({"ok": False, "error": "arguments must be a JSON object"})
        args = {k: v for k, v in args.items() if not str(k).startswith("_")}   # options come from the config only
        limit = self.per_tool.get(call.name)
        if limit is not None and counts[call.name] >= limit:
            return Result({"ok": False, "error": f"{call.name} may be used at most {limit} times in this run"})
        groups = [(g, spec) for g, spec in self.shared.items() if call.name in spec["tools"]]
        for g, spec in groups:
            used = sum(counts[t] for t in spec["tools"])
            if used >= spec["max"]:
                return Result({"ok": False, "error": spec.get("message", f"the {g} budget ({spec['max']} calls of "
                                                                        f"{', '.join(spec['tools'])}) is used up")})
        counts[call.name] += 1
        try:
            result = tool.run(self.ws, _options=self.tool_options.get(call.name, {}), **args)
        except (TypeError, ValueError, KeyError) as exc:
            return Result({"ok": False, "error": f"bad arguments for {call.name}: {exc}"})
        if result.budget_exempt:
            counts[call.name] -= 1
        for g, spec in groups:
            result.data[f"{g}_used"] = f"{sum(counts[t] for t in spec['tools'])}/{spec['max']}"
        return result
