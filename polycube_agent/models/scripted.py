"""A stand-in model that plays back a fixed script, so the whole pipeline can be tested without a GPU.

The script is a list of turns; each turn is either {"call": name, "args": {...}} (possibly a list of them)
or {"say": text}, which ends the run.  It never looks at what the tools returned.
"""

from __future__ import annotations

import json

from .base import Model, Reply, ToolCall


class Scripted(Model):
    name = "scripted"

    def __init__(self, turns: list):
        self.turns = list(turns)
        self.n = 0

    def reply(self, messages: list[dict], tools: list[dict], max_tokens: int) -> Reply:
        if not self.turns:
            return Reply(content="(script ended)", reasoning=None)
        turn = self.turns.pop(0)
        if "say" in turn:
            return Reply(content=turn["say"], reasoning="scripted")
        calls = turn["call"] if isinstance(turn["call"], list) else [turn]
        out = []
        for c in calls:
            self.n += 1
            out.append(ToolCall(f"call_{self.n}", c["call"], json.dumps(c.get("args", {}))))
        return Reply(content="", reasoning="scripted", tool_calls=out, finish_reason="tool_calls")
