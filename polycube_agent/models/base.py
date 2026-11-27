"""What an agent needs from a model: send the conversation and the tools, get one reply back."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str            # JSON text, exactly as the model wrote it


@dataclass
class Reply:
    content: str
    reasoning: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"          # "stop", "tool_calls", or "length" (cut off by max_tokens)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class Model:
    """Subclasses implement `reply`.  `messages` and `tools` are in the OpenAI chat format."""

    name = "model"

    def reply(self, messages: list[dict], tools: list[dict], max_tokens: int) -> Reply:
        raise NotImplementedError
