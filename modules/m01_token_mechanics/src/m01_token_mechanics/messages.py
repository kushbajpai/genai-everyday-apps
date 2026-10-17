"""Typed Pydantic v2 models for the Anthropic Messages API wire format.

These models are shared by the raw HTTP client (``client.py``), the token
calculator (``token_calculator.py``) and the context-budgeting middleware
(``budget.py``). They mirror the JSON the API accepts and returns, so
``model_dump(exclude_none=True)`` produces a payload you can POST verbatim.
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "ContentBlock",
    "Message",
    "MessageResponse",
    "RedactedThinkingBlock",
    "ResponseBlock",
    "TextBlock",
    "ThinkingBlock",
    "ToolResultBlock",
    "ToolUseBlock",
    "UnknownBlock",
    "Usage",
    "canonical_json",
]


def canonical_json(value: Any) -> str:
    """Serialize ``value`` the same way every time (sorted keys, compact separators).

    Token estimates of tool inputs must be stable across runs, otherwise the
    same conversation could be pruned differently on two calls.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class TextBlock(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["text"] = "text"
    text: str


class ToolUseBlock(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["tool_use"] = "tool_use"
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    input: dict[str, Any] = Field(default_factory=dict)


class ToolResultBlock(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["tool_result"] = "tool_result"
    tool_use_id: str = Field(min_length=1)
    content: str | list[TextBlock] = ""
    is_error: bool | None = None

    def text_parts(self) -> list[str]:
        if isinstance(self.content, str):
            return [self.content]
        return [block.text for block in self.content]


ContentBlock = Annotated[
    TextBlock | ToolUseBlock | ToolResultBlock,
    Field(discriminator="type"),
]


class Message(BaseModel):
    """One conversation turn as sent in the ``messages`` array."""

    model_config = ConfigDict(frozen=True)

    role: Literal["user", "assistant"]
    content: str | list[ContentBlock]

    def blocks(self) -> list[TextBlock | ToolUseBlock | ToolResultBlock]:
        """Normalize shorthand string content to a single text block."""
        if isinstance(self.content, str):
            return [TextBlock(text=self.content)]
        return list(self.content)

    def tool_use_ids(self) -> list[str]:
        return [b.id for b in self.blocks() if isinstance(b, ToolUseBlock)]

    def tool_result_ids(self) -> list[str]:
        return [b.tool_use_id for b in self.blocks() if isinstance(b, ToolResultBlock)]


class ThinkingBlock(BaseModel):
    type: Literal["thinking"] = "thinking"
    thinking: str = ""
    signature: str = ""


class RedactedThinkingBlock(BaseModel):
    type: Literal["redacted_thinking"] = "redacted_thinking"
    data: str = ""


class UnknownBlock(BaseModel):
    """Forward-compatible catch-all: the API may add new block types at any time."""

    model_config = ConfigDict(extra="allow")

    type: str


ResponseBlock = Annotated[
    TextBlock | ToolUseBlock | ThinkingBlock | RedactedThinkingBlock | UnknownBlock,
    Field(union_mode="left_to_right"),
]


class Usage(BaseModel):
    model_config = ConfigDict(extra="allow")

    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None


class MessageResponse(BaseModel):
    """A completed (non-streaming or fully accumulated streaming) response."""

    model_config = ConfigDict(extra="allow")

    id: str
    type: Literal["message"] = "message"
    role: Literal["assistant"] = "assistant"
    model: str
    content: list[ResponseBlock] = Field(default_factory=list)
    stop_reason: str | None = None
    stop_sequence: str | None = None
    usage: Usage = Field(default_factory=Usage)

    @property
    def text(self) -> str:
        """Concatenate only ``text`` blocks; thinking and tool blocks are skipped."""
        return "".join(b.text for b in self.content if isinstance(b, TextBlock))
