"""Provider-neutral conversation model, shaped like the Anthropic Messages API.

The agent loop only ever manipulates these Pydantic models. Backends translate
them to and from the wire format, which keeps the loop testable with a scripted
fake and keeps provider quirks in one place.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .errors import TranscriptProtocolError


class _Block(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TextBlock(_Block):
    type: Literal["text"] = "text"
    text: str


class ThinkingBlock(_Block):
    """Adaptive-thinking output. Must be replayed verbatim (signature included)."""

    type: Literal["thinking"] = "thinking"
    thinking: str
    signature: str


class RedactedThinkingBlock(_Block):
    type: Literal["redacted_thinking"] = "redacted_thinking"
    data: str


class ToolUseBlock(_Block):
    type: Literal["tool_use"] = "tool_use"
    id: str
    name: str
    input: dict[str, Any]


class ToolResultBlock(_Block):
    type: Literal["tool_result"] = "tool_result"
    tool_use_id: str
    content: str
    is_error: bool = False


ContentBlock = Annotated[
    TextBlock | ThinkingBlock | RedactedThinkingBlock | ToolUseBlock | ToolResultBlock,
    Field(discriminator="type"),
]

StopReason = Literal["end_turn", "tool_use", "max_tokens", "refusal", "pause_turn", "stop_sequence"]


class Message(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Literal["user", "assistant"]
    content: list[ContentBlock]

    @classmethod
    def user_text(cls, text: str) -> Message:
        return cls(role="user", content=[TextBlock(text=text)])

    def to_api(self) -> dict[str, Any]:
        """Wire representation. ``is_error`` is only sent when true."""
        blocks: list[dict[str, Any]] = []
        for block in self.content:
            data = block.model_dump()
            if isinstance(block, ToolResultBlock) and not block.is_error:
                data.pop("is_error")
            blocks.append(data)
        return {"role": self.role, "content": blocks}


class Usage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class ModelTurn(BaseModel):
    """One assistant response, normalised."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    content: list[ContentBlock]
    stop_reason: StopReason
    usage: Usage = Field(default_factory=Usage)
    model: str = "unknown"

    @property
    def tool_uses(self) -> list[ToolUseBlock]:
        return [b for b in self.content if isinstance(b, ToolUseBlock)]

    @property
    def text(self) -> str:
        return "\n".join(b.text for b in self.content if isinstance(b, TextBlock)).strip()

    @property
    def thoughts(self) -> list[str]:
        """Human-readable reasoning: summarised thinking plus any interleaved text."""
        out: list[str] = []
        for block in self.content:
            if isinstance(block, ThinkingBlock) and block.thinking.strip():
                out.append(block.thinking.strip())
            elif isinstance(block, TextBlock) and block.text.strip() and self.stop_reason == "tool_use":
                out.append(block.text.strip())
        return out

    def as_message(self) -> Message:
        """The assistant message to append to history: the FULL content, unmodified."""
        return Message(role="assistant", content=list(self.content))


class ModelRequest(BaseModel):
    """Everything a backend needs for one call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    system: str
    messages: list[Message]
    tools: list[dict[str, Any]]


def validate_transcript(messages: list[Message]) -> None:
    """Enforce the tool-use protocol the real API enforces with a 400.

    Rules checked:
    1. The conversation starts with a user message and roles alternate.
    2. Every ``tool_use`` in an assistant message is answered by a
       ``tool_result`` with the same id in the *immediately following* user
       message -- all of them in that one message, none missing, none extra.
    3. In that user message the ``tool_result`` blocks come before any text.
    """
    if not messages:
        raise TranscriptProtocolError("conversation is empty")
    if messages[0].role != "user":
        raise TranscriptProtocolError("conversation must start with a user message")
    for prev, cur in zip(messages, messages[1:], strict=False):
        if prev.role == cur.role:
            raise TranscriptProtocolError(f"two consecutive {cur.role} messages")
    for idx, msg in enumerate(messages):
        if msg.role == "user":
            has_results = any(isinstance(b, ToolResultBlock) for b in msg.content)
            prev_uses = idx > 0 and any(isinstance(b, ToolUseBlock) for b in messages[idx - 1].content)
            if has_results and not prev_uses:
                raise TranscriptProtocolError(f"message {idx} has tool_result blocks but no preceding tool_use")
            continue
        pending = {b.id for b in msg.content if isinstance(b, ToolUseBlock)}
        if not pending:
            continue
        if idx + 1 >= len(messages):
            # A trailing assistant tool_use turn is only legal mid-loop, never on send.
            raise TranscriptProtocolError(f"tool_use ids {sorted(pending)} have no tool_result message")
        reply = messages[idx + 1]
        answered: list[str] = []
        seen_text = False
        for block in reply.content:
            if isinstance(block, ToolResultBlock):
                if seen_text:
                    raise TranscriptProtocolError("tool_result blocks must precede text in the user message")
                answered.append(block.tool_use_id)
            elif isinstance(block, TextBlock):
                seen_text = True
        if len(answered) != len(set(answered)):
            raise TranscriptProtocolError("duplicate tool_result for the same tool_use_id")
        if set(answered) != pending:
            missing = sorted(pending - set(answered))
            extra = sorted(set(answered) - pending)
            raise TranscriptProtocolError(
                f"tool_result mismatch after message {idx}: missing={missing} unexpected={extra}"
            )
