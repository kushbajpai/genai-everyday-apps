"""LLM backends behind one Protocol.

* ``AnthropicBackend`` -- native tool calling against ``claude-opus-5-5`` via the
  official ``anthropic`` SDK.
* ``ScriptedBackend`` -- a deterministic fake that replays scripted turns (or
  raises scripted errors) and enforces the tool-use transcript protocol, so the
  agent loop can be tested offline exactly as the real API would judge it.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable, Sequence
from itertools import count
from typing import Any, Literal, Protocol, runtime_checkable

from .errors import (
    BackendError,
    FatalBackendError,
    RateLimitedError,
    ScriptExhaustedError,
    TransientBackendError,
)
from .logging_setup import log_event
from .messages import (
    ContentBlock,
    ModelRequest,
    ModelTurn,
    RedactedThinkingBlock,
    StopReason,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
    validate_transcript,
)

logger = logging.getLogger("m05.backend")

DEFAULT_MODEL = "claude-opus-5-5"
Effort = Literal["low", "medium", "high", "xhigh", "max"]
ThinkingDisplay = Literal["summarized", "omitted"]
_VALID_STOP: frozenset[str] = frozenset(
    {"end_turn", "tool_use", "max_tokens", "refusal", "pause_turn", "stop_sequence"}
)


@runtime_checkable
class LLMBackend(Protocol):
    """The only thing an agent knows about a model provider."""

    def complete(self, request: ModelRequest) -> ModelTurn:
        """Run one model turn. Raises ``BackendError`` subclasses on provider failure."""
        ...


# =========================================================================== Anthropic
class AnthropicBackend:
    """Native tool calling with the Anthropic Messages API.

    Request shape decisions (``claude-opus-5-5``):

    * ``tool_choice={"type": "auto"}`` -- forced ``any``/``tool`` returns 400 on this
      model; we steer with the system prompt and rely on ``strict: true`` tools.
    * ``thinking={"type": "adaptive", "display": "summarized"}`` -- thinking cannot be
      disabled on this model; ``summarized`` makes the "Thought" step loggable.
    * ``output_config={"effort": ...}`` -- the depth/cost dial (default ``medium``).
    * No ``temperature``/``top_p``/``top_k`` -- rejected with 400 on this model.
    * SDK ``max_retries=0`` -- the agent owns retries; stacking SDK retries on top of
      agent retries multiplies worst-case latency and hides rate-limit signals.
    """

    def __init__(
        self,
        *,
        client: Any | None = None,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 16_000,
        effort: Effort = "medium",
        thinking_display: ThinkingDisplay = "summarized",
        refusal_fallback: bool = True,
        timeout_s: float = 120.0,
    ) -> None:
        if client is None:
            import anthropic  # local import: offline tests never need the SDK configured

            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise FatalBackendError("ANTHROPIC_API_KEY is not set; use ScriptedBackend for offline runs")
            client = anthropic.Anthropic(max_retries=0, timeout=timeout_s)
        self._client = client
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self.thinking_display = thinking_display
        self.refusal_fallback = refusal_fallback

    def build_params(self, request: ModelRequest) -> dict[str, Any]:
        """Pure function from our request model to SDK kwargs (unit-testable)."""
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": request.system,
            "messages": [m.to_api() for m in request.messages],
            "thinking": {"type": "adaptive", "display": self.thinking_display},
            "output_config": {"effort": self.effort},
        }
        if request.tools:
            params["tools"] = request.tools
            params["tool_choice"] = {"type": "auto"}
        if self.refusal_fallback:
            # Server-side refusal fallback: the API reroutes a classifier refusal to a
            # suitable model instead of returning stop_reason="refusal".
            params["extra_headers"] = {"anthropic-beta": "server-side-fallback-2026-07-01"}
            params["extra_body"] = {"fallbacks": "default"}
        return params

    def complete(self, request: ModelRequest) -> ModelTurn:
        import anthropic

        params = self.build_params(request)
        try:
            response = self._client.messages.create(**params)
        except anthropic.RateLimitError as exc:
            raise RateLimitedError(str(exc), retry_after_s=_retry_after(exc)) from exc
        except anthropic.InternalServerError as exc:
            raise TransientBackendError(f"provider 5xx: {exc}") from exc
        except anthropic.APIStatusError as exc:
            if exc.status_code >= 500 or exc.status_code in (408, 409):
                raise TransientBackendError(f"provider HTTP {exc.status_code}: {exc}") from exc
            raise FatalBackendError(f"provider HTTP {exc.status_code}: {exc}") from exc
        except anthropic.APIConnectionError as exc:  # includes APITimeoutError
            raise TransientBackendError(f"connection failure: {exc}") from exc
        return self.parse_response(response)

    @staticmethod
    def parse_response(response: Any) -> ModelTurn:
        """Convert an SDK ``Message`` into a ``ModelTurn``, checking block types explicitly."""
        stop = getattr(response, "stop_reason", None)
        if stop not in _VALID_STOP:
            raise FatalBackendError(f"unexpected stop_reason {stop!r}")
        blocks: list[ContentBlock] = []
        for block in response.content:
            kind = getattr(block, "type", None)
            if kind == "text":
                blocks.append(TextBlock(text=block.text))
            elif kind == "thinking":
                blocks.append(ThinkingBlock(thinking=block.thinking or "", signature=block.signature))
            elif kind == "redacted_thinking":
                blocks.append(RedactedThinkingBlock(data=block.data))
            elif kind == "tool_use":
                raw_input = block.input if isinstance(block.input, dict) else {"__raw__": block.input}
                blocks.append(ToolUseBlock(id=block.id, name=block.name, input=dict(raw_input)))
            else:
                log_event(logger, "unhandled_block_type", logging.WARNING, block_type=kind)
        usage = getattr(response, "usage", None)
        return ModelTurn(
            content=blocks,
            stop_reason=stop,
            usage=Usage(
                input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
                output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            ),
            model=str(getattr(response, "model", "unknown")),
        )


def _retry_after(exc: Any) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    value = headers.get("retry-after")
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None


# =========================================================================== Scripted fake
ScriptStep = ModelTurn | BackendError | Callable[[ModelRequest], ModelTurn]

_ids = count(1)


def tool_call(name: str, input: dict[str, Any] | None = None, *, id: str | None = None) -> ToolUseBlock:
    """Build a ``tool_use`` block for scripts."""
    return ToolUseBlock(id=id or f"toolu_{next(_ids):04d}", name=name, input=input or {})


def thought(text: str) -> ThinkingBlock:
    """Build a summarised-thinking block for scripts."""
    return ThinkingBlock(thinking=text, signature="scripted-signature")


def turn(*blocks: ContentBlock | str, stop_reason: StopReason | None = None, output_tokens: int = 50) -> ModelTurn:
    """Build a scripted assistant turn. Strings become text blocks; stop_reason is inferred."""
    content: list[ContentBlock] = [TextBlock(text=b) if isinstance(b, str) else b for b in blocks]
    inferred: StopReason = "tool_use" if any(isinstance(b, ToolUseBlock) for b in content) else "end_turn"
    return ModelTurn(
        content=content,
        stop_reason=stop_reason or inferred,
        usage=Usage(input_tokens=100, output_tokens=output_tokens),
        model="scripted",
    )


class ScriptedBackend:
    """Replays a fixed script of turns, errors, or callables.

    Every request is validated with ``validate_transcript`` first, so a buggy loop
    (e.g. tool results split across messages) fails the test the same way the real
    API would fail it in production.
    """

    def __init__(self, script: Iterable[ScriptStep], *, enforce_protocol: bool = True) -> None:
        self._script: list[ScriptStep] = list(script)
        self._cursor = 0
        self.enforce_protocol = enforce_protocol
        self.requests: list[ModelRequest] = []

    @property
    def remaining(self) -> int:
        return len(self._script) - self._cursor

    def complete(self, request: ModelRequest) -> ModelTurn:
        if self.enforce_protocol:
            validate_transcript(request.messages)
        self.requests.append(request)
        if self._cursor >= len(self._script):
            raise ScriptExhaustedError(f"script exhausted after {len(self._script)} steps")
        step = self._script[self._cursor]
        self._cursor += 1
        if isinstance(step, BackendError):
            raise step
        if isinstance(step, ModelTurn):
            return step
        return step(request)


def last_tool_results(request: ModelRequest) -> Sequence[tuple[str, bool]]:
    """Helper for reactive script callables: (content, is_error) of the latest tool results."""
    last = request.messages[-1]
    return [(b.content, b.is_error) for b in last.content if isinstance(b, ToolResultBlock)]
