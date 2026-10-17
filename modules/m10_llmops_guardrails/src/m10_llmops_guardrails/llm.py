"""Provider-neutral LLM interface, token economics and the Anthropic adapter.

Everything above this file (agent, judge, gateway) talks to :class:`LLMClient`, a
``typing.Protocol``. Tests inject deterministic fakes (see :mod:`.fakes`); production
injects :class:`AnthropicLLM`. The adapter is the only place that knows the wire format
of the Anthropic Messages API.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from .errors import LLMError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from opentelemetry.sdk.trace import TracerProvider

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
PROVIDER_NAME = "anthropic"

# Pricing for claude-opus-5-5 (USD per 1M tokens).
INPUT_USD_PER_MTOK = 4.0
OUTPUT_USD_PER_MTOK = 20.0

Effort = Literal["low", "medium", "high", "xhigh", "max"]


def cost_usd(input_tokens: int, output_tokens: int) -> float:
    """Dollar cost of one call at claude-opus-5-5 list prices."""
    return input_tokens * INPUT_USD_PER_MTOK / 1_000_000 + output_tokens * OUTPUT_USD_PER_MTOK / 1_000_000


def estimate_tokens(text: str) -> int:
    """Cheap pre-flight token estimate (~4 characters per token for English).

    Claude's tokenizer is not public, so this is an *estimate* used only for budget
    reservations and input-size limits. Use ``POST /v1/messages/count_tokens`` when you
    need an exact count, and always reconcile budgets against ``response.usage``.
    """
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


class ToolCall(BaseModel):
    """A tool invocation requested by the model."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ChatMessage(BaseModel):
    """Provider-neutral chat message.

    ``role="tool"`` carries one tool result; the adapter converts it to an Anthropic
    ``tool_result`` block inside a user turn.
    """

    role: Literal["user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    is_error: bool = False


class ToolSpec(BaseModel):
    """A tool definition exposed to the model."""

    name: str
    description: str
    input_schema: dict[str, Any]


class LLMRequest(BaseModel):
    """Everything needed for one model call."""

    system: str
    messages: list[ChatMessage]
    tools: list[ToolSpec] = Field(default_factory=list)
    model: str = DEFAULT_MODEL
    max_tokens: int = Field(default=1024, ge=1, le=128_000)
    effort: Effort | None = None
    response_schema: dict[str, Any] | None = None


class LLMResponse(BaseModel):
    """Normalised model response."""

    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    stop_reason: str = "end_turn"
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = DEFAULT_MODEL
    response_id: str | None = None

    @property
    def cost_usd(self) -> float:
        return cost_usd(self.input_tokens, self.output_tokens)


@runtime_checkable
class LLMClient(Protocol):
    """The only LLM surface the rest of the package depends on."""

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Run one model call. Implementations raise :class:`LLMError` on failure."""
        ...


class AnthropicLLM:
    """:class:`LLMClient` backed by the official ``anthropic`` SDK (Messages API).

    Notes on ``claude-opus-5-5`` that shape this adapter:

    * ``temperature``/``top_p``/``top_k`` are rejected with a 400, so they are never sent.
    * Forced ``tool_choice`` (``any``/``tool``) is rejected; we use ``{"type": "auto"}``
      and mark every tool ``strict: true`` so arguments match the schema.
    * ``content`` is a list of typed blocks; we branch on ``block.type``.
    * ``stop_reason`` is checked: ``refusal`` and ``max_tokens`` are surfaced, not hidden.

    The SDK ships its own OpenTelemetry instrumentation (one ``CLIENT`` span per API
    call, ``gen_ai.*`` attributes, configured with the ``open_telemetry=`` client option
    or ``ANTHROPIC_OPEN_TELEMETRY*`` env vars). Our agent already emits a ``chat`` span
    per call, so by default we disable the SDK spans to avoid double counting tokens in
    dashboards. Pass ``sdk_tracing=True`` (and the same ``tracer_provider``) to get the
    SDK's HTTP-level span nested *under* our ``chat`` span instead.
    """

    def __init__(
        self,
        client: Any | None = None,
        *,
        model: str = DEFAULT_MODEL,
        sdk_tracing: bool = False,
        tracer_provider: TracerProvider | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 2,
    ) -> None:
        self.model = model
        if client is not None:
            self._client = client
            return
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise LLMError("ANTHROPIC_API_KEY is not set; use a fake LLM for offline runs")
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - dependency is in requirements.txt
            raise LLMError("the 'anthropic' package is not installed") from exc

        otel_option: Any
        if sdk_tracing:
            otel_option = {"tracer_provider": tracer_provider} if tracer_provider is not None else {}
        else:
            otel_option = False
        self._client = anthropic.Anthropic(timeout=timeout_s, max_retries=max_retries, open_telemetry=otel_option)

    @staticmethod
    def _to_wire_messages(messages: list[ChatMessage]) -> list[dict[str, Any]]:
        """Convert neutral messages to Anthropic format, merging consecutive tool results."""
        wire: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id,
                    "content": msg.content,
                    "is_error": msg.is_error,
                }
                if wire and wire[-1]["role"] == "user" and isinstance(wire[-1]["content"], list):
                    wire[-1]["content"].append(block)
                else:
                    wire.append({"role": "user", "content": [block]})
            elif msg.role == "assistant" and msg.tool_calls:
                content: list[dict[str, Any]] = []
                if msg.content:
                    content.append({"type": "text", "text": msg.content})
                content.extend(
                    {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments} for c in msg.tool_calls
                )
                wire.append({"role": "assistant", "content": content})
            else:
                wire.append({"role": msg.role, "content": msg.content})
        return wire

    def complete(self, request: LLMRequest) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": request.model or self.model,
            "max_tokens": request.max_tokens,
            "system": request.system,
            "messages": self._to_wire_messages(request.messages),
        }
        if request.tools:
            kwargs["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.input_schema, "strict": True}
                for t in request.tools
            ]
            kwargs["tool_choice"] = {"type": "auto"}
        output_config: dict[str, Any] = {}
        if request.effort is not None:
            output_config["effort"] = request.effort
        if request.response_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": request.response_schema}
        if output_config:
            kwargs["output_config"] = output_config

        try:
            import anthropic

            api_errors: tuple[type[BaseException], ...] = (anthropic.APIError,)
        except ImportError:  # pragma: no cover - injected test clients
            api_errors = ()
        try:
            raw = self._client.messages.create(**kwargs)
        except api_errors as exc:  # type: ignore[misc]
            status = getattr(exc, "status_code", None)
            retryable = status in (408, 429, 500, 502, 503, 529) or status is None
            logger.warning("anthropic call failed status=%s retryable=%s", status, retryable)
            raise LLMError(f"anthropic API error: {exc}", status_code=status, retryable=retryable) from exc

        return self._from_wire_response(raw, fallback_model=kwargs["model"])

    @staticmethod
    def _from_wire_response(raw: Any, *, fallback_model: str) -> LLMResponse:
        texts: list[str] = []
        calls: list[ToolCall] = []
        for block in getattr(raw, "content", []) or []:
            block_type = getattr(block, "type", None)
            if block_type == "text":
                texts.append(block.text)
            elif block_type == "tool_use":
                calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input or {})))
            # thinking / redacted_thinking / server tool blocks are deliberately ignored here.
        stop_reason = getattr(raw, "stop_reason", None) or "end_turn"
        if stop_reason == "max_tokens":
            logger.warning("response truncated at max_tokens; output may be incomplete")
        if stop_reason == "refusal":
            logger.info("model refused the request")
        usage = getattr(raw, "usage", None)
        return LLMResponse(
            text="".join(texts),
            tool_calls=calls,
            stop_reason=stop_reason,
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            model=getattr(raw, "model", None) or fallback_model,
            response_id=getattr(raw, "id", None),
        )
