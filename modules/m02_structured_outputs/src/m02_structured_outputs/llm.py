"""LLM boundary: a tiny Protocol, the Anthropic adapter, and a scripted fake.

Everything above this file (extractor, lab, tests) depends only on
``StructuredLLM``. That gives us three things:

* tests and offline labs inject ``ScriptedLLM`` and never touch the network;
* the adapter is the ONLY place that knows SDK types, block types and error classes;
* swapping providers or adding streaming changes one class, not the retry loop.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from collections.abc import Iterable, Sequence
from decimal import Decimal
from typing import Any, Final, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

DEFAULT_MODEL: Final[str] = "claude-opus-5-5"
INPUT_USD_PER_MTOK: Final[Decimal] = Decimal("4")
OUTPUT_USD_PER_MTOK: Final[Decimal] = Decimal("20")
SERVER_SIDE_FALLBACK_BETA: Final[str] = "server-side-fallback-2026-07-01"

MessageParam = dict[str, Any]


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> Decimal:
    """Cost at claude-opus-5-5 list prices ($4 / $20 per million tokens)."""
    cost = (Decimal(input_tokens) * INPUT_USD_PER_MTOK + Decimal(output_tokens) * OUTPUT_USD_PER_MTOK) / Decimal(
        1_000_000
    )
    return cost.quantize(Decimal("0.000001"))


class LLMResponse(BaseModel):
    """Provider-neutral view of one model turn."""

    model_config = ConfigDict(frozen=True)

    text: str = Field(description="Concatenation of all text blocks (the JSON payload under structured outputs).")
    stop_reason: str | None
    assistant_content: list[dict[str, Any]] = Field(
        default_factory=list, description="Raw content blocks, replayed unchanged in repair turns."
    )
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = DEFAULT_MODEL
    refusal_category: str | None = None


class LLMCallError(RuntimeError):
    """Transport/API failure. ``retryable`` tells the caller whether re-queueing can help."""

    def __init__(self, message: str, *, retryable: bool, status_code: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


@runtime_checkable
class StructuredLLM(Protocol):
    """One schema-constrained completion. Implementations must not retry semantically."""

    def complete(
        self,
        *,
        system: str,
        messages: Sequence[MessageParam],
        output_schema: dict[str, Any],
        max_tokens: int,
    ) -> LLMResponse: ...


class AnthropicStructuredLLM:
    """Claude adapter using native structured outputs (``output_config.format``).

    * ``thinking={"type": "adaptive"}``: Claude decides how much to reason before
      emitting JSON; ``effort`` scales that. Thinking blocks are kept in
      ``assistant_content`` so repair turns replay them unchanged.
    * No ``temperature``: sampling parameters are rejected on claude-opus-5-5.
    * ``server_side_fallback``: on a policy refusal the API retries on a
      server-chosen fallback model (beta). Disable it if your compliance rules
      pin a single model.
    * The SDK already retries 408/409/429/5xx with backoff (``max_retries``); we
      do NOT add another transport retry layer on top. Exhausted transport
      failures surface as ``LLMCallError`` and become retryable dead letters.
    """

    def __init__(
        self,
        client: Any | None = None,
        *,
        model: str = DEFAULT_MODEL,
        effort: str = "medium",
        server_side_fallback: bool = True,
        sdk_max_retries: int = 2,
        timeout_s: float = 120.0,
    ) -> None:
        if client is None:
            import anthropic  # imported lazily so offline code paths never need credentials

            if not os.environ.get("ANTHROPIC_API_KEY"):
                logger.warning("ANTHROPIC_API_KEY is not set; relying on other SDK credential sources")
            client = anthropic.Anthropic(max_retries=sdk_max_retries, timeout=timeout_s)
        self._client = client
        self._model = model
        self._effort = effort
        self._server_side_fallback = server_side_fallback

    def complete(
        self,
        *,
        system: str,
        messages: Sequence[MessageParam],
        output_schema: dict[str, Any],
        max_tokens: int,
    ) -> LLMResponse:
        import anthropic

        params: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": list(messages),
            "thinking": {"type": "adaptive"},
            "output_config": {
                "effort": self._effort,
                "format": {"type": "json_schema", "schema": output_schema},
            },
        }
        try:
            if self._server_side_fallback:
                response = self._client.beta.messages.create(
                    **params, betas=[SERVER_SIDE_FALLBACK_BETA], fallbacks="default"
                )
            else:
                response = self._client.messages.create(**params)
        except anthropic.BadRequestError as exc:
            # 400 = our request is wrong (schema too complex, invalid param). Never retry blindly.
            raise LLMCallError(f"request rejected: {exc.message}", retryable=False, status_code=400) from exc
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError) as exc:
            raise LLMCallError(f"non-retryable API error: {exc.message}", retryable=False, status_code=exc.status_code) from exc
        except anthropic.RateLimitError as exc:
            raise LLMCallError("rate limited after SDK retries", retryable=True, status_code=429) from exc
        except anthropic.APIStatusError as exc:
            raise LLMCallError(
                f"API error {exc.status_code}: {exc.message}", retryable=exc.status_code >= 500, status_code=exc.status_code
            ) from exc
        except anthropic.APIConnectionError as exc:  # includes APITimeoutError
            raise LLMCallError(f"connection failed: {exc}", retryable=True) from exc
        return self._to_llm_response(response)

    @staticmethod
    def _to_llm_response(response: Any) -> LLMResponse:
        text_parts: list[str] = []
        blocks: list[dict[str, Any]] = []
        for block in response.content:
            blocks.append(block.model_dump(mode="json", exclude_none=True))
            if block.type == "text":
                text_parts.append(block.text)
        stop_details = getattr(response, "stop_details", None)
        category = getattr(stop_details, "category", None) if stop_details is not None else None
        usage = response.usage
        return LLMResponse(
            text="".join(text_parts),
            stop_reason=response.stop_reason,
            assistant_content=blocks,
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            model=str(response.model),
            refusal_category=category,
        )


class ScriptedLLM:
    """Deterministic fake: returns queued responses (or raises queued exceptions) in order.

    Records a deep copy of every request so tests can assert on the exact repair
    prompt that was sent back to the "model".
    """

    def __init__(self, script: Iterable[LLMResponse | Exception]) -> None:
        self._script: list[LLMResponse | Exception] = list(script)
        self.calls: list[dict[str, Any]] = []

    @staticmethod
    def reply(text: str, *, stop_reason: str = "end_turn", refusal_category: str | None = None) -> LLMResponse:
        """Build a canned response; token usage is a deterministic ~4 chars/token estimate."""
        content = [{"type": "text", "text": text}] if text else []
        return LLMResponse(
            text=text,
            stop_reason=stop_reason,
            assistant_content=content,
            input_tokens=0,
            output_tokens=max(1, len(text) // 4) if text else 0,
            refusal_category=refusal_category,
        )

    @staticmethod
    def reply_json(payload: Any, **kwargs: Any) -> LLMResponse:
        return ScriptedLLM.reply(json.dumps(payload, separators=(",", ":")), **kwargs)

    @property
    def remaining(self) -> int:
        return len(self._script)

    def complete(
        self,
        *,
        system: str,
        messages: Sequence[MessageParam],
        output_schema: dict[str, Any],
        max_tokens: int,
    ) -> LLMResponse:
        self.calls.append(
            {
                "system": system,
                "messages": copy.deepcopy(list(messages)),
                "output_schema": output_schema,
                "max_tokens": max_tokens,
            }
        )
        if not self._script:
            raise LLMCallError("ScriptedLLM exhausted: more calls than scripted responses", retryable=False)
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        prompt_chars = len(system) + len(json.dumps(list(messages), default=str))
        return item.model_copy(update={"input_tokens": max(1, prompt_chars // 4)})
