"""LLM access behind a single Protocol with structured outputs everywhere.

Every LLM call in this module returns a validated Pydantic object. That makes
the pipeline's control flow (refuse? which chunks were cited?) depend on typed
fields rather than on regexes over free text.

* :class:`AnthropicLLM` - Claude (``claude-opus-5-5``) via ``messages.parse``.
* :class:`ScriptedLLM` - returns queued responses; records every call (tests).
* :class:`~m04_enterprise_rag.heuristic_llm.HeuristicLLM` - deterministic
  offline stand-in that actually reads the prompt (labs).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from .errors import LLMError

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "claude-opus-5-5"
#: USD per million tokens for claude-opus-5-5.
INPUT_PRICE_PER_MTOK = 4.0
OUTPUT_PRICE_PER_MTOK = 20.0

Effort = Literal["low", "medium", "high", "xhigh", "max"]


@runtime_checkable
class LLMClient(Protocol):
    """Generate an instance of ``schema`` from a system + user prompt."""

    def generate(self, *, system: str, prompt: str, schema: type[T], max_tokens: int = 2048) -> T: ...


@dataclass
class UsageTracker:
    """Accumulates token usage and estimated cost across calls."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, input_tokens: int, output_tokens: int) -> None:
        self.calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens

    @property
    def cost_usd(self) -> float:
        return round(
            self.input_tokens / 1e6 * INPUT_PRICE_PER_MTOK + self.output_tokens / 1e6 * OUTPUT_PRICE_PER_MTOK, 6
        )


class AnthropicLLM:
    """Claude with structured outputs (``client.messages.parse(output_format=Schema)``).

    API facts encoded here (claude-opus-5-5):

    * no ``temperature``/``top_p``/``top_k`` - they are rejected with a 400;
    * depth is controlled with ``output_config={"effort": ...}``; extraction and
      judging tasks are well served by ``"low"``;
    * ``stop_reason`` must be checked before trusting content: ``refusal`` and
      ``max_tokens`` both mean the parsed object is absent or incomplete.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        effort: Effort | None = "low",
        adaptive_thinking: bool = False,
        client: Any | None = None,
        max_retries: int = 3,
        timeout_s: float = 120.0,
    ) -> None:
        if client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover
                raise LLMError("the 'anthropic' package is required for AnthropicLLM") from exc
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise LLMError("ANTHROPIC_API_KEY is not set; use offline mode or export the key")
            client = anthropic.Anthropic(max_retries=max_retries, timeout=timeout_s)
        self._client = client
        self.model = model
        self.effort = effort
        self.adaptive_thinking = adaptive_thinking
        self.usage = UsageTracker()

    def generate(self, *, system: str, prompt: str, schema: type[T], max_tokens: int = 2048) -> T:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_format": schema,
        }
        if self.effort is not None:
            kwargs["output_config"] = {"effort": self.effort}
        if self.adaptive_thinking:
            kwargs["thinking"] = {"type": "adaptive"}
        try:
            response = self._client.messages.parse(**kwargs)
        except Exception as exc:  # anthropic.APIError and transport errors
            status = getattr(exc, "status_code", None)
            raise LLMError(f"Claude call failed ({type(exc).__name__}, status={status}): {exc}") from exc

        usage = getattr(response, "usage", None)
        if usage is not None:
            self.usage.add(int(getattr(usage, "input_tokens", 0)), int(getattr(usage, "output_tokens", 0)))
        stop_reason = getattr(response, "stop_reason", None)
        if stop_reason == "refusal":
            raise LLMError(f"Claude refused the {schema.__name__} request")
        if stop_reason == "max_tokens":
            raise LLMError(f"{schema.__name__} output truncated at max_tokens={max_tokens}; raise the limit")
        parsed = getattr(response, "parsed_output", None)
        if parsed is None:
            block_types = [getattr(b, "type", "?") for b in getattr(response, "content", [])]
            raise LLMError(f"no parsed {schema.__name__} in response (stop={stop_reason}, blocks={block_types})")
        if not isinstance(parsed, schema):
            raise LLMError(f"expected {schema.__name__}, got {type(parsed).__name__}")
        logger.debug("claude %s ok: usage=%s", schema.__name__, usage)
        return parsed


@dataclass(frozen=True)
class LLMCall:
    system: str
    prompt: str
    schema: str


ScriptedResponse = BaseModel | Exception | Callable[[str, type[BaseModel]], BaseModel]


@dataclass
class ScriptedLLM:
    """Replays a queue of responses in order and records every call.

    A queued item may be a model instance, an exception to raise, or a
    callable ``(prompt, schema) -> instance`` for prompt-dependent replies.
    """

    responses: list[ScriptedResponse] = field(default_factory=list)
    calls: list[LLMCall] = field(default_factory=list)

    def generate(self, *, system: str, prompt: str, schema: type[T], max_tokens: int = 2048) -> T:
        self.calls.append(LLMCall(system=system, prompt=prompt, schema=schema.__name__))
        if not self.responses:
            raise LLMError(f"ScriptedLLM has no response queued for {schema.__name__}")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        result = item(prompt, schema) if callable(item) and not isinstance(item, BaseModel) else item
        if not isinstance(result, schema):
            raise LLMError(f"ScriptedLLM expected to return {schema.__name__}, queued {type(result).__name__}")
        return result
