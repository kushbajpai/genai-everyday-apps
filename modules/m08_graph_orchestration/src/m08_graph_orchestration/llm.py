"""Structured-output LLM interface, the Anthropic implementation, and a scripted fake.

Graph nodes never import the ``anthropic`` SDK directly. They depend on the
:class:`StructuredLLM` protocol -- "give me an instance of this Pydantic model"
-- so tests and offline labs inject deterministic fakes and the graph logic is
exercised without network access or an API key.
"""

from __future__ import annotations

import logging
import os
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from .errors import TransientError

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "claude-opus-5-5"
Effort = Literal["low", "medium", "high", "xhigh", "max"]

# USD per 1M tokens for claude-opus-5-5 (used for cost logging only).
INPUT_USD_PER_MTOK = 4.0
OUTPUT_USD_PER_MTOK = 20.0


class LLMError(Exception):
    """The model call completed but produced no usable structured output."""


class LLMRefusalError(LLMError):
    """``stop_reason == "refusal"`` -- do not retry the same prompt; escalate."""


class LLMTruncatedError(LLMError):
    """``stop_reason == "max_tokens"`` -- the JSON is incomplete; raise max_tokens."""


class TransientLLMError(TransientError):
    """Rate limit, overload, timeout or 5xx. Safe to retry with backoff."""


@runtime_checkable
class StructuredLLM(Protocol):
    """Anything that can turn (system, user) into a validated Pydantic object."""

    def parse(self, *, system: str, user: str, schema: type[T], max_tokens: int = 1024) -> T: ...


class AnthropicStructuredLLM:
    """``StructuredLLM`` backed by ``client.messages.parse`` (structured outputs).

    Notes for ``claude-opus-5-5``:
    * no ``temperature``/``top_p``/``top_k`` (the API rejects them) -- determinism
      comes from the schema and the prompt, and classification is validated anyway;
    * depth is controlled with ``output_config={"effort": ...}``; classifiers
      are cheap, latency-sensitive calls so we default to ``"low"``.
    """

    def __init__(
        self,
        client: Any | None = None,
        *,
        model: str = DEFAULT_MODEL,
        effort: Effort = "low",
        timeout_s: float = 60.0,
    ) -> None:
        if client is None:
            import anthropic  # imported lazily so offline users never need credentials

            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise LLMError("ANTHROPIC_API_KEY is not set; use an offline fake or export the key")
            client = anthropic.Anthropic(max_retries=2, timeout=timeout_s)
        self._client = client
        self._model = model
        self._effort = effort

    def parse(self, *, system: str, user: str, schema: type[T], max_tokens: int = 1024) -> T:
        import anthropic

        try:
            response = self._client.messages.parse(
                model=self._model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_format=schema,
                output_config={"effort": self._effort},
            )
        except (anthropic.RateLimitError, anthropic.APITimeoutError, anthropic.APIConnectionError) as exc:
            raise TransientLLMError(f"transient Anthropic error: {exc}") from exc
        except anthropic.APIStatusError as exc:
            if exc.status_code >= 500:
                raise TransientLLMError(f"Anthropic server error {exc.status_code}: {exc}") from exc
            raise LLMError(f"Anthropic request rejected ({exc.status_code}): {exc}") from exc

        usage = getattr(response, "usage", None)
        if usage is not None:
            cost = usage.input_tokens * INPUT_USD_PER_MTOK / 1e6 + usage.output_tokens * OUTPUT_USD_PER_MTOK / 1e6
            logger.info(
                "llm schema=%s in=%d out=%d cost=$%.5f stop=%s",
                schema.__name__, usage.input_tokens, usage.output_tokens, cost, response.stop_reason,
            )
        if response.stop_reason == "refusal":
            raise LLMRefusalError(f"model refused to produce {schema.__name__}")
        if response.stop_reason == "max_tokens":
            raise LLMTruncatedError(f"output for {schema.__name__} truncated at max_tokens={max_tokens}")
        parsed = response.parsed_output
        if parsed is None:
            raise LLMError(f"no parsed {schema.__name__} in response (stop_reason={response.stop_reason})")
        if not isinstance(parsed, schema):
            parsed = schema.model_validate(parsed)
        return parsed


@dataclass(frozen=True, slots=True)
class LLMCall:
    system: str
    user: str
    schema: type[BaseModel]


class ScriptedLLM:
    """Deterministic fake: returns queued responses (or raises queued exceptions) in order.

    Responses may also be callables ``(user_prompt) -> BaseModel`` for
    prompt-dependent behaviour. Every call is recorded in ``calls`` so tests
    can assert on prompts (e.g. "the reviewer's feedback reached the planner").
    """

    def __init__(self, responses: Iterable[BaseModel | Exception | Callable[[str], BaseModel]]) -> None:
        self._queue: deque[BaseModel | Exception | Callable[[str], BaseModel]] = deque(responses)
        self.calls: list[LLMCall] = []

    def parse(self, *, system: str, user: str, schema: type[T], max_tokens: int = 1024) -> T:
        self.calls.append(LLMCall(system, user, schema))
        if not self._queue:
            raise LLMError(f"ScriptedLLM exhausted (requested {schema.__name__})")
        item = self._queue.popleft()
        if isinstance(item, Exception):
            raise item
        result = item(user) if callable(item) and not isinstance(item, BaseModel) else item
        if not isinstance(result, schema):
            raise LLMError(f"ScriptedLLM returned {type(result).__name__}, caller expected {schema.__name__}")
        return result
