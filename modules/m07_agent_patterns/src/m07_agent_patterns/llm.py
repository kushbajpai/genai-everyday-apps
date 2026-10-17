"""Provider-agnostic structured-output LLM interface.

Every agent role in this module (planner, coder, critic, analyst, evaluator,
synthesizer) talks to a model through :class:`StructuredLLM`: a single method
that takes a role name, a system prompt, a user prompt and a Pydantic model,
and returns a *validated instance of that model*. Two implementations ship:

* :class:`AnthropicStructuredLLM` - the production adapter around
  ``client.messages.parse(..., output_format=Model)`` for ``claude-opus-5-5``.
* :class:`ScriptedLLM` - a deterministic fake with per-role response queues,
  used by the test-suite and by the offline labs.
"""

from __future__ import annotations

import logging
import os
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
INPUT_USD_PER_MTOK = 4.0
OUTPUT_USD_PER_MTOK = 20.0

Effort = Literal["low", "medium", "high", "xhigh", "max"]
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Base class for every failure an agent may want to handle or degrade on."""


class LLMTransportError(LLMError):
    """Network / HTTP / rate-limit failure after the SDK's own retries."""


class LLMRefusalError(LLMError):
    """The model declined the request (``stop_reason == "refusal"``)."""


class LLMTruncatedError(LLMError):
    """Output hit ``max_tokens`` - the JSON is incomplete and must not be trusted."""


class LLMOutputError(LLMError):
    """The response could not be parsed/validated into the requested model."""


class ScriptExhaustedError(RuntimeError):
    """A :class:`ScriptedLLM` was asked for more responses than were scripted.

    Deliberately *not* an :class:`LLMError`: agents degrade gracefully on
    ``LLMError``, and a mis-written test script must fail loudly instead.
    """


class StructuredLLM(Protocol):
    """The only surface agents depend on."""

    def generate(self, *, role: str, system: str, prompt: str, output_model: type[T]) -> T:
        """Return an instance of ``output_model`` produced for ``role``."""
        ...


@dataclass
class UsageLedger:
    """Token and cost accounting per role (pricing for claude-opus-5-5)."""

    input_tokens: dict[str, int] = field(default_factory=dict)
    output_tokens: dict[str, int] = field(default_factory=dict)
    calls: dict[str, int] = field(default_factory=dict)

    def record(self, role: str, input_tokens: int, output_tokens: int) -> None:
        self.input_tokens[role] = self.input_tokens.get(role, 0) + input_tokens
        self.output_tokens[role] = self.output_tokens.get(role, 0) + output_tokens
        self.calls[role] = self.calls.get(role, 0) + 1

    @property
    def total_cost_usd(self) -> float:
        tokens_in = sum(self.input_tokens.values())
        tokens_out = sum(self.output_tokens.values())
        return tokens_in / 1e6 * INPUT_USD_PER_MTOK + tokens_out / 1e6 * OUTPUT_USD_PER_MTOK


class AnthropicStructuredLLM:
    """Structured outputs over the Anthropic Messages API.

    Notes on ``claude-opus-5-5`` that shape this adapter:

    * ``temperature``/``top_p``/``top_k`` are rejected, so none are sent.
    * Reasoning depth is controlled with ``output_config={"effort": ...}``;
      ``messages.parse`` merges the JSON-schema ``format`` into that dict.
    * ``stop_reason`` is checked *before* trusting ``parsed_output``.
    """

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 16_000,
        default_effort: Effort = "medium",
        effort_by_role: Mapping[str, Effort] | None = None,
        adaptive_thinking: bool = True,
        client: Any | None = None,
        max_retries: int = 3,
        timeout_s: float = 180.0,
    ) -> None:
        if client is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise LLMError("ANTHROPIC_API_KEY is not set; use --mode offline or export a key.")
            import anthropic

            client = anthropic.Anthropic(max_retries=max_retries, timeout=timeout_s)
        self._client = client
        self._model = model
        self._max_tokens = max_tokens
        self._default_effort: Effort = default_effort
        self._effort_by_role: dict[str, Effort] = dict(effort_by_role or {})
        self._adaptive_thinking = adaptive_thinking
        self.usage = UsageLedger()

    def generate(self, *, role: str, system: str, prompt: str, output_model: type[T]) -> T:
        import anthropic

        effort = self._effort_by_role.get(role, self._default_effort)
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_format": output_model,
            "output_config": {"effort": effort},
        }
        if self._adaptive_thinking:
            kwargs["thinking"] = {"type": "adaptive"}

        logger.debug("LLM call role=%s model=%s effort=%s schema=%s", role, self._model, effort, output_model.__name__)
        try:
            response = self._client.messages.parse(**kwargs)
        except ValidationError as exc:
            raise LLMOutputError(f"[{role}] response failed {output_model.__name__} validation: {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMTransportError(f"[{role}] HTTP {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMTransportError(f"[{role}] connection failure: {exc}") from exc

        usage = getattr(response, "usage", None)
        if usage is not None:
            self.usage.record(role, int(usage.input_tokens), int(usage.output_tokens))

        if response.stop_reason == "refusal":
            raise LLMRefusalError(f"[{role}] model refused the request")
        if response.stop_reason == "max_tokens":
            raise LLMTruncatedError(f"[{role}] output truncated at max_tokens={self._max_tokens}")

        parsed = response.parsed_output
        if parsed is None:
            raise LLMOutputError(f"[{role}] no parsed {output_model.__name__} in response")
        if not isinstance(parsed, output_model):
            try:
                parsed = output_model.model_validate(parsed)
            except ValidationError as exc:
                raise LLMOutputError(f"[{role}] {exc}") from exc
        return parsed


@dataclass(frozen=True)
class ScriptedRequest:
    """One recorded call to :class:`ScriptedLLM` (tests assert on these)."""

    role: str
    system: str
    prompt: str
    output_model: type[BaseModel]


Responder = BaseModel | BaseException | Callable[[ScriptedRequest], BaseModel]


class ScriptedLLM:
    """Deterministic fake: one FIFO queue of responses per role.

    A queue item can be a ready model instance, an exception to raise
    (e.g. ``LLMTransportError`` to exercise degradation paths), or a callable
    that builds the response from the request (useful for assertions on the
    prompt content).
    """

    def __init__(self, script: Mapping[str, Sequence[Responder]]) -> None:
        self._queues: dict[str, deque[Responder]] = {role: deque(items) for role, items in script.items()}
        self.calls: list[ScriptedRequest] = []

    def generate(self, *, role: str, system: str, prompt: str, output_model: type[T]) -> T:
        request = ScriptedRequest(role=role, system=system, prompt=prompt, output_model=output_model)
        self.calls.append(request)
        queue = self._queues.get(role)
        if not queue:
            raise ScriptExhaustedError(f"no scripted response left for role {role!r}")
        item = queue.popleft()
        if isinstance(item, BaseException):
            raise item
        result = item if isinstance(item, BaseModel) else item(request)
        if not isinstance(result, output_model):
            raise TypeError(
                f"script for role {role!r} returned {type(result).__name__}, expected {output_model.__name__}"
            )
        return result.model_copy(deep=True)

    def remaining(self) -> dict[str, int]:
        return {role: len(queue) for role, queue in self._queues.items()}

    def calls_for(self, role: str) -> list[ScriptedRequest]:
        return [call for call in self.calls if call.role == role]
