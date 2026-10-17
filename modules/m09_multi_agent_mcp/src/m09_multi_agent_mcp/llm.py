"""LLM access layer shared by every agent in this module.

Every agent talks to the model through the :class:`StructuredLLM` protocol, so the
production implementation (:class:`AnthropicStructuredLLM`) and the offline test
double (:class:`ScriptedLLM`) are interchangeable.  Agents never see an SDK object:
they ask for a Pydantic model and get a validated instance back, or a typed error.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeVar

from pydantic import BaseModel

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
Effort = Literal["low", "medium", "high", "xhigh", "max"]
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The model call failed in a way the caller may want to handle (retry, degrade, abort)."""


class LLMRefusalError(LLMError):
    """The model declined the request (``stop_reason == "refusal"``)."""


class LLMTruncatedError(LLMError):
    """The response hit ``max_tokens`` before the structured output was complete."""


class StructuredLLM(Protocol):
    """The only model interface agents depend on.

    ``agent`` identifies the caller; production code uses it for logging and
    per-agent configuration, scripted fakes use it to pick the right script.
    """

    def generate(self, *, agent: str, system: str, prompt: str, schema: type[T]) -> T: ...


class AnthropicStructuredLLM:
    """Production :class:`StructuredLLM` backed by the official ``anthropic`` SDK.

    * ``client.beta.messages.parse(..., output_format=Schema)`` constrains decoding to
      the Pydantic schema and returns ``parsed_output``.
    * Adaptive thinking with an explicit ``effort`` (``claude-opus-5-5`` defaults to
      ``medium``; sampling parameters such as ``temperature`` are rejected by this
      model, so they are never sent).
    * Server-side refusal fallbacks (``fallbacks="default"``) are enabled by default;
      pass ``enable_fallbacks=False`` to opt out.
    """

    FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(
        self,
        client: Any | None = None,
        *,
        model: str = DEFAULT_MODEL,
        effort: Effort = "medium",
        max_tokens: int = 16_000,
        enable_fallbacks: bool = True,
    ) -> None:
        if client is None:
            import anthropic  # imported lazily so offline code paths never need credentials

            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY (or an ant auth profile)
        self._client = client
        self._model = model
        self._effort: Effort = effort
        self._max_tokens = max_tokens
        self._enable_fallbacks = enable_fallbacks

    def generate(self, *, agent: str, system: str, prompt: str, schema: type[T]) -> T:
        import anthropic

        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_format": schema,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self._effort},
        }
        if self._enable_fallbacks:
            kwargs["betas"] = [self.FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        logger.debug("llm.generate agent=%s schema=%s", agent, schema.__name__)
        try:
            response = self._client.beta.messages.parse(**kwargs)
        except anthropic.RateLimitError as exc:
            raise LLMError(f"[{agent}] rate limited by the API: {exc}") from exc
        except anthropic.BadRequestError as exc:
            raise LLMError(f"[{agent}] request rejected (400) - fix the request, do not retry: {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"[{agent}] API returned HTTP {exc.status_code}: {exc}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"[{agent}] could not reach the API: {exc}") from exc

        stop_reason = getattr(response, "stop_reason", None)
        if stop_reason == "refusal":
            raise LLMRefusalError(f"[{agent}] model refused the request")
        if stop_reason == "max_tokens":
            raise LLMTruncatedError(f"[{agent}] output truncated at max_tokens={self._max_tokens}")
        parsed = getattr(response, "parsed_output", None)
        if parsed is None:
            raise LLMError(f"[{agent}] response carried no parsed {schema.__name__} (stop_reason={stop_reason})")
        if not isinstance(parsed, schema):
            raise LLMError(f"[{agent}] expected {schema.__name__}, got {type(parsed).__name__}")
        return parsed


ScriptStep = BaseModel | Callable[[str], BaseModel] | Exception


@dataclass(frozen=True)
class LLMCall:
    """One recorded call to a :class:`ScriptedLLM` (for assertions in tests)."""

    agent: str
    system: str
    prompt: str
    schema: str


class ScriptExhaustedError(LLMError):
    """A scripted agent was called more times than its script allows."""


class ScriptedLLM:
    """Deterministic offline :class:`StructuredLLM`.

    ``script`` maps an agent name to an ordered list of steps.  A step is either a
    ready-made Pydantic instance, a callable ``prompt -> instance`` (lets a fake react
    to what it was shown), or an exception instance to raise (to simulate API errors).
    Thread-safe because the swarm supervisor runs agents on worker threads.
    """

    def __init__(self, script: Mapping[str, Sequence[ScriptStep]]) -> None:
        self._queues: dict[str, deque[ScriptStep]] = {name: deque(steps) for name, steps in script.items()}
        self._lock = threading.Lock()
        self.calls: list[LLMCall] = []

    def remaining(self, agent: str) -> int:
        with self._lock:
            return len(self._queues.get(agent, ()))

    def calls_for(self, agent: str) -> list[LLMCall]:
        with self._lock:
            return [call for call in self.calls if call.agent == agent]

    def generate(self, *, agent: str, system: str, prompt: str, schema: type[T]) -> T:
        with self._lock:
            self.calls.append(LLMCall(agent=agent, system=system, prompt=prompt, schema=schema.__name__))
            queue = self._queues.get(agent)
            if not queue:
                raise ScriptExhaustedError(f"no scripted response left for agent {agent!r}")
            step = queue.popleft()
        if isinstance(step, Exception):
            raise step
        result = step(prompt) if callable(step) and not isinstance(step, BaseModel) else step
        if not isinstance(result, schema):
            raise TypeError(f"script for {agent!r} produced {type(result).__name__}, expected {schema.__name__}")
        return result
