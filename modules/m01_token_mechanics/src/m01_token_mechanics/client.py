"""Raw Anthropic Messages API client over ``httpx`` -- no SDK, no framework.

Why write this when the official ``anthropic`` SDK exists? Because you cannot
operate what you do not understand. This client shows every moving part the
SDK hides: headers, JSON payload, status-code taxonomy, retry/backoff with
``retry-after``, timeouts per phase, SSE parsing, and timing capture for TTFT.
In production you would normally use the SDK; you will debug it with this
mental model.

All I/O dependencies (HTTP transport, clock, sleep, RNG) are injectable so the
test-suite drives the client fully offline with ``httpx.MockTransport``.
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from types import TracebackType
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .messages import Message, MessageResponse
from .sse import MessageAccumulator, ServerSentEvent, SSEDecoder
from .token_calculator import TimingMarks

__all__ = [
    "API_VERSION",
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "AnthropicHTTPClient",
    "APIStatusError",
    "AnthropicError",
    "Clock",
    "ConfigurationError",
    "MessagesRequest",
    "RetryExhaustedError",
    "RetryPolicy",
    "SamplingParams",
    "StreamResult",
    "TransportError",
]

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.anthropic.com"
API_VERSION = "2023-06-01"
DEFAULT_MODEL = "claude-opus-5-5"

#: Models known to reject temperature/top_p/top_k with HTTP 400.
MODELS_WITHOUT_SAMPLING_PARAMS: frozenset[str] = frozenset({"claude-opus-5-5"})


class Clock(Protocol):
    def __call__(self) -> float: ...


# ---------------------------------------------------------------------- errors
class AnthropicError(RuntimeError):
    """Base class for every error raised by this client."""


class ConfigurationError(AnthropicError):
    """Missing API key or an invalid request caught before it hits the wire."""


class TransportError(AnthropicError):
    """Network-level failure (DNS, TLS, connection reset, timeout)."""


class APIStatusError(AnthropicError):
    """The API answered with a non-2xx status."""

    def __init__(self, status_code: int, error_type: str, message: str,
                 request_id: str | None = None, retry_after: float | None = None) -> None:
        super().__init__(f"HTTP {status_code} {error_type}: {message} (request_id={request_id})")
        self.status_code = status_code
        self.error_type = error_type
        self.message = message
        self.request_id = request_id
        self.retry_after = retry_after


class RetryExhaustedError(AnthropicError):
    """Every attempt failed with a retryable error."""

    def __init__(self, attempts: int, last_error: Exception) -> None:
        super().__init__(f"gave up after {attempts} attempts: {last_error}")
        self.attempts = attempts
        self.last_error = last_error


# -------------------------------------------------------------------- request
class SamplingParams(BaseModel):
    """Legacy sampling knobs; only valid on models that still accept them."""

    model_config = ConfigDict(frozen=True)

    temperature: float | None = Field(default=None, ge=0.0, le=1.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1)


class MessagesRequest(BaseModel):
    """Body of ``POST /v1/messages`` (and, minus ``max_tokens``, of count_tokens)."""

    model: str = DEFAULT_MODEL
    max_tokens: int = Field(default=1024, ge=1, le=128_000)
    messages: list[Message] = Field(min_length=1)
    system: str | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: dict[str, Any] | None = None
    thinking: dict[str, Any] | None = None
    output_config: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    stop_sequences: list[str] | None = None
    sampling: SamplingParams | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def _reject_unsupported_sampling(self) -> MessagesRequest:
        if self.sampling is not None and self.model in MODELS_WITHOUT_SAMPLING_PARAMS:
            # Fail fast locally instead of burning a round-trip on a guaranteed 400.
            raise ValueError(
                f"{self.model} rejects temperature/top_p/top_k; steer behaviour with "
                "the prompt and output_config.effort instead"
            )
        return self

    def to_payload(self, *, stream: bool = False, for_count: bool = False) -> dict[str, Any]:
        body = self.model_dump(mode="json", exclude_none=True)
        if self.sampling is not None:
            body.update(self.sampling.model_dump(exclude_none=True))
        if for_count:
            # count_tokens accepts the same shape minus generation-only fields.
            for key in ("max_tokens", "metadata", "stop_sequences", "temperature", "top_p", "top_k"):
                body.pop(key, None)
        elif stream:
            body["stream"] = True
        return body


class RetryPolicy(BaseModel):
    """Exponential backoff with full jitter, honouring ``retry-after``."""

    model_config = ConfigDict(frozen=True)

    max_retries: int = Field(default=4, ge=0, le=10)
    base_delay_s: float = Field(default=0.5, gt=0)
    max_delay_s: float = Field(default=20.0, gt=0)
    retry_statuses: frozenset[int] = frozenset({408, 409, 429, 500, 502, 503, 504, 529})

    def delay(self, attempt: int, retry_after: float | None, rng: random.Random) -> float:
        """Seconds to wait before retry number ``attempt`` (0-based)."""
        if retry_after is not None:
            return min(max(retry_after, 0.0), self.max_delay_s)
        ceiling = min(self.max_delay_s, self.base_delay_s * (2 ** attempt))
        return rng.uniform(0.0, ceiling)


class StreamResult(BaseModel):
    """Everything a caller needs after a streamed generation."""

    message: MessageResponse
    timing: TimingMarks
    attempts: int
    event_count: int


def _parse_retry_after(headers: httpx.Headers) -> float | None:
    # Prefer the millisecond variant when present, fall back to seconds.
    for name, scale in (("retry-after-ms", 1000.0), ("retry-after", 1.0)):
        raw = headers.get(name)
        if raw is None:
            continue
        try:
            return float(raw) / scale
        except ValueError:
            logger.debug("unparseable %s header: %r", name, raw)
    return None


def _error_from_response(response: httpx.Response, body: bytes) -> APIStatusError:
    error_type, message = "api_error", body.decode("utf-8", errors="replace")[:500]
    try:
        parsed = json.loads(body)
        err = parsed.get("error", {}) if isinstance(parsed, dict) else {}
        error_type = str(err.get("type", error_type))
        message = str(err.get("message", message))
    except ValueError:
        pass
    return APIStatusError(
        response.status_code,
        error_type,
        message,
        request_id=response.headers.get("request-id"),
        retry_after=_parse_retry_after(response.headers),
    )


# --------------------------------------------------------------------- client
class AnthropicHTTPClient(AbstractContextManager["AnthropicHTTPClient"]):
    """Synchronous raw-HTTP client for the Messages and count_tokens endpoints."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout: httpx.Timeout | None = None,
        retry: RetryPolicy | None = None,
        transport: httpx.BaseTransport | None = None,
        clock: Clock = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ConfigurationError("ANTHROPIC_API_KEY is not set")
        self._retry = retry or RetryPolicy()
        self._clock = clock
        self._sleep = sleep
        self._rng = rng or random.Random()
        # Separate phase timeouts: connecting should fail fast, but a long
        # generation legitimately waits between SSE chunks while the model thinks.
        self._http = httpx.Client(
            base_url=base_url,
            timeout=timeout or httpx.Timeout(connect=5.0, read=120.0, write=10.0, pool=5.0),
            transport=transport,
            headers={
                "x-api-key": key,
                "anthropic-version": API_VERSION,
                "content-type": "application/json",
                "accept": "application/json",
            },
        )

    # -- lifecycle
    def close(self) -> None:
        self._http.close()

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 tb: TracebackType | None) -> None:
        self.close()

    # -- retry core
    def _with_retries(self, op_name: str, attempt_fn: Callable[[], Any]) -> tuple[Any, int]:
        last_error: Exception | None = None
        total = self._retry.max_retries + 1
        for attempt in range(total):
            retry_after: float | None = None
            try:
                return attempt_fn(), attempt + 1
            except APIStatusError as exc:
                if exc.status_code not in self._retry.retry_statuses:
                    raise
                last_error = exc
                retry_after = exc.retry_after
            except httpx.TimeoutException as exc:
                last_error = TransportError(f"timeout during {op_name}: {exc!r}")
            except httpx.TransportError as exc:
                last_error = TransportError(f"transport failure during {op_name}: {exc!r}")
            if attempt + 1 < total:
                wait = self._retry.delay(attempt, retry_after, self._rng)
                logger.warning("%s attempt %d/%d failed (%s); retrying in %.2fs",
                               op_name, attempt + 1, total, last_error, wait)
                self._sleep(wait)
        assert last_error is not None
        raise RetryExhaustedError(total, last_error)

    def _raise_for_status(self, response: httpx.Response, body: bytes) -> None:
        if response.is_success:
            return
        raise _error_from_response(response, body)

    # -- endpoints
    def create_message(self, request: MessagesRequest) -> MessageResponse:
        """Non-streaming ``POST /v1/messages``."""
        def attempt() -> MessageResponse:
            response = self._http.post("/v1/messages", json=request.to_payload())
            self._raise_for_status(response, response.content)
            return MessageResponse.model_validate(response.json())

        result, _ = self._with_retries("create_message", attempt)
        return result

    def count_tokens(self, request: MessagesRequest) -> int:
        """Exact input-token count from ``POST /v1/messages/count_tokens``."""
        def attempt() -> int:
            response = self._http.post("/v1/messages/count_tokens",
                                       json=request.to_payload(for_count=True))
            self._raise_for_status(response, response.content)
            return int(response.json()["input_tokens"])

        result, _ = self._with_retries("count_tokens", attempt)
        return result

    def iter_events(self, request: MessagesRequest) -> Iterator[ServerSentEvent]:
        """Low-level: yield raw SSE events of one streamed request (no retries)."""
        with self._http.stream("POST", "/v1/messages", json=request.to_payload(stream=True),
                               headers={"accept": "text/event-stream"}) as response:
            if not response.is_success:
                self._raise_for_status(response, response.read())
            decoder = SSEDecoder()
            for chunk in response.iter_bytes():
                yield from decoder.feed(chunk)
            yield from decoder.flush()

    def stream_message(
        self,
        request: MessagesRequest,
        on_text: Callable[[str], None] | None = None,
    ) -> StreamResult:
        """Stream a generation, firing ``on_text`` per text delta, and time it.

        Retries cover only failures *before the first event* (connect errors,
        429/5xx status). Once tokens have been delivered to ``on_text`` a blind
        retry would duplicate output on screen, so mid-stream failures propagate.
        """
        def attempt() -> StreamResult:
            marks = TimingMarks(request_start=self._clock())
            acc = MessageAccumulator()
            count = 0
            try:
                for event in self.iter_events(request):
                    count += 1
                    now = self._clock()
                    if marks.first_byte is None:
                        marks.first_byte = now
                    text = acc.apply(event)
                    if event.event == "content_block_delta" and marks.first_token is None:
                        marks.first_token = now
                    if text and marks.first_text is None:
                        marks.first_text = now
                    if text and on_text is not None:
                        on_text(text)
            except httpx.HTTPError as exc:
                if count == 0:
                    raise  # nothing delivered yet: safe for _with_retries to retry
                # Our own TransportError is not retried by _with_retries.
                raise TransportError(f"stream broke after {count} events: {exc!r}") from exc
            marks.end = self._clock()
            return StreamResult(message=acc.result(), timing=marks, attempts=0, event_count=count)

        result, attempts = self._with_retries("stream_message", attempt)
        return result.model_copy(update={"attempts": attempts})
