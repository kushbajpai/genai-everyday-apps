"""Deterministic token, cost and latency accounting.

* Token counts: exact via ``/v1/messages/count_tokens`` when an API-backed
  counter is available, otherwise a local tokenizer estimate (tiktoken or the
  local BPE) plus explicit per-message framing overhead.
* Cost: computed with ``Decimal`` from a ``ModelPricing`` table so that
  ``$4 / 1M`` times 1,234 tokens is exactly ``0.004936`` -- no float drift in
  invoices or dashboards.
* Latency: TTFT, decode time, output tokens/sec and end-to-end throughput from
  monotonic timestamps captured by the streaming client.

Every function is pure given its inputs, which is what makes this module
testable to the microsecond.
"""

from __future__ import annotations

import logging
import math
from decimal import ROUND_HALF_UP, Decimal
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from .messages import Message, TextBlock, ToolResultBlock, ToolUseBlock, Usage, canonical_json
from .tokenizers import Tokenizer

if TYPE_CHECKING:
    from .client import MessagesRequest

__all__ = [
    "OPUS_5_5_PRICING",
    "CostBreakdown",
    "ExactTokenCounter",
    "GenerationReport",
    "LatencyMetrics",
    "ModelPricing",
    "PreflightEstimate",
    "TimingMarks",
    "TokenCalculator",
    "TokenCount",
    "compute_cost",
    "compute_latency",
]

logger = logging.getLogger(__name__)

_MILLION = Decimal(1_000_000)
_USD_QUANTUM = Decimal("0.000001")


class ModelPricing(BaseModel):
    """Per-model price sheet. Cache multipliers apply to the base input price."""

    model_config = ConfigDict(frozen=True)

    model: str
    input_usd_per_mtok: Decimal
    output_usd_per_mtok: Decimal
    cache_write_multiplier: Decimal = Decimal("1.25")
    cache_read_multiplier: Decimal = Decimal("0.1")
    context_window: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)


OPUS_5_5_PRICING = ModelPricing(
    model="claude-opus-5-5",
    input_usd_per_mtok=Decimal("4"),
    output_usd_per_mtok=Decimal("20"),
    context_window=1_000_000,
    max_output_tokens=128_000,
)


class TokenCount(BaseModel):
    tokens: int = Field(ge=0)
    method: Literal["exact", "estimate"]
    backend: str


class CostBreakdown(BaseModel):
    input_usd: Decimal
    output_usd: Decimal
    cache_write_usd: Decimal
    cache_read_usd: Decimal
    total_usd: Decimal


class TimingMarks(BaseModel):
    """Monotonic timestamps (seconds, e.g. ``time.perf_counter()``) of one request."""

    request_start: float
    first_byte: float | None = None
    first_token: float | None = None  # first content_block_delta of any kind
    first_text: float | None = None  # first visible text delta
    end: float | None = None


class LatencyMetrics(BaseModel):
    ttft_s: float | None = Field(description="request start -> first content delta")
    time_to_first_text_s: float | None
    total_s: float
    decode_s: float | None = Field(description="first token -> end")
    output_tokens_per_s: float | None = Field(description="decode-phase speed")
    end_to_end_tokens_per_s: float = Field(description="output tokens / total wall time")


class PreflightEstimate(BaseModel):
    input: TokenCount
    max_output_tokens: int
    worst_case_cost: CostBreakdown
    context_utilization: float = Field(description="(input + max_tokens) / context window")
    fits_context: bool


class GenerationReport(BaseModel):
    model: str
    usage: Usage
    cost: CostBreakdown
    latency: LatencyMetrics | None
    context_utilization: float


def _usd(tokens: int, per_mtok: Decimal, multiplier: Decimal = Decimal(1)) -> Decimal:
    return (Decimal(tokens) * per_mtok * multiplier / _MILLION).quantize(_USD_QUANTUM, ROUND_HALF_UP)


def compute_cost(usage: Usage, pricing: ModelPricing) -> CostBreakdown:
    """Exact USD cost of one response's ``usage`` block.

    ``input_tokens`` from the API already *excludes* cache reads and writes,
    so the three input buckets are disjoint and simply add up.
    """
    input_usd = _usd(usage.input_tokens, pricing.input_usd_per_mtok)
    output_usd = _usd(usage.output_tokens, pricing.output_usd_per_mtok)
    write_usd = _usd(usage.cache_creation_input_tokens or 0, pricing.input_usd_per_mtok,
                     pricing.cache_write_multiplier)
    read_usd = _usd(usage.cache_read_input_tokens or 0, pricing.input_usd_per_mtok,
                    pricing.cache_read_multiplier)
    return CostBreakdown(
        input_usd=input_usd,
        output_usd=output_usd,
        cache_write_usd=write_usd,
        cache_read_usd=read_usd,
        total_usd=input_usd + output_usd + write_usd + read_usd,
    )


def compute_latency(marks: TimingMarks, output_tokens: int) -> LatencyMetrics:
    """Derive latency metrics from timestamps; raises if the request never finished."""
    if marks.end is None:
        raise ValueError("timing marks have no end timestamp")
    total = marks.end - marks.request_start
    if total < 0:
        raise ValueError("end precedes request_start; use a monotonic clock")
    ttft = None if marks.first_token is None else marks.first_token - marks.request_start
    ttfx = None if marks.first_text is None else marks.first_text - marks.request_start
    decode = None if marks.first_token is None else marks.end - marks.first_token
    # The first token arrives at TTFT; the remaining (n - 1) tokens are produced
    # during the decode window. Using n would overstate speed for short outputs.
    rate = None
    if decode is not None and decode > 0 and output_tokens > 1:
        rate = (output_tokens - 1) / decode
    e2e = output_tokens / total if total > 0 else 0.0
    return LatencyMetrics(
        ttft_s=ttft,
        time_to_first_text_s=ttfx,
        total_s=total,
        decode_s=decode,
        output_tokens_per_s=rate,
        end_to_end_tokens_per_s=e2e,
    )


class ExactTokenCounter(Protocol):
    """Anything that can return an exact count (e.g. ``AnthropicHTTPClient``)."""

    def count_tokens(self, request: MessagesRequest) -> int: ...


class TokenCalculator:
    """Token estimation, exact counting, cost and latency in one place.

    ``per_message_overhead`` and ``request_overhead`` model the role markers and
    framing tokens the server wraps around your content; they are calibrated
    heuristics, not published constants. ``estimate_multiplier`` lets you
    correct a systematic gap between your local tokenizer and the real one
    (measure it with :meth:`calibrate` against the count_tokens endpoint).
    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        pricing: ModelPricing = OPUS_5_5_PRICING,
        exact_counter: ExactTokenCounter | None = None,
        per_message_overhead: int = 4,
        request_overhead: int = 3,
        estimate_multiplier: float = 1.0,
    ) -> None:
        if estimate_multiplier <= 0:
            raise ValueError("estimate_multiplier must be positive")
        self.tokenizer = tokenizer
        self.pricing = pricing
        self.exact_counter = exact_counter
        self.per_message_overhead = per_message_overhead
        self.request_overhead = request_overhead
        self.estimate_multiplier = estimate_multiplier

    # -- counting
    def count_text(self, text: str) -> int:
        return self.tokenizer.count(text)

    def message_tokens(self, message: Message) -> int:
        total = self.per_message_overhead
        for block in message.blocks():
            if isinstance(block, TextBlock):
                total += self.count_text(block.text)
            elif isinstance(block, ToolUseBlock):
                total += self.count_text(block.name) + self.count_text(canonical_json(block.input))
            elif isinstance(block, ToolResultBlock):
                total += sum(self.count_text(t) for t in block.text_parts())
        return total

    def estimate_request(self, request: MessagesRequest) -> int:
        raw = self.request_overhead
        if request.system:
            raw += self.count_text(request.system)
        if request.tools:
            raw += self.count_text(canonical_json(request.tools))
        raw += sum(self.message_tokens(m) for m in request.messages)
        return math.ceil(raw * self.estimate_multiplier)

    def count_request(self, request: MessagesRequest) -> TokenCount:
        """Exact count when possible; degrade to an estimate on any counter failure."""
        if self.exact_counter is not None:
            try:
                return TokenCount(tokens=self.exact_counter.count_tokens(request),
                                  method="exact", backend="count_tokens")
            except Exception as exc:  # the estimate is always a usable answer
                logger.warning("count_tokens failed (%s); falling back to local estimate", exc)
        return TokenCount(tokens=self.estimate_request(request), method="estimate",
                          backend=self.tokenizer.name)

    def calibrate(self, samples: list[tuple[str, int]]) -> float:
        """Least-squares-through-origin ratio exact/estimate over (text, exact) samples."""
        num = 0.0
        den = 0.0
        for text, exact in samples:
            est = self.count_text(text)
            num += est * exact
            den += est * est
        if den == 0:
            raise ValueError("calibration needs at least one non-empty sample")
        return num / den

    # -- money and time
    def preflight(self, request: MessagesRequest) -> PreflightEstimate:
        count = self.count_request(request)
        worst = compute_cost(Usage(input_tokens=count.tokens, output_tokens=request.max_tokens),
                             self.pricing)
        used = count.tokens + request.max_tokens
        return PreflightEstimate(
            input=count,
            max_output_tokens=request.max_tokens,
            worst_case_cost=worst,
            context_utilization=used / self.pricing.context_window,
            fits_context=used <= self.pricing.context_window,
        )

    def report(self, usage: Usage, marks: TimingMarks | None = None) -> GenerationReport:
        prompt_side = (usage.input_tokens + (usage.cache_creation_input_tokens or 0)
                       + (usage.cache_read_input_tokens or 0))
        return GenerationReport(
            model=self.pricing.model,
            usage=usage,
            cost=compute_cost(usage, self.pricing),
            latency=compute_latency(marks, usage.output_tokens) if marks else None,
            context_utilization=(prompt_side + usage.output_tokens) / self.pricing.context_window,
        )
