"""Cost, latency and token-count accounting."""

from __future__ import annotations

from decimal import Decimal

import pytest

from m01_token_mechanics.client import MessagesRequest
from m01_token_mechanics.messages import Message, ToolUseBlock, Usage
from m01_token_mechanics.token_calculator import (
    OPUS_5_5_PRICING,
    TimingMarks,
    TokenCalculator,
    compute_cost,
    compute_latency,
)
from m01_token_mechanics.tokenizers import ByteLevelBPE

REQ = MessagesRequest(max_tokens=1000, system="Be brief.",
                      messages=[Message(role="user", content="How many tokens is this?")])


def test_cost_uses_contract_prices_exactly() -> None:
    cost = compute_cost(Usage(input_tokens=1_000_000, output_tokens=1_000_000), OPUS_5_5_PRICING)
    assert cost.input_usd == Decimal("4.000000")
    assert cost.output_usd == Decimal("20.000000")
    assert cost.total_usd == Decimal("24.000000")


def test_cost_small_counts_have_no_float_drift() -> None:
    cost = compute_cost(Usage(input_tokens=1234, output_tokens=567), OPUS_5_5_PRICING)
    assert cost.input_usd == Decimal("0.004936")
    assert cost.output_usd == Decimal("0.011340")
    assert cost.total_usd == Decimal("0.016276")


def test_cache_buckets_priced_with_multipliers() -> None:
    usage = Usage(input_tokens=0, output_tokens=0, cache_creation_input_tokens=1_000_000,
                  cache_read_input_tokens=1_000_000)
    cost = compute_cost(usage, OPUS_5_5_PRICING)
    assert cost.cache_write_usd == Decimal("5.000000")
    assert cost.cache_read_usd == Decimal("0.400000")


def test_latency_metrics() -> None:
    marks = TimingMarks(request_start=10.0, first_byte=10.3, first_token=10.5, first_text=10.5, end=12.5)
    lat = compute_latency(marks, output_tokens=101)
    assert lat.ttft_s == pytest.approx(0.5)
    assert lat.total_s == pytest.approx(2.5)
    assert lat.decode_s == pytest.approx(2.0)
    assert lat.output_tokens_per_s == pytest.approx(50.0)  # (101 - 1) / 2.0
    assert lat.end_to_end_tokens_per_s == pytest.approx(40.4)


def test_latency_edge_cases() -> None:
    with pytest.raises(ValueError):
        compute_latency(TimingMarks(request_start=0.0), 10)
    with pytest.raises(ValueError):
        compute_latency(TimingMarks(request_start=5.0, end=4.0), 10)
    lat = compute_latency(TimingMarks(request_start=0.0, end=1.0), 0)
    assert lat.ttft_s is None and lat.output_tokens_per_s is None


def test_estimate_includes_overheads(bpe: ByteLevelBPE) -> None:
    calc = TokenCalculator(bpe, per_message_overhead=4, request_overhead=3)
    expected = 3 + bpe.count("Be brief.") + 4 + bpe.count("How many tokens is this?")
    assert calc.estimate_request(REQ) == expected
    doubled = TokenCalculator(bpe, estimate_multiplier=2.0)
    assert doubled.estimate_request(REQ) == 2 * expected


def test_tool_use_input_counted_canonically(bpe: ByteLevelBPE) -> None:
    calc = TokenCalculator(bpe)
    a = Message(role="assistant", content=[ToolUseBlock(id="t", name="f", input={"b": 1, "a": 2})])
    b = Message(role="assistant", content=[ToolUseBlock(id="t", name="f", input={"a": 2, "b": 1})])
    assert calc.message_tokens(a) == calc.message_tokens(b)


class FakeCounter:
    def __init__(self, value: int | Exception) -> None:
        self.value = value
        self.calls = 0

    def count_tokens(self, request: MessagesRequest) -> int:
        self.calls += 1
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


def test_exact_count_preferred_and_falls_back(bpe: ByteLevelBPE) -> None:
    exact = TokenCalculator(bpe, exact_counter=FakeCounter(17)).count_request(REQ)
    assert exact.method == "exact" and exact.tokens == 17
    broken = TokenCalculator(bpe, exact_counter=FakeCounter(RuntimeError("down"))).count_request(REQ)
    assert broken.method == "estimate" and broken.backend.startswith("bpe-local")


def test_preflight_and_report(bpe: ByteLevelBPE) -> None:
    calc = TokenCalculator(bpe, exact_counter=FakeCounter(1000))
    pre = calc.preflight(REQ)
    assert pre.worst_case_cost.total_usd == Decimal("0.024000")  # 1000*$4/M + 1000*$20/M
    assert pre.fits_context and pre.context_utilization == pytest.approx(2000 / 1_000_000)
    report = calc.report(Usage(input_tokens=1000, output_tokens=11),
                         TimingMarks(request_start=0.0, first_token=0.4, end=0.9))
    assert report.latency is not None and report.latency.output_tokens_per_s == pytest.approx(20.0)


def test_calibration_ratio(bpe: ByteLevelBPE) -> None:
    calc = TokenCalculator(bpe)
    text = "The context window includes every message."
    ratio = calc.calibrate([(text, bpe.count(text) // 2)])
    assert 0.4 < ratio <= 0.5
    with pytest.raises(ValueError):
        calc.calibrate([("", 0)])
    with pytest.raises(ValueError):
        TokenCalculator(bpe, estimate_multiplier=0)
