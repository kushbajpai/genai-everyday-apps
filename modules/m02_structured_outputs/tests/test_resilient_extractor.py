"""Benchmark harness for the capstone ResilientDataExtractor.

Every malformed-response class from the assignment is mocked here and must be
healed on the next attempt; four consecutive failures must dead-letter after
exactly three self-healing retries.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from m02_structured_outputs import (
    MAX_SELF_HEALING_RETRIES,
    DeadLetter,
    ExtractionSuccess,
    FailureKind,
    FinancialReport,
    InMemoryDeadLetterSink,
    JsonlDeadLetterSink,
    LLMResponse,
    ResilientDataExtractor,
    ResilientExtractorConfig,
    ScriptedLLM,
)

REPORT_TEXT = "EXPENSE REPORT EXP-2025-Q1-0042 ... TOTAL CLAIMED 2,276.00"

Mutation = Callable[[dict[str, Any]], LLMResponse]


def _dumps(p: dict[str, Any]) -> str:
    return json.dumps(p, separators=(",", ":"))


def truncated_json(p: dict[str, Any]) -> LLMResponse:
    return ScriptedLLM.reply(_dumps(p)[:180])  # stop_reason end_turn, but the JSON is cut


def wrong_types(p: dict[str, Any]) -> LLMResponse:
    bad = copy.deepcopy(p)
    bad["sections"][0]["line_items"][0]["amount"] = True
    bad["sections"][1]["line_items"] = {"description": "dinner"}
    bad["grand_total"] = ["2276.00"]  # array where a decimal string is required
    return ScriptedLLM.reply(_dumps(bad))


def sum_mismatch(p: dict[str, Any]) -> LLMResponse:
    bad = copy.deepcopy(p)
    bad["sections"][0]["section_total"] = "1918.85"
    return ScriptedLLM.reply_json(bad)


def bad_dates(p: dict[str, Any]) -> LLMResponse:
    bad = copy.deepcopy(p)
    bad["prepared_on"] = "04/03/2025"
    bad["sections"][0]["line_items"][2]["posted_on"] = "2025-01-32"
    return ScriptedLLM.reply_json(bad)


def refusal(_p: dict[str, Any]) -> LLMResponse:
    return ScriptedLLM.reply("", stop_reason="refusal", refusal_category="reasoning_extraction")


def max_tokens_truncation(p: dict[str, Any]) -> LLMResponse:
    return ScriptedLLM.reply(_dumps(p)[:300], stop_reason="max_tokens")


def markdown_fenced(p: dict[str, Any]) -> LLMResponse:
    return ScriptedLLM.reply("```json\n" + _dumps(p) + "\n```")


CASES: dict[str, tuple[Mutation, FailureKind]] = {
    "truncated_json": (truncated_json, FailureKind.INVALID_JSON),
    "wrong_types": (wrong_types, FailureKind.SCHEMA_VIOLATION),
    "sum_mismatch": (sum_mismatch, FailureKind.BUSINESS_RULE_VIOLATION),
    "bad_dates": (bad_dates, FailureKind.SCHEMA_VIOLATION),
    "refusal": (refusal, FailureKind.REFUSAL),
    "max_tokens": (max_tokens_truncation, FailureKind.TRUNCATED),
    "markdown_fenced": (markdown_fenced, FailureKind.INVALID_JSON),
}


def _make(script: list[Any], **cfg: Any) -> tuple[ResilientDataExtractor, ScriptedLLM, InMemoryDeadLetterSink]:
    llm = ScriptedLLM(script)
    sink = InMemoryDeadLetterSink()
    config = ResilientExtractorConfig(**{"retry_on_refusal": True, **cfg})
    return ResilientDataExtractor(llm, config=config, dead_letter_sink=sink), llm, sink


@pytest.mark.parametrize("case", list(CASES))
def test_each_malformation_heals_on_next_attempt(case: str, report_payload: dict[str, Any]) -> None:
    mutate, expected_kind = CASES[case]
    extractor, llm, sink = _make([mutate(report_payload), ScriptedLLM.reply_json(report_payload)])
    outcome = extractor.extract(REPORT_TEXT, document_id=case)

    assert isinstance(outcome, ExtractionSuccess), outcome
    assert outcome.healed and len(outcome.attempts) == 2
    assert outcome.attempts[0].failure_kind is expected_kind
    assert outcome.data == FinancialReport.model_validate(report_payload)
    assert outcome.data.grand_total == Decimal("2276.00")
    assert sink.letters == []
    # The repair prompt actually told the model what went wrong.
    feedback = llm.calls[1]["messages"][-1]["content"][-1]["text"]
    assert f'failure="{expected_kind.value}"' in feedback
    for point in outcome.attempts[0].failure_points[:3]:
        assert point.loc in feedback


def test_feedback_names_every_bad_date(report_payload: dict[str, Any]) -> None:
    extractor, llm, _ = _make([bad_dates(report_payload), ScriptedLLM.reply_json(report_payload)])
    extractor.extract(REPORT_TEXT)
    feedback = llm.calls[1]["messages"][-1]["content"][-1]["text"]
    assert "prepared_on" in feedback and "04/03/2025" in feedback
    assert "sections[0].line_items[2].posted_on" in feedback and "not a real calendar date" in feedback


def test_dead_letter_after_three_failed_retries(report_payload: dict[str, Any]) -> None:
    script = [
        truncated_json(report_payload),
        wrong_types(report_payload),
        sum_mismatch(report_payload),
        bad_dates(report_payload),
        ScriptedLLM.reply_json(report_payload),  # would succeed, but must never be requested
    ]
    extractor, llm, sink = _make(script)
    outcome = extractor.extract(REPORT_TEXT, document_id="rpt-9")

    assert isinstance(outcome, DeadLetter)
    assert len(llm.calls) == 1 + MAX_SELF_HEALING_RETRIES == 4
    assert llm.remaining == 1
    assert [a.failure_kind for a in outcome.attempts] == [
        FailureKind.INVALID_JSON,
        FailureKind.SCHEMA_VIOLATION,
        FailureKind.BUSINESS_RULE_VIOLATION,
        FailureKind.SCHEMA_VIOLATION,
    ]
    assert outcome.final_failure_kind is FailureKind.SCHEMA_VIOLATION
    assert outcome.retryable is False
    assert {p.loc for p in outcome.unresolved_failures} == {"prepared_on", "sections[0].line_items[2].posted_on"}
    assert outcome.document_id == "rpt-9" and len(outcome.document_sha256) == 64
    assert outcome.schema_name == "FinancialReport"
    assert sink.letters == [outcome]
    # The payload is fully serialisable for a queue and round-trips losslessly.
    assert DeadLetter.model_validate_json(outcome.model_dump_json()) == outcome


def test_repeated_refusals_dead_letter_after_retries() -> None:
    extractor, llm, sink = _make([refusal({}) for _ in range(4)])
    outcome = extractor.extract(REPORT_TEXT)
    assert isinstance(outcome, DeadLetter) and outcome.final_failure_kind is FailureKind.REFUSAL
    assert len(llm.calls) == 4 and len(sink.letters) == 1


def test_refusal_not_retried_when_policy_disabled() -> None:
    extractor, llm, sink = _make([refusal({}), refusal({})], retry_on_refusal=False)
    outcome = extractor.extract(REPORT_TEXT)
    assert isinstance(outcome, DeadLetter) and len(llm.calls) == 1 and len(sink.letters) == 1


def test_max_retries_is_capped_at_three() -> None:
    with pytest.raises(ValidationError):
        ResilientExtractorConfig(max_retries=4)
    extractor, llm, _ = _make([ScriptedLLM.reply("{") for _ in range(2)], max_retries=1)
    outcome = extractor.extract(REPORT_TEXT)
    assert isinstance(outcome, DeadLetter) and len(llm.calls) == 2


def test_empty_document_rejected_before_spending_tokens() -> None:
    extractor, llm, _ = _make([])
    with pytest.raises(ValueError, match="empty"):
        extractor.extract("  \n ")
    assert llm.calls == []


def test_jsonl_sink_round_trip(tmp_path: Path, report_payload: dict[str, Any]) -> None:
    sink = JsonlDeadLetterSink(tmp_path / "dlq" / "letters.jsonl")
    llm = ScriptedLLM([sum_mismatch(report_payload) for _ in range(4)])
    extractor = ResilientDataExtractor(
        llm, config=ResilientExtractorConfig(stop_on_no_progress=False), dead_letter_sink=sink
    )
    letter = extractor.extract(REPORT_TEXT)
    stored = sink.read_all()
    assert stored == [letter]
    assert stored[0].unresolved_failures[0].loc == "sections[0].section_total"


def test_sink_failure_is_not_swallowed(report_payload: dict[str, Any], caplog: pytest.LogCaptureFixture) -> None:
    class BrokenSink:
        def publish(self, letter: DeadLetter) -> None:
            raise OSError("disk full")

    llm = ScriptedLLM([ScriptedLLM.reply("{") for _ in range(4)])
    extractor = ResilientDataExtractor(llm, dead_letter_sink=BrokenSink())
    with pytest.raises(OSError, match="disk full"):
        extractor.extract(REPORT_TEXT)
    assert "dead-letter sink failed" in caplog.text
