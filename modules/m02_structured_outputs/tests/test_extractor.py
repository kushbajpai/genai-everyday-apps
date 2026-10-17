"""Behaviour of the generic SelfHealingExtractor loop (invoice schema)."""

from __future__ import annotations

import copy
import json
from decimal import Decimal
from typing import Any

import pytest

from m02_structured_outputs import (
    INVOICE_PROMPT,
    DeadLetter,
    ExtractionSuccess,
    ExtractorConfig,
    FailureKind,
    InvoiceBatch,
    LLMCallError,
    ScriptedLLM,
    SelfHealingExtractor,
    estimate_cost_usd,
)

EMAIL = "Invoice INV-2025-0413 from Acme Cloud Hosting. Terms: Net 30. Total $992.17"


def _extractor(script: list[Any], **cfg: Any) -> tuple[SelfHealingExtractor[InvoiceBatch], ScriptedLLM]:
    llm = ScriptedLLM(script)
    return SelfHealingExtractor(llm, InvoiceBatch, INVOICE_PROMPT, config=ExtractorConfig(**cfg)), llm


def test_first_attempt_success(invoice_payload: dict[str, Any]) -> None:
    extractor, llm = _extractor([ScriptedLLM.reply_json(invoice_payload)])
    outcome = extractor.extract(EMAIL, document_id="e1")
    assert isinstance(outcome, ExtractionSuccess)
    assert not outcome.healed
    assert outcome.data.invoices[0].total == Decimal("992.17")
    assert outcome.prompt_id == INVOICE_PROMPT.id and outcome.schema_name == "InvoiceBatch"
    call = llm.calls[0]
    assert call["output_schema"] is extractor.wire_schema
    first_text = call["messages"][0]["content"][0]["text"]
    assert "<hints>" in first_text and "net 30" in first_text
    assert "<document>" in first_text


def test_repair_turn_replays_assistant_blocks_then_feedback(invoice_payload: dict[str, Any]) -> None:
    bad = copy.deepcopy(invoice_payload)
    bad["invoices"][0]["total"] = "992.71"  # digit swap
    extractor, llm = _extractor([ScriptedLLM.reply_json(bad), ScriptedLLM.reply_json(invoice_payload)])
    outcome = extractor.extract(EMAIL)
    assert isinstance(outcome, ExtractionSuccess) and outcome.healed
    msgs = llm.calls[1]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[1]["content"][0]["text"] == json.dumps(bad, separators=(",", ":"))
    feedback = msgs[2]["content"][0]["text"]
    assert "invoices[0].total" in feedback and "992.71" in feedback
    assert 'failure="business_rule_violation"' in feedback
    assert outcome.attempts[0].failure_kind is FailureKind.BUSINESS_RULE_VIOLATION


def test_history_is_append_only_across_repairs(invoice_payload: dict[str, Any]) -> None:
    extractor, llm = _extractor(
        [ScriptedLLM.reply("{oops"), ScriptedLLM.reply('{"invoices": 3}'), ScriptedLLM.reply_json(invoice_payload)]
    )
    outcome = extractor.extract(EMAIL)
    assert isinstance(outcome, ExtractionSuccess)
    second, third = llm.calls[1]["messages"], llm.calls[2]["messages"]
    assert third[: len(second)] == second  # earlier turns are never edited
    assert [m["role"] for m in third] == ["user", "assistant", "user", "assistant", "user"]


def test_truncation_escalates_max_tokens_and_skips_partial_parse(invoice_payload: dict[str, Any]) -> None:
    full = json.dumps(invoice_payload)
    extractor, llm = _extractor(
        [
            ScriptedLLM.reply(full, stop_reason="max_tokens"),  # even parseable text is distrusted
            ScriptedLLM.reply(full[:50], stop_reason="max_tokens"),
            ScriptedLLM.reply_json(invoice_payload),
        ],
        max_tokens=4096,
        max_tokens_ceiling=10000,
    )
    outcome = extractor.extract(EMAIL)
    assert isinstance(outcome, ExtractionSuccess)
    assert [c["max_tokens"] for c in llm.calls] == [4096, 8192, 10000]
    assert outcome.attempts[0].failure_kind is FailureKind.TRUNCATED


def test_refusal_is_terminal_by_default() -> None:
    extractor, llm = _extractor([ScriptedLLM.reply("", stop_reason="refusal", refusal_category="cyber")])
    outcome = extractor.extract(EMAIL)
    assert isinstance(outcome, DeadLetter)
    assert outcome.final_failure_kind is FailureKind.REFUSAL
    assert outcome.retryable is False
    assert "cyber" in outcome.unresolved_failures[0].message
    assert len(llm.calls) == 1


def test_refusal_retry_merges_feedback_into_user_turn(invoice_payload: dict[str, Any]) -> None:
    extractor, llm = _extractor(
        [ScriptedLLM.reply("", stop_reason="refusal"), ScriptedLLM.reply_json(invoice_payload)], retry_on_refusal=True
    )
    outcome = extractor.extract(EMAIL)
    assert isinstance(outcome, ExtractionSuccess)
    msgs = llm.calls[1]["messages"]
    assert [m["role"] for m in msgs] == ["user"]  # no empty assistant turn fabricated
    assert len(msgs[0]["content"]) == 2 and "declined" in msgs[0]["content"][1]["text"]


def test_empty_response_is_repaired(invoice_payload: dict[str, Any]) -> None:
    extractor, _ = _extractor([ScriptedLLM.reply("   "), ScriptedLLM.reply_json(invoice_payload)])
    outcome = extractor.extract(EMAIL)
    assert isinstance(outcome, ExtractionSuccess)
    assert outcome.attempts[0].failure_kind is FailureKind.EMPTY_RESPONSE


@pytest.mark.parametrize("retryable", [True, False])
def test_transport_errors_dead_letter_without_semantic_retry(retryable: bool) -> None:
    extractor, llm = _extractor([LLMCallError("boom", retryable=retryable, status_code=529)])
    outcome = extractor.extract(EMAIL)
    assert isinstance(outcome, DeadLetter)
    assert outcome.final_failure_kind is FailureKind.TRANSPORT_ERROR
    assert outcome.retryable is retryable
    assert llm.remaining == 0 and len(llm.calls) == 1


def test_stall_detection_stops_on_identical_business_rule_failures() -> None:
    from invoice_fixtures import CORRECT

    inconsistent = CORRECT["email_05_inconsistent_totals"]
    extractor, llm = _extractor([ScriptedLLM.reply_json(inconsistent) for _ in range(4)])
    outcome = extractor.extract(EMAIL)
    assert isinstance(outcome, DeadLetter)
    assert len(outcome.attempts) == 2 and llm.remaining == 2
    assert "no progress" in outcome.reason


def test_stall_detection_can_be_disabled() -> None:
    from invoice_fixtures import CORRECT

    inconsistent = CORRECT["email_05_inconsistent_totals"]
    extractor, llm = _extractor([ScriptedLLM.reply_json(inconsistent) for _ in range(4)], stop_on_no_progress=False)
    outcome = extractor.extract(EMAIL)
    assert isinstance(outcome, DeadLetter) and len(outcome.attempts) == 4 and llm.remaining == 0


def test_numbers_in_json_are_parsed_exactly(invoice_payload: dict[str, Any]) -> None:
    raw = json.dumps(invoice_payload).replace('"992.17"', "992.17")  # bare JSON number
    extractor, _ = _extractor([ScriptedLLM.reply(raw)])
    outcome = extractor.extract(EMAIL)
    assert isinstance(outcome, ExtractionSuccess)
    assert outcome.data.invoices[0].total == Decimal("992.17")


def test_token_and_cost_accounting(invoice_payload: dict[str, Any]) -> None:
    extractor, _ = _extractor([ScriptedLLM.reply("{"), ScriptedLLM.reply_json(invoice_payload)])
    outcome = extractor.extract(EMAIL)
    assert outcome.input_tokens == sum(a.input_tokens for a in outcome.attempts) > 0
    assert outcome.estimated_cost_usd == estimate_cost_usd(outcome.input_tokens, outcome.output_tokens)
    assert estimate_cost_usd(1_000_000, 1_000_000) == Decimal("24.000000")


def test_hints_can_be_disabled(invoice_payload: dict[str, Any]) -> None:
    extractor, llm = _extractor([ScriptedLLM.reply_json(invoice_payload)], use_stimulus_hints=False)
    extractor.extract(EMAIL)
    assert "<hints>" not in llm.calls[0]["messages"][0]["content"][0]["text"]
