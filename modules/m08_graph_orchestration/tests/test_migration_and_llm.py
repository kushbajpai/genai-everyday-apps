"""Tests for the HITL migration workflow (lab) and the Anthropic adapter (with a fake client)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from m08_graph_orchestration import AnthropicStructuredLLM, LLMError, LLMRefusalError, LLMTruncatedError, RunStatus
from m08_graph_orchestration.migration import (
    APPROVAL_GATE,
    MigrationPlan,
    MigrationWorkflow,
    NotAwaitingReviewError,
    analyze_sql,
    init_target_db,
)
from m08_graph_orchestration.refund import Intent, TriageResult

LOYALTY = "Add a loyalty_tier column to customers (gold for LTV >= $1000) and drop the unused legacy_points table"


@pytest.fixture
def lab(tmp_path: Path) -> tuple[Path, Path]:
    target = tmp_path / "shop.db"
    init_target_db(target)
    return target, tmp_path / "checkpoints.db"


def _columns(db: Path, table: str) -> list[str]:
    with sqlite3.connect(db) as conn:
        return [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]


def _tables(db: Path) -> set[str]:
    with sqlite3.connect(db) as conn:
        return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def test_static_analyzer() -> None:
    assert analyze_sql(["DROP TABLE x"]) == ["stmt 1: destructive DROP"]
    assert analyze_sql(["UPDATE t SET a = 1"]) == ["stmt 1: UPDATE without WHERE"]
    assert analyze_sql(["UPDATE t SET a = 1 WHERE id = 2"]) == []
    assert analyze_sql(["DELETE FROM t"]) == ["stmt 1: DELETE without WHERE"]
    assert analyze_sql(["CREATE INDEX i ON t (a)"]) == []


def test_high_risk_plan_halts_then_approval_in_fresh_process_applies(lab: tuple[Path, Path]) -> None:
    target, cp_db = lab
    halted = MigrationWorkflow.offline(cp_db).plan(request=LOYALTY, db_path=str(target), run_id="mig-1")
    assert halted.status is RunStatus.INTERRUPTED
    assert halted.next_node == APPROVAL_GATE
    assert "loyalty_tier" not in _columns(target, "customers")  # nothing executed yet

    done = MigrationWorkflow.offline(cp_db).approve("mig-1", reviewer="dba-alice")
    assert done.status is RunStatus.COMPLETED
    assert done.values["report"] == "0002_loyalty_tier: APPLIED and verified"
    assert "loyalty_tier" in _columns(target, "customers")
    assert "legacy_points" not in _tables(target)


def test_reject_with_feedback_cycles_back_to_planner(lab: tuple[Path, Path]) -> None:
    target, cp_db = lab
    wf = MigrationWorkflow.offline(cp_db)
    wf.plan(request=LOYALTY, db_path=str(target), run_id="mig-2")
    revised = wf.reject("mig-2", reviewer="dba-alice", feedback="Keep legacy_points: archive it, do not drop")
    # the revised plan renames instead of dropping; the LLM calls it low risk, the rules say high
    assert revised.status is RunStatus.INTERRUPTED
    assert revised.values["plan_attempts"] == 2
    assert revised.values["risk"] == {
        "level": "high", "llm_level": "low", "reasons": ["changes are additive"]
    }
    assert revised.values["static_findings"] == ["stmt 3: RENAME breaks code that still uses the old name"]
    done = wf.approve("mig-2", reviewer="dba-alice")
    assert done.values["report"] == "0002_loyalty_tier_v2: APPLIED and verified"
    assert "legacy_points_archive" in _tables(target)


def test_reject_without_feedback_abandons(lab: tuple[Path, Path]) -> None:
    target, cp_db = lab
    wf = MigrationWorkflow.offline(cp_db)
    wf.plan(request=LOYALTY, db_path=str(target), run_id="mig-3")
    out = wf.reject("mig-3", reviewer="dba-bob")
    assert out.status is RunStatus.COMPLETED
    assert out.values["report"].endswith("ABANDONED (rejected by reviewer)")
    assert "legacy_points" in _tables(target)
    with pytest.raises(Exception, match="already completed"):
        wf.approve("mig-3", reviewer="dba-bob")


def test_low_risk_plan_applies_without_halting_and_is_idempotent(lab: tuple[Path, Path]) -> None:
    target, cp_db = lab
    wf = MigrationWorkflow.offline(cp_db)
    out = wf.plan(request="Add an index on customers email", db_path=str(target), run_id="mig-4")
    assert out.status is RunStatus.COMPLETED
    assert out.values["result"]["status"] == "applied"
    # A replay of the apply step must not run the DDL twice.
    before_apply = next(cp for cp in wf.history("mig-4") if cp.next_node == "apply_migration")
    replayed = wf.graph.replay("mig-4", before_apply.checkpoint_id)
    assert replayed.values["result"]["status"] == "already_applied"
    assert replayed.values["report"] == "0003_customers_email_index: ALREADY_APPLIED and verified"


def test_failed_statement_rolls_back_atomically(lab: tuple[Path, Path]) -> None:
    from m08_graph_orchestration.migration import apply_statements

    target, _ = lab
    plan = MigrationPlan(
        migration_id="0009_broken",
        title="broken",
        statements=["ALTER TABLE customers ADD COLUMN nickname TEXT", "UPDATE nope SET x = 1 WHERE 1 = 1"],
        rollback=[],
        rationale="test",
    )
    result = apply_statements(str(target), plan, run_id="r")
    assert result["status"] == "failed"
    assert "nickname" not in _columns(target, "customers")  # first statement rolled back too


def test_review_requires_paused_run(lab: tuple[Path, Path]) -> None:
    target, cp_db = lab
    wf = MigrationWorkflow.offline(cp_db)
    wf.plan(request="Add an index on customers email", db_path=str(target), run_id="mig-5")
    with pytest.raises(Exception, match="already completed"):
        wf.approve("mig-5", reviewer="x")
    wf.plan(request=LOYALTY, db_path=str(target), run_id="mig-6")
    with pytest.raises(ValueError):
        wf.approve("mig-6", reviewer=" ")
    wf.graph.update_state("mig-6", {"review": {"approved": True, "reviewer": "x"}}, as_node=APPROVAL_GATE)
    with pytest.raises(NotAwaitingReviewError):
        wf.approve("mig-6", reviewer="x")


# ------------------------------------------------------- Anthropic adapter #
class FakeMessages:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.kwargs: dict[str, Any] = {}

    def parse(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.response


def _resp(stop_reason: str, parsed: Any) -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop_reason,
        parsed_output=parsed,
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
    )


def test_anthropic_adapter_request_shape_and_stop_reasons() -> None:
    triage = TriageResult(intent=Intent.OTHER, reason="r", confidence=0.9)
    messages = FakeMessages(_resp("end_turn", triage))
    llm = AnthropicStructuredLLM(SimpleNamespace(messages=messages), effort="low")
    assert llm.parse(system="s", user="u", schema=TriageResult) == triage
    kw = messages.kwargs
    assert kw["model"] == "claude-opus-5-5"
    assert kw["output_format"] is TriageResult
    assert kw["output_config"] == {"effort": "low"}
    assert "temperature" not in kw and "top_p" not in kw

    for stop, exc in (("refusal", LLMRefusalError), ("max_tokens", LLMTruncatedError)):
        bad = AnthropicStructuredLLM(SimpleNamespace(messages=FakeMessages(_resp(stop, None))))
        with pytest.raises(exc):
            bad.parse(system="s", user="u", schema=TriageResult)
    empty = AnthropicStructuredLLM(SimpleNamespace(messages=FakeMessages(_resp("end_turn", None))))
    with pytest.raises(LLMError):
        empty.parse(system="s", user="u", schema=TriageResult)


def test_anthropic_adapter_requires_key_when_building_client() -> None:
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        AnthropicStructuredLLM()
