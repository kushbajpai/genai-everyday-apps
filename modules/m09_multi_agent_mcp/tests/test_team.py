from __future__ import annotations

from pathlib import Path

import pytest

from m09_multi_agent_mcp.llm import LLMError, ScriptedLLM
from m09_multi_agent_mcp.messages import AgentRole, AnalysisRequest, DelegationPlan, Envelope, SQLDraft
from m09_multi_agent_mcp.offline import analytics_script
from m09_multi_agent_mcp.sales_db import ReadOnlyQueryExecutor
from m09_multi_agent_mcp.team import SupervisorAgent, TeamError

REQUEST = "Board view of 2025 - CONFIDENTIAL-MARKER"


def test_happy_path_routing_and_typed_transcript(sales_db: Path) -> None:
    llm = analytics_script()
    report = SupervisorAgent(llm, ReadOnlyQueryExecutor(sales_db)).run(REQUEST)
    route = [(e.sender, e.recipient, e.payload.kind) for e in report.transcript]
    de, sup, rw = AgentRole.DATA_ENGINEER, AgentRole.SUPERVISOR, AgentRole.REPORT_WRITER
    assert route == [
        (sup, de, "data_request"), (de, sup, "data_finding"),
        (sup, de, "data_request"), (de, sup, "data_finding"),
        (sup, de, "data_request"), (de, sup, "data_finding"),
        (sup, rw, "report_request"), (rw, sup, "report_result"),
    ]
    assert [f.attempts for f in report.findings] == [1, 2, 1]  # t2 self-corrected after a bad column
    assert report.findings[0].rows[0] == ["North America", 404951.5]
    assert report.summary.headline.startswith("2025 revenue reached $1,006,200.50")
    # transcript is replayable JSON
    assert all(Envelope.model_validate_json(e.model_dump_json()) == e for e in report.transcript)
    assert llm.remaining("data_engineer") == 0


def test_workers_get_isolated_context(sales_db: Path) -> None:
    llm = analytics_script()
    SupervisorAgent(llm, ReadOnlyQueryExecutor(sales_db)).run(REQUEST)
    assert "CONFIDENTIAL-MARKER" in llm.calls_for("supervisor")[0].prompt
    for call in llm.calls_for("data_engineer") + llm.calls_for("report_writer"):
        assert "CONFIDENTIAL-MARKER" not in call.prompt
    retry_prompt = llm.calls_for("data_engineer")[2].prompt
    assert "no such column: o.quarter" in retry_prompt  # the error is fed back on the retry


def _plan(n: int) -> DelegationPlan:
    return DelegationPlan(objective="o", analyses=[AnalysisRequest(question=f"q{i}", rationale="r") for i in range(n)])


def test_all_failed_analyses_abort_before_writing(sales_db: Path) -> None:
    bad = SQLDraft(sql="DELETE FROM orders", explanation="nope")
    llm = ScriptedLLM({"supervisor": [_plan(1)], "data_engineer": [bad, bad]})
    with pytest.raises(TeamError, match="every analysis failed"):
        SupervisorAgent(llm, ReadOnlyQueryExecutor(sales_db)).run("x")
    assert llm.calls_for("report_writer") == []


def test_llm_failure_during_sql_is_reported_as_data(sales_db: Path) -> None:
    good = SQLDraft(sql="SELECT COUNT(*) FROM orders", explanation="count")
    from m09_multi_agent_mcp.messages import ExecutiveSummary

    summary = ExecutiveSummary(headline="h", key_points=["k"], recommendation="r")
    llm = ScriptedLLM(
        {"supervisor": [_plan(2)], "data_engineer": [good, LLMError("overloaded")], "report_writer": [summary]}
    )
    report = SupervisorAgent(llm, ReadOnlyQueryExecutor(sales_db)).run("x")
    assert report.findings[0].rows == [[240]]
    assert report.findings[1].error is not None and "overloaded" in report.findings[1].error


def test_planning_failure_and_hop_budget(sales_db: Path) -> None:
    with pytest.raises(TeamError, match="planning failed"):
        SupervisorAgent(ScriptedLLM({"supervisor": [LLMError("down")]}), ReadOnlyQueryExecutor(sales_db)).run("x")
    good = SQLDraft(sql="SELECT 1", explanation="one")
    llm = ScriptedLLM({"supervisor": [_plan(3)], "data_engineer": [good, good, good]})
    with pytest.raises(TeamError, match="hop budget"):
        SupervisorAgent(llm, ReadOnlyQueryExecutor(sales_db), max_hops=4).run("x")
