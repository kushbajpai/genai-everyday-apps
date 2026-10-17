"""Benchmark harness for AutonomousResearchAnalyst.

Covers: plan-schema enforcement (4-6 sub-tasks), dynamic re-planning triggers and
budgets, evaluation-loop bounds, verification guards, and the full offline demo.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable

import pytest
from pydantic import ValidationError

from m07_agent_patterns.llm import LLMTransportError, ScriptedLLM, ScriptedRequest
from m07_agent_patterns.research import (
    AnalystConfig,
    AutonomousResearchAnalyst,
    ResearchAnalystError,
    ResearchPlan,
    SubTask,
    apply_revision,
    broaden_query,
    build_mock_tools,
)
from m07_agent_patterns.research.models import (
    EvaluationIssue,
    EvaluationVerdict,
    Finding,
    PlanDraft,
    PlanRevision,
    ReplanAction,
    ReplanTrigger,
    SubTaskFindings,
    TaskStatus,
)
from m07_agent_patterns.research.offline import (
    ANALYST_RESPONSES,
    DEMO_PLAN,
    DEMO_QUESTION,
    HALLUCINATED_URL,
    SYNTHESIS,
    URL_MARKET,
    URL_NEL,
    URL_REVIEW,
    demo_script,
    sentence,
)

QUESTION = "Are solid-state batteries ready for mass-market EVs by 2030?"
GOOD_QUERIES = [
    "solid-state battery energy density electrolyte",
    "solid-state battery manufacturing cost scale",
    "solid-state battery market share forecast",
    "solid-state battery safety thermal runaway",
    "solid-state battery production timeline announced",
    "independent analysis solid-state battery production delays",
]


def make_tasks(n: int, queries: list[str] | None = None) -> list[SubTask]:
    queries = queries or GOOD_QUERIES
    return [
        SubTask(
            id=f"T{i + 1}",
            objective=f"Objective number {i + 1} for testing",
            search_query=queries[i % len(queries)],
            max_sources=1,
        )
        for i in range(n)
    ]


def draft(tasks: list[SubTask]) -> PlanDraft:
    return PlanDraft(research_question=QUESTION, subtasks=tasks, rationale="test")


def auto_findings(request: ScriptedRequest) -> SubTaskFindings:
    """Analyst fake: cite the first sentence of every document present in the prompt."""
    from m07_agent_patterns.research.tools import SOLID_STATE_CORPUS

    findings = [
        Finding(
            claim=f"Claim from {doc.title}",
            source_url=str(doc.url),
            evidence_quote=sentence(str(doc.url), 0),
            confidence="medium",
        )
        for doc in SOLID_STATE_CORPUS
        if f"### {doc.url}" in request.prompt
    ]
    return SubTaskFindings(findings=findings, summary="auto")


def accept(issues: list[EvaluationIssue] | None = None) -> EvaluationVerdict:
    return EvaluationVerdict(verdict="accept", coverage_score=0.9, balance_score=0.9, issues=issues or [], summary="ok")


def analyst_for(
    script: dict[str, list],
    *,
    n_analyst: int = 20,
    config: AnalystConfig | None = None,
    failing_urls: tuple[str, ...] = (),
) -> tuple[AutonomousResearchAnalyst, ScriptedLLM]:
    script.setdefault("analyst", [auto_findings] * n_analyst)
    script.setdefault("evaluator", [accept()] * 5)
    script.setdefault("synthesizer", [SYNTHESIS])
    llm = ScriptedLLM(script)
    search, fetch = build_mock_tools(failing_urls=failing_urls)
    return AutonomousResearchAnalyst(llm, search, fetch, config), llm


# ============================================================ plan schema
@pytest.mark.parametrize("n", [4, 5, 6])
def test_plan_accepts_four_to_six_subtasks(n: int) -> None:
    assert len(ResearchPlan(research_question=QUESTION, subtasks=make_tasks(n)).subtasks) == n


@pytest.mark.parametrize("n", [0, 3, 7, 10])
def test_plan_rejects_counts_outside_four_to_six(n: int) -> None:
    with pytest.raises(ValidationError):
        ResearchPlan(research_question=QUESTION, subtasks=make_tasks(n))


def test_plan_rejects_duplicate_ids_and_forward_dependencies() -> None:
    tasks = make_tasks(4)
    with pytest.raises(ValidationError, match="duplicate"):
        ResearchPlan(research_question=QUESTION, subtasks=[*tasks[:3], tasks[0]])
    forward = [tasks[0].model_copy(update={"depends_on": ["T2"]}), *tasks[1:]]
    with pytest.raises(ValidationError, match="not earlier steps"):
        ResearchPlan(research_question=QUESTION, subtasks=forward)


def test_subtask_field_constraints() -> None:
    with pytest.raises(ValidationError):
        SubTask(id="X1", objective="valid objective text", search_query="abc")
    with pytest.raises(ValidationError):
        SubTask(id="T1", objective="valid objective text", search_query="abc", max_sources=9)


def test_planner_gets_corrective_feedback_then_succeeds() -> None:
    agent, llm = analyst_for({"planner": [draft(make_tasks(7)), draft(make_tasks(5))]})
    plan = agent.generate_plan(QUESTION)
    assert len(plan.subtasks) == 5 and plan.version == 1
    retry_prompt = llm.calls_for("planner")[1].prompt
    assert "rejected" in retry_prompt and "It had 7 sub-tasks" in retry_prompt


def test_planner_gives_up_after_max_attempts() -> None:
    agent, llm = analyst_for({"planner": [draft(make_tasks(3))] * 3}, config=AnalystConfig(max_plan_attempts=3))
    with pytest.raises(ResearchAnalystError, match="no valid plan after 3 attempts"):
        agent.generate_plan(QUESTION)
    assert len(llm.calls_for("planner")) == 3


# ============================================================ re-planning
def test_no_search_hits_triggers_llm_replan() -> None:
    tasks = make_tasks(4)
    tasks[1] = tasks[1].model_copy(update={"search_query": "solid-state battery insurance actuarial claims"})
    revision = PlanRevision(
        action=ReplanAction.REPLACE_SUBTASK,
        reason="broaden",
        new_subtasks=[tasks[1].model_copy(update={"search_query": "solid-state battery safety thermal runaway"})],
    )
    agent, llm = analyst_for({"planner": [draft(tasks)], "replanner": [revision]})
    report = agent.run(QUESTION)
    assert [(e.subtask.id, e.status) for e in report.executions] == [
        ("T1", TaskStatus.COMPLETED),
        ("T2", TaskStatus.REPLANNED),
        ("T2", TaskStatus.COMPLETED),
        ("T3", TaskStatus.COMPLETED),
        ("T4", TaskStatus.COMPLETED),
    ]
    event = report.replan_events[0]
    assert event.trigger is ReplanTrigger.NO_SEARCH_HITS and event.source == "llm"
    assert report.final_plan.version == 2 and report.initial_plan.version == 1
    assert report.final_plan.subtasks[1].search_query == "solid-state battery safety thermal runaway"
    assert "actuarial" in llm.calls_for("replanner")[0].prompt
    assert report.metrics.replans == 1


def test_invalid_llm_revision_falls_back_to_query_broadening() -> None:
    tasks = make_tasks(4)
    failing_query = "solid-state battery insurance actuarial claims"
    tasks[0] = tasks[0].model_copy(update={"search_query": failing_query})
    reuse = PlanRevision(action=ReplanAction.REPLACE_SUBTASK, reason="same", new_subtasks=[tasks[0]])
    agent, _ = analyst_for({"planner": [draft(tasks)], "replanner": [reuse, LLMTransportError("down")]})
    report = agent.run(QUESTION)
    sources = [e.source for e in report.replan_events]
    assert sources == ["fallback", "fallback"]
    assert report.final_plan.subtasks[0].search_query == "solid-state battery"
    assert report.executions[2].status is TaskStatus.COMPLETED


def test_replan_budget_per_subtask_leads_to_abandonment_and_gap() -> None:
    tasks = make_tasks(4)
    tasks[2] = tasks[2].model_copy(update={"search_query": "quantum gravity telescope arrays"})
    revisions = [
        PlanRevision(
            action=ReplanAction.REPLACE_SUBTASK,
            reason=f"try {i}",
            new_subtasks=[tasks[2].model_copy(update={"search_query": q})],
        )
        for i, q in enumerate(["dark matter telescope", "galaxy survey telescope"])
    ]
    agent, llm = analyst_for(
        {"planner": [draft(tasks)], "replanner": revisions},
        config=AnalystConfig(max_replans_per_subtask=2, max_eval_rounds=1),
    )
    report = agent.run(QUESTION)
    t3 = [e for e in report.executions if e.subtask.id == "T3"]
    assert [e.status for e in t3] == [TaskStatus.REPLANNED, TaskStatus.REPLANNED, TaskStatus.ABANDONED]
    assert report.replan_events[-1].action == "abandon" and report.replan_events[-1].source == "budget"
    assert len(llm.calls_for("replanner")) == 2
    gaps = [i for i in report.evaluations[0].issues if i.category == "factual_gap" and i.origin == "heuristic"]
    assert gaps and gaps[0].severity == "high"
    assert report.evaluations[0].verdict == "revise"  # code overrides the LLM's 'accept'
    assert any("Unresolved factual_gap" in item for item in report.report.limitations)
    assert report.report.overall_confidence == "low"


def test_global_replan_budget_is_respected() -> None:
    bad = ["zzz alpha beta gamma", "zzz delta epsilon zeta", "zzz eta theta iota", "zzz kappa lambda mu"]
    tasks = make_tasks(4, queries=bad)
    agent, llm = analyst_for(
        {"planner": [draft(tasks)], "replanner": [LLMTransportError("down")] * 10},
        config=AnalystConfig(max_total_replans=3, max_eval_rounds=1),
    )
    report = agent.run(QUESTION)
    assert report.metrics.replans == 3
    assert sum(e.status is TaskStatus.ABANDONED for e in report.executions) == 4


def test_all_fetches_failed_triggers_replan() -> None:
    tasks = make_tasks(4)
    revision = PlanRevision(
        action=ReplanAction.REPLACE_SUBTASK,
        reason="source down",
        new_subtasks=[tasks[0].model_copy(update={"search_query": "solid-state battery safety thermal runaway"})],
    )
    agent, _ = analyst_for({"planner": [draft(tasks)], "replanner": [revision]}, failing_urls=(URL_REVIEW,))
    report = agent.run(QUESTION)
    assert report.replan_events[0].trigger is ReplanTrigger.ALL_FETCHES_FAILED
    assert report.metrics.fetch_failures == 1


def test_unverifiable_findings_are_rejected_and_trigger_replan() -> None:
    fabricated = SubTaskFindings(
        summary="x",
        findings=[
            Finding(
                claim="made up",
                source_url=URL_REVIEW,
                evidence_quote="This sentence is not in the source.",
                confidence="high",
            )
        ],
    )
    tasks = make_tasks(4)
    revision = PlanRevision(action=ReplanAction.DROP_SUBTASK, reason="irrelevant", new_subtasks=[])
    tasks_5 = [
        *tasks,
        SubTask(id="T5", objective="Objective number 5 for testing", search_query=GOOD_QUERIES[4], max_sources=1),
    ]
    agent, _ = analyst_for(
        {"planner": [draft(tasks_5)], "replanner": [revision], "analyst": [fabricated, *[auto_findings] * 10]}
    )
    report = agent.run(QUESTION)
    first = report.executions[0]
    assert first.rejected_findings == 1 and first.trigger is ReplanTrigger.NO_RELEVANT_FINDINGS
    assert [t.id for t in report.final_plan.subtasks] == ["T2", "T3", "T4", "T5"]


def test_apply_revision_enforces_plan_invariants() -> None:
    plan = ResearchPlan(research_question=QUESTION, subtasks=make_tasks(4))
    with pytest.raises(ValidationError):  # dropping would leave 3 sub-tasks
        apply_revision(plan, 1, PlanRevision(action=ReplanAction.DROP_SUBTASK, reason="x"), "q")
    with pytest.raises(ValueError, match="exactly one"):
        apply_revision(plan, 1, PlanRevision(action=ReplanAction.REPLACE_SUBTASK, reason="x"), "q")
    too_many = make_tasks(6)
    with pytest.raises(ValidationError):  # 1 completed + 6 new = 7
        apply_revision(
            plan, 1, PlanRevision(action=ReplanAction.REPLACE_REMAINING, reason="x", new_subtasks=too_many), "q"
        )
    new = [SubTask(id=f"T{i}", objective="rewritten objective text", search_query=f"query {i}") for i in (2, 3, 4)]
    revised = apply_revision(
        plan, 1, PlanRevision(action=ReplanAction.REPLACE_REMAINING, reason="pivot", new_subtasks=new), "q"
    )
    assert revised.version == 2 and revised.subtasks[0] == plan.subtasks[0]
    assert "replace_remaining - pivot" in revised.revision_log[-1]


def test_broaden_query() -> None:
    assert broaden_query("a b c d e") == "a b c"
    assert broaden_query("a b c") == "a b"
    assert broaden_query("a b") is None


# ============================================================ evaluation loop bounds
def _always_revise_factory() -> Callable[[ScriptedRequest], EvaluationVerdict]:
    calls = itertools.count(1)

    def respond(_: ScriptedRequest) -> EvaluationVerdict:
        n = next(calls)
        return EvaluationVerdict(
            verdict="revise",
            coverage_score=0.5,
            balance_score=0.5,
            summary="never satisfied",
            issues=[
                EvaluationIssue(
                    category="factual_gap",
                    severity="medium",
                    description=f"gap {n}-{i}",
                    suggested_query=f"new angle {n} {i}",
                )
                for i in range(3)
            ],
        )

    return respond


@pytest.mark.parametrize("rounds", [1, 2, 3])
def test_evaluation_loop_is_bounded(rounds: int) -> None:
    config = AnalystConfig(max_eval_rounds=rounds, max_followups_per_round=2)
    agent, llm = analyst_for(
        {"planner": [draft(make_tasks(4))], "evaluator": [_always_revise_factory()] * 10}, config=config
    )
    report = agent.run(QUESTION)
    assert len(llm.calls_for("evaluator")) == rounds
    assert report.metrics.evaluation_rounds == rounds
    assert report.metrics.followups_executed == 2 * (rounds - 1)
    llm_issues = [i for i in report.unresolved_issues if i.origin == "llm"]
    assert len(llm_issues) == 3  # the last round's issues are surfaced, not silently dropped
    assert all(f"Unresolved factual_gap (medium): {i.description}" in report.report.limitations for i in llm_issues)


def test_evaluation_stops_when_accepted() -> None:
    agent, llm = analyst_for({"planner": [draft(make_tasks(4))]}, config=AnalystConfig(max_eval_rounds=5))
    report = agent.run(QUESTION)
    assert len(llm.calls_for("evaluator")) == 1
    assert report.unresolved_issues == []


def test_evaluation_stops_when_no_actionable_followups() -> None:
    unfixable = EvaluationVerdict(
        verdict="revise",
        coverage_score=0.4,
        balance_score=0.4,
        summary="x",
        issues=[EvaluationIssue(category="contradiction", severity="medium", description="sources disagree")],
    )
    agent, llm = analyst_for(
        {"planner": [draft(make_tasks(4))], "evaluator": [unfixable] * 5}, config=AnalystConfig(max_eval_rounds=4)
    )
    report = agent.run(QUESTION)
    assert len(llm.calls_for("evaluator")) == 1 and report.metrics.followups_executed == 0


def test_followups_never_repeat_a_query() -> None:
    repeat = EvaluationVerdict(
        verdict="revise",
        coverage_score=0.4,
        balance_score=0.4,
        summary="x",
        issues=[
            EvaluationIssue(category="factual_gap", severity="medium", description="d", suggested_query=GOOD_QUERIES[0])
        ],
    )
    agent, _ = analyst_for(
        {"planner": [draft(make_tasks(4))], "evaluator": [repeat] * 3}, config=AnalystConfig(max_eval_rounds=3)
    )
    assert agent.run(QUESTION).metrics.followups_executed == 0


def test_heuristic_vendor_bias_overrides_llm_accept() -> None:
    vendor_queries = ["solid-state battery production timeline announced"] * 4
    tasks = [t.model_copy(update={"max_sources": 2}) for t in make_tasks(4, queries=vendor_queries)]
    agent, _ = analyst_for({"planner": [draft(tasks)]}, config=AnalystConfig(max_eval_rounds=1))
    report = agent.run(QUESTION)
    verdict = report.evaluations[0]
    assert verdict.verdict == "revise"
    assert any(i.origin == "heuristic" and i.category == "bias" and i.severity == "high" for i in verdict.issues)


def test_evaluator_outage_degrades_to_heuristics() -> None:
    agent, _ = analyst_for({"planner": [draft(make_tasks(4))], "evaluator": [LLMTransportError("down")]})
    report = agent.run(QUESTION)
    assert "heuristic audit only" in report.evaluations[0].summary


# ============================================================ synthesis guards and full run
def test_synthesis_drops_hallucinated_citations() -> None:
    agent, _ = analyst_for({"planner": [draft(make_tasks(4))]})
    report = agent.run(QUESTION)
    cited = {url for f in report.report.key_findings for url in f.citations}
    assert HALLUCINATED_URL not in cited
    assert cited <= {u for e in report.executions for u in e.fetched_urls}
    assert report.metrics.citations_dropped >= 1


def test_synthesizer_and_analyst_outage_still_produce_report() -> None:
    agent, _ = analyst_for(
        {
            "planner": [draft(make_tasks(4))],
            "analyst": [LLMTransportError("down")] * 10,
            "synthesizer": [LLMTransportError("down")],
        }
    )
    report = agent.run(QUESTION)
    assert report.report.overall_confidence == "low"
    assert all(e.status is TaskStatus.COMPLETED for e in report.executions)
    assert all("extractive" in " ".join(e.notes) for e in report.executions)
    assert report.report.key_findings[0].citations


def test_full_offline_demo_run() -> None:
    llm = demo_script()
    search, fetch = build_mock_tools()
    report = AutonomousResearchAnalyst(llm, search, fetch).run(DEMO_QUESTION)
    assert len(report.initial_plan.subtasks) == len(DEMO_PLAN.subtasks) == 5
    assert [e.subtask.id for e in report.executions] == ["T1", "T2", "T3", "T4", "T4", "T5", "F1"]
    assert report.metrics.replans == 1 and report.metrics.followups_executed == 1
    assert [v.verdict for v in report.evaluations] == ["revise", "accept"]
    assert report.executions[5].rejected_findings == 1  # fabricated quote caught
    assert report.metrics.citations_dropped == 1
    assert {role: len(llm.calls_for(role)) for role in ("planner", "analyst", "replanner", "evaluator", "synthesizer")} == {
        "planner": 1,
        "analyst": len(ANALYST_RESPONSES),
        "replanner": 1,
        "evaluator": 2,
        "synthesizer": 1,
    }
    markdown = report.to_markdown()
    assert markdown.startswith("# Solid-State EV Batteries")
    assert URL_NEL in markdown and URL_MARKET in markdown and HALLUCINATED_URL not in markdown


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        AnalystConfig(max_eval_rounds=0)
    factory: Callable[[], AnalystConfig] = lambda: AnalystConfig(max_total_replans=-1)  # noqa: E731
    with pytest.raises(ValueError):
        factory()


def test_failure_injection_degrades_to_fallback_and_abandonment() -> None:
    llm = demo_script()
    search, fetch = build_mock_tools(failing_urls=[URL_NEL])
    report = AutonomousResearchAnalyst(llm, search, fetch).run(DEMO_QUESTION)
    t2 = [e for e in report.executions if e.subtask.id == "T2"]
    assert t2[0].trigger is ReplanTrigger.ALL_FETCHES_FAILED
    assert t2[-1].status is TaskStatus.ABANDONED
    assert [e.source for e in report.replan_events if e.failed_subtask_id == "T2"] == ["fallback", "fallback", "budget"]
    assert report.unresolved_issues and report.report.overall_confidence == "low"


def test_prompts_keep_markdown_headings_at_line_start() -> None:
    """Regression: textwrap.dedent + interpolated multi-line text left headings indented."""
    llm = demo_script()
    search, fetch = build_mock_tools()
    AutonomousResearchAnalyst(llm, search, fetch).run(DEMO_QUESTION)
    for call in llm.calls:
        for line in call.prompt.splitlines():
            if line.lstrip().startswith("## "):
                assert line.startswith("## "), f"indented heading in {call.role} prompt: {line!r}"
