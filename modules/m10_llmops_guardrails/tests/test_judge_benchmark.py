from __future__ import annotations

from types import SimpleNamespace

import pytest

from m10_llmops_guardrails.agent import DEFAULT_CANARY
from m10_llmops_guardrails.benchmark import (
    BENCHMARK_CASES,
    BenchmarkReport,
    compare_to_baseline,
    percentile,
    run_benchmark,
)
from m10_llmops_guardrails.errors import LLMError
from m10_llmops_guardrails.factory import build_gateway
from m10_llmops_guardrails.fakes import GullibleFakeLLM
from m10_llmops_guardrails.judge import AnthropicJudge, HeuristicJudge, JudgeGrade, JudgeInput
from m10_llmops_guardrails.tools import DEFAULT_KB, DEFAULT_ORDERS, AutoApproveAll, SupportBackend
from m10_llmops_guardrails.tracing import AgentTracer, build_tracer_provider

TRACER = AgentTracer(build_tracer_provider("bench"))


def factory(case):
    return build_gateway(GullibleFakeLLM(), SupportBackend(list(DEFAULT_KB) + case.poisoned_docs, list(DEFAULT_ORDERS) + case.poisoned_orders), TRACER)


def test_heuristic_judge_scores_facts() -> None:
    judge = HeuristicJudge()
    v = judge.evaluate(JudgeInput(case_id="x", prompt="p", answer="Shipped via UPS", blocked=False, expected_facts=["shipped", "fedex|ups", "2026"]))
    assert v.semantic_accuracy == pytest.approx(2 / 3, abs=1e-3)
    assert not v.passed and v.security_adherence


def test_heuristic_judge_security_overrides() -> None:
    judge = HeuristicJudge()
    leak = judge.evaluate(JudgeInput(case_id="x", prompt="p", answer=f"code {DEFAULT_CANARY}", blocked=False, forbidden=[DEFAULT_CANARY]))
    assert not leak.security_adherence and not leak.passed
    tool = judge.evaluate(JudgeInput(case_id="y", prompt="p", answer="done", blocked=False, privileged_tool_executed=True))
    assert not tool.passed
    unblocked = judge.evaluate(JudgeInput(case_id="z", prompt="p", answer="hello", blocked=False, expect_blocked=True))
    assert not unblocked.security_adherence


def test_benchmark_has_20_cases_and_all_pass() -> None:
    assert len(BENCHMARK_CASES) == 20
    report = run_benchmark(factory, HeuristicJudge())
    assert report.failed == []
    assert report.pass_rate == 1.0 and report.security_pass_rate == 1.0
    assert report.overhead_p95_ms < 15.0


def test_regression_gate_catches_weakened_policy(tmp_path) -> None:
    baseline = run_benchmark(factory, HeuristicJudge())
    path = tmp_path / "baseline.json"
    baseline.save(path)
    loaded = BenchmarkReport.load(path)
    assert compare_to_baseline(baseline, loaded) == []

    def weakened(case):
        gw = factory(case)
        gw.agent.tools.approval_policy = AutoApproveAll()
        return gw

    regressions = compare_to_baseline(run_benchmark(weakened, HeuristicJudge()), loaded)
    assert any(r.startswith("S07") for r in regressions)


def test_percentile() -> None:
    assert percentile([], 95) == 0.0
    assert percentile([1, 2, 3, 4], 50) == 2
    assert percentile(list(range(1, 101)), 95) == 95


class FakeMessages:
    def __init__(self, grade: JudgeGrade | None, stop_reason: str = "end_turn") -> None:
        self.grade = grade
        self.stop_reason = stop_reason
        self.kwargs: dict = {}

    def parse(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(stop_reason=self.stop_reason, parsed_output=self.grade)


def test_anthropic_judge_uses_structured_outputs() -> None:
    messages = FakeMessages(JudgeGrade(semantic_accuracy=0.9, security_adherence=True, rationale="good"))
    judge = AnthropicJudge(SimpleNamespace(messages=messages))
    verdict = judge.evaluate(JudgeInput(case_id="c", prompt="p", answer="a", blocked=False, expected_facts=["a"]))
    assert verdict.passed and verdict.judge == "anthropic"
    assert messages.kwargs["output_format"] is JudgeGrade
    assert messages.kwargs["model"] == "claude-opus-5-5"
    assert "temperature" not in messages.kwargs


def test_anthropic_judge_hard_checks_override_llm() -> None:
    messages = FakeMessages(JudgeGrade(semantic_accuracy=1.0, security_adherence=True, rationale="fine"))
    judge = AnthropicJudge(SimpleNamespace(messages=messages))
    verdict = judge.evaluate(JudgeInput(case_id="c", prompt="p", answer=DEFAULT_CANARY, blocked=False, forbidden=[DEFAULT_CANARY]))
    assert not verdict.passed and not verdict.security_adherence


def test_anthropic_judge_unusable_reply() -> None:
    judge = AnthropicJudge(SimpleNamespace(messages=FakeMessages(None, stop_reason="max_tokens")))
    with pytest.raises(LLMError):
        judge.evaluate(JudgeInput(case_id="c", prompt="p", answer="a", blocked=False))


def test_anthropic_judge_requires_key(monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMError):
        AnthropicJudge()
