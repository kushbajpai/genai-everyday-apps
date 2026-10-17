"""Critic behaviour and the Planner -> Coder -> Critic reflection loop."""

from __future__ import annotations

import pytest

from m07_agent_patterns.codegen.agents import CoderAgent, PlannerAgent, PlanningError, strip_markdown_fences
from m07_agent_patterns.codegen.critic import CodeCritic, build_plan_example_tests, deterministic_feedback
from m07_agent_patterns.codegen.loop import ReflectionLoop, build_loop
from m07_agent_patterns.codegen.models import CodeDraft, CodePlan, FunctionExample, RevisionFeedback, StopReason
from m07_agent_patterns.codegen.offline import (
    DRAFT_1_INDEX_ERROR,
    DRAFT_2_STALE_INDEX,
    DRAFT_3_CORRECT,
    SLIDING_WINDOW_PLAN,
    sliding_window_script,
)
from m07_agent_patterns.codegen.problems import MERGE_INTERVALS, SLIDING_WINDOW_MAX, get_problem
from m07_agent_patterns.codegen.sandbox import SubprocessSandbox
from m07_agent_patterns.llm import LLMTransportError, ScriptedLLM


class SpySandbox(SubprocessSandbox):
    def __init__(self) -> None:
        super().__init__()
        self.runs = 0

    def run_python(self, workdir, args):  # type: ignore[no-untyped-def,override]
        self.runs += 1
        return super().run_python(workdir, args)


# ----------------------------------------------------------------- critic
def test_plan_examples_become_isolated_pytest_functions() -> None:
    source = build_plan_example_tests(SLIDING_WINDOW_PLAN)
    assert source is not None
    compile(source, "test_plan_examples.py", "exec")  # syntactically valid (compiled, never executed)
    assert source.count("def test_plan_sliding_window_max_example_") == 3
    assert "pytest.raises(ValueError)" in source
    assert build_plan_example_tests(None) is None


def test_example_schema_rejects_ambiguous_examples() -> None:
    with pytest.raises(ValueError):
        FunctionExample(args_json="[1]", expected_json="1", raises="ValueError")
    with pytest.raises(ValueError):
        FunctionExample(args_json="{}", expected_json="1")


def test_critic_reports_index_error_with_location() -> None:
    critique = CodeCritic(SLIDING_WINDOW_MAX).evaluate(DRAFT_1_INDEX_ERROR, SLIDING_WINDOW_PLAN)
    assert not critique.passed
    kinds = {f.kind for f in critique.report.tests.failures}
    assert kinds == {"IndexError"}
    assert critique.feedback is not None
    assert "solution.py:10" in critique.feedback.root_cause
    assert "nums[start + offset]" in critique.feedback.root_cause


def test_critic_reports_logic_bug_as_assertion_with_failing_check() -> None:
    critique = CodeCritic(SLIDING_WINDOW_MAX).evaluate(DRAFT_2_STALE_INDEX, SLIDING_WINDOW_PLAN)
    assert not critique.passed
    assert {f.kind for f in critique.report.tests.failures} == {"AssertionError"}
    assert critique.feedback is not None
    assert "Failing check: `assert sliding_window_max(" in critique.feedback.revision_instructions[0]
    assert 0 < critique.report.score < 1


def test_critic_passes_correct_code() -> None:
    critique = CodeCritic(SLIDING_WINDOW_MAX).evaluate(DRAFT_3_CORRECT, SLIDING_WINDOW_PLAN)
    assert critique.passed and critique.feedback is None
    assert critique.report.tests.passed == 12 and critique.report.score == 1.0


def test_critic_refuses_to_execute_policy_violations() -> None:
    sandbox = SpySandbox()
    malicious = "import os\n\ndef sliding_window_max(nums: list[int], k: int) -> list[int]:\n    os.system('id')\n    return []\n"
    critique = CodeCritic(SLIDING_WINDOW_MAX, sandbox=sandbox).evaluate(malicious, None)
    assert not critique.passed
    assert sandbox.runs == 0
    assert critique.report.tests.executed is False
    assert critique.feedback is not None and "AST010" in critique.feedback.revision_instructions[0]


def test_critic_handles_syntax_errors_and_import_time_crashes() -> None:
    critic = CodeCritic(SLIDING_WINDOW_MAX)
    broken = critic.evaluate("def sliding_window_max(nums, k)\n    return []\n", None)
    assert not broken.report.syntax_ok and broken.feedback is not None
    crashing = critic.evaluate(
        "X = [1][5]\n\ndef sliding_window_max(nums: list[int], k: int) -> list[int]:\n    return []\n", None
    )
    assert not crashing.passed
    assert crashing.report.tests.errors >= 1


def test_critic_times_out_infinite_loops() -> None:
    from m07_agent_patterns.codegen.sandbox import SandboxLimits

    looping = "def sliding_window_max(nums: list[int], k: int) -> list[int]:\n    while True:\n        k += 1\n"
    critic = CodeCritic(SLIDING_WINDOW_MAX, sandbox=SubprocessSandbox(SandboxLimits(timeout_s=3.0)))
    critique = critic.evaluate(looping, None)
    assert critique.report.tests.timed_out and not critique.passed
    assert critique.feedback is not None
    assert any("time limit" in step for step in critique.feedback.revision_instructions)


def test_critic_llm_feedback_and_fallback() -> None:
    llm_feedback = RevisionFeedback(
        root_cause="off-by-one", revision_instructions=["use range(k)"], reflection="mind bounds"
    )
    scripted = ScriptedLLM({"critic": [llm_feedback, LLMTransportError("down")]})
    critic = CodeCritic(SLIDING_WINDOW_MAX, llm=scripted)
    first = critic.evaluate(DRAFT_1_INDEX_ERROR, SLIDING_WINDOW_PLAN)
    assert first.feedback == llm_feedback
    assert "IndexError" in scripted.calls[0].prompt and "  10 |" in scripted.calls[0].prompt
    second = critic.evaluate(DRAFT_1_INDEX_ERROR, SLIDING_WINDOW_PLAN)
    assert second.feedback is not None and "IndexError" in second.feedback.root_cause  # deterministic fallback


def test_deterministic_feedback_reflection_is_one_actionable_sentence() -> None:
    report = CodeCritic(SLIDING_WINDOW_MAX).check(DRAFT_1_INDEX_ERROR, SLIDING_WINDOW_PLAN)
    feedback = deterministic_feedback(report)
    assert feedback.reflection.startswith("A previous attempt failed with IndexError")


# ----------------------------------------------------------------- loop
def test_offline_trajectory_index_error_then_logic_bug_then_pass() -> None:
    llm = sliding_window_script()
    seen: list[int] = []
    loop = build_loop(
        SLIDING_WINDOW_MAX, planner_llm=llm, coder_llm=llm, on_iteration=lambda r: seen.append(r.iteration)
    )
    result = loop.run(SLIDING_WINDOW_MAX)
    assert result.stop_reason is StopReason.PASSED and result.succeeded
    assert seen == [1, 2, 3]
    first, second, third = result.iterations
    assert {f.kind for f in first.critique.report.tests.failures} == {"IndexError"}
    assert {f.kind for f in second.critique.report.tests.failures} == {"AssertionError"}
    assert third.critique.passed
    assert result.final_code == DRAFT_3_CORRECT and result.best_iteration == 3
    assert len(result.reflections) == 2


def test_verbal_memory_and_feedback_reach_the_coder_prompt() -> None:
    llm = sliding_window_script()
    build_loop(SLIDING_WINDOW_MAX, planner_llm=llm, coder_llm=llm).run(SLIDING_WINDOW_MAX)
    coder_prompts = [c.prompt for c in llm.calls_for("coder")]
    assert "Lessons from earlier attempts" not in coder_prompts[0]
    assert "Iteration 1: A previous attempt failed with IndexError" in coder_prompts[1]
    assert "nums[start + offset]" in coder_prompts[1]  # previous code, line-numbered
    assert "Iteration 2: A previous attempt failed with AssertionError" in coder_prompts[2]


def test_loop_stops_at_max_iterations_and_keeps_best_attempt() -> None:
    drafts = [
        CodeDraft(module_code=DRAFT_1_INDEX_ERROR, rationale="a"),
        CodeDraft(module_code=DRAFT_2_STALE_INDEX, rationale="b"),
    ]
    llm = ScriptedLLM({"planner": [SLIDING_WINDOW_PLAN], "coder": drafts})
    result = build_loop(SLIDING_WINDOW_MAX, planner_llm=llm, coder_llm=llm, max_iterations=2).run(SLIDING_WINDOW_MAX)
    assert result.stop_reason is StopReason.MAX_ITERATIONS
    assert len(result.iterations) == 2
    assert result.best_iteration == 2  # higher pass ratio than the IndexError draft
    assert llm.remaining()["coder"] == 0


def test_loop_detects_stagnation() -> None:
    same = CodeDraft(module_code=DRAFT_1_INDEX_ERROR, rationale="same")
    llm = ScriptedLLM({"planner": [SLIDING_WINDOW_PLAN], "coder": [same, same, same, same]})
    sandbox = SpySandbox()
    loop = ReflectionLoop(
        PlannerAgent(llm),
        CoderAgent(llm),
        CodeCritic(SLIDING_WINDOW_MAX, sandbox=sandbox),
        max_iterations=6,
        stagnation_limit=2,
    )
    result = loop.run(SLIDING_WINDOW_MAX)
    assert result.stop_reason is StopReason.STAGNATED
    assert len(result.iterations) == 3
    assert sandbox.runs == 1  # identical code is never re-executed
    assert "byte-identical" in result.iterations[-1].critique.feedback.revision_instructions[0]  # type: ignore[union-attr]


def test_loop_reports_llm_failure_without_crashing() -> None:
    llm = ScriptedLLM(
        {
            "planner": [SLIDING_WINDOW_PLAN],
            "coder": [CodeDraft(module_code=DRAFT_1_INDEX_ERROR, rationale="x"), LLMTransportError("529 overloaded")],
        }
    )
    result = build_loop(SLIDING_WINDOW_MAX, planner_llm=llm, coder_llm=llm).run(SLIDING_WINDOW_MAX)
    assert result.stop_reason is StopReason.LLM_FAILURE
    assert result.error and "529" in result.error
    assert result.best_iteration == 1


def test_planner_retries_when_entrypoint_missing_then_fails() -> None:
    wrong = SLIDING_WINDOW_PLAN.model_copy(
        update={"functions": [SLIDING_WINDOW_PLAN.functions[0].model_copy(update={"name": "helper"})]}
    )
    llm = ScriptedLLM({"planner": [wrong, SLIDING_WINDOW_PLAN]})
    assert PlannerAgent(llm).plan(SLIDING_WINDOW_MAX).functions[0].name == "sliding_window_max"
    assert "omitted required functions" in llm.calls[1].prompt
    failing = ScriptedLLM({"planner": [wrong, wrong]})
    result = build_loop(SLIDING_WINDOW_MAX, planner_llm=failing, coder_llm=failing).run(SLIDING_WINDOW_MAX)
    assert result.stop_reason is StopReason.LLM_FAILURE and result.plan is None
    with pytest.raises(PlanningError):
        PlannerAgent(ScriptedLLM({"planner": [wrong, wrong]})).plan(SLIDING_WINDOW_MAX)


def test_coder_strips_markdown_fences() -> None:
    assert strip_markdown_fences("```python\nx = 1\n```") == "x = 1"
    assert strip_markdown_fences("x = 1") == "x = 1"


def test_loop_validates_budget_arguments() -> None:
    llm = ScriptedLLM({})
    with pytest.raises(ValueError):
        ReflectionLoop(PlannerAgent(llm), CoderAgent(llm), CodeCritic(SLIDING_WINDOW_MAX), max_iterations=0)


def test_problem_registry() -> None:
    assert get_problem("merge_intervals") is MERGE_INTERVALS
    with pytest.raises(KeyError):
        get_problem("nope")
    assert isinstance(SLIDING_WINDOW_PLAN, CodePlan)


def test_critic_and_planner_prompts_keep_headings_at_line_start() -> None:
    scripted = ScriptedLLM({"critic": [RevisionFeedback(root_cause="x", revision_instructions=["y"], reflection="z")]})
    CodeCritic(SLIDING_WINDOW_MAX, llm=scripted).evaluate(DRAFT_1_INDEX_ERROR, SLIDING_WINDOW_PLAN)
    planner_llm = sliding_window_script()
    PlannerAgent(planner_llm).plan(SLIDING_WINDOW_MAX)
    for call in [*scripted.calls, *planner_llm.calls]:
        headings = [line for line in call.prompt.splitlines() if line.lstrip().startswith("## ")]
        assert headings and all(line.startswith("## ") for line in headings)
