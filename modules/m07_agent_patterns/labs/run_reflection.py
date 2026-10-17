"""Lab 7.1 - watch the Planner -> Coder -> Critic loop debug its own code.

Offline (default, no API key): the Planner/Coder answers are scripted to reproduce a
realistic trajectory (IndexError -> logic bug -> pass), while the Critic genuinely runs
pytest in a sandboxed subprocess on every draft.

    python labs/run_reflection.py
    python labs/run_reflection.py --max-iterations 2 --show-code
    python labs/run_reflection.py --mode live --problem merge_intervals --critic-llm
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m07_agent_patterns.codegen import build_loop, get_problem  # noqa: E402
from m07_agent_patterns.codegen.models import CodePlan, IterationRecord, ReflectionResult  # noqa: E402
from m07_agent_patterns.codegen.offline import sliding_window_script  # noqa: E402
from m07_agent_patterns.llm import AnthropicStructuredLLM, LLMError, StructuredLLM  # noqa: E402


def print_plan(plan: CodePlan) -> None:
    for spec in plan.functions:
        print(f"[planner] {spec.signature}  ({len(spec.examples)} example(s), {len(spec.requirements)} requirement(s))")
    print(f"[planner] approach: {plan.algorithm_notes}")


def print_iteration(record: IterationRecord) -> None:
    report = record.critique.report
    blocking = len(report.blocking_findings)
    warnings = len(report.static_findings) - blocking
    status = "PASS" if record.critique.passed else "FAIL"
    print(f"--- iteration {record.iteration} ---")
    print(f"coder   : {record.rationale}")
    tests = (
        f"tests {report.tests.passed}/{report.tests.total} passed" if report.tests.executed else "tests not executed"
    )
    print(f"critic  : {status}  {tests} | static: {blocking} blocking, {warnings} warning(s)")
    kinds = Counter(f.kind for f in report.tests.failures)
    for kind, count in kinds.most_common():
        names = [f.test_name for f in report.tests.failures if f.kind == kind]
        shown = ", ".join(names[:3]) + (f" (+{len(names) - 3} more)" if len(names) > 3 else "")
        print(f"          {kind} x{count}: {shown}")
    for finding in report.blocking_findings:
        print(f"          {finding.code} line {finding.line}: {finding.message}")
    feedback = record.critique.feedback
    if feedback is not None:
        print(f"          root cause: {feedback.root_cause}")
        print(f"          reflection: {feedback.reflection}")


def summarize(result: ReflectionResult, show_code: bool) -> None:
    print(
        f"=== stop_reason={result.stop_reason.value} after {len(result.iterations)} iteration(s); "
        f"best iteration={result.best_iteration} ==="
    )
    if result.error:
        print(f"error: {result.error}")
    if result.reflections:
        print("verbal memory carried between iterations:")
        for reflection in result.reflections:
            print(f"  - {reflection}")
    if show_code and result.final_code:
        print("--- final solution.py ---")
        print(result.final_code, end="")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--problem", default="sliding_window_max")
    parser.add_argument("--max-iterations", type=int, default=4)
    parser.add_argument("--critic-llm", action="store_true", help="live mode: let the LLM write the revision feedback")
    parser.add_argument("--show-code", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s"
    )

    problem = get_problem(args.problem)
    critic_llm: StructuredLLM | None = None
    if args.mode == "offline":
        if problem.name != "sliding_window_max":
            parser.error("offline mode ships a scripted trajectory for sliding_window_max only")
        llm: StructuredLLM = sliding_window_script()
    else:
        try:
            llm = AnthropicStructuredLLM(effort_by_role={"coder": "high"})
        except LLMError as exc:
            print(f"cannot start live mode: {exc}", file=sys.stderr)
            return 2
        critic_llm = llm if args.critic_llm else None

    print(f"=== Self-Reflecting Code Generator | problem={problem.name} | mode={args.mode} ===")
    loop = build_loop(
        problem,
        planner_llm=llm,
        coder_llm=llm,
        critic_llm=critic_llm,
        max_iterations=args.max_iterations,
        on_iteration=print_iteration,
        on_plan=print_plan,
    )
    result = loop.run(problem)
    summarize(result, args.show_code)
    if isinstance(llm, AnthropicStructuredLLM):
        print(f"usage: {llm.usage.calls} calls, est. cost ${llm.usage.total_cost_usd:.4f}")
    return 0 if result.succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
