"""Lab 7.2 - run the AutonomousResearchAnalyst end to end.

Offline (default): model answers are scripted; mock search/fetch, quote verification,
dynamic re-planning, heuristic audits, the evaluation loop and the citation guard run for real.

    python labs/run_research_analyst.py
    python labs/run_research_analyst.py --json-out /tmp/report.json
    python labs/run_research_analyst.py --mode live --question "Is sodium-ion viable for grid storage?"
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m07_agent_patterns.llm import AnthropicStructuredLLM, LLMError, StructuredLLM  # noqa: E402
from m07_agent_patterns.research import AutonomousResearchAnalyst, ResearchAnalystError, build_mock_tools  # noqa: E402
from m07_agent_patterns.research.models import ResearchReport  # noqa: E402
from m07_agent_patterns.research.offline import DEMO_QUESTION, demo_script  # noqa: E402


def print_trace(result: ResearchReport) -> None:
    print("[plan v1]")
    for task in result.initial_plan.subtasks:
        deps = f" (after {', '.join(task.depends_on)})" if task.depends_on else ""
        print(f"  {task.id}: {task.search_query!r}{deps}")
    print("[execution]")
    for execution in result.executions:
        extra = f" trigger={execution.trigger.value}" if execution.trigger else ""
        rejected = f" rejected={execution.rejected_findings}" if execution.rejected_findings else ""
        print(
            f"  {execution.subtask.id:<3} {execution.status.value:<9} hits={execution.hits} "
            f"fetched={len(execution.fetched_urls)} findings={len(execution.findings)}{rejected}{extra}"
        )
    for event in result.replan_events:
        print(
            f"[replan] {event.failed_subtask_id} {event.trigger.value} -> {event.action} "
            f"via {event.source} (plan v{event.plan_version_after}): {event.reason}"
        )
    for number, verdict in enumerate(result.evaluations, start=1):
        print(
            f"[evaluation {number}] {verdict.verdict} coverage={verdict.coverage_score:.2f} "
            f"balance={verdict.balance_score:.2f}"
        )
        for issue in verdict.issues:
            print(f"    - {issue.category}/{issue.severity} ({issue.origin}): {issue.description}")
    m = result.metrics
    print(
        f"[metrics] search={m.search_calls} fetch={m.fetch_calls} replans={m.replans} "
        f"eval_rounds={m.evaluation_rounds} followups={m.followups_executed} citations_dropped={m.citations_dropped}"
    )
    print(f"[metrics] llm_calls={dict(sorted(m.llm_calls.items()))}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--question", default=DEMO_QUESTION)
    parser.add_argument("--json-out", type=Path, help="write the full ResearchReport as JSON")
    parser.add_argument("--fail-url", action="append", default=[], help="make the mock fetch tool fail for this URL")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.ERROR, format="%(levelname)s %(name)s: %(message)s"
    )

    if args.mode == "offline":
        if args.question != DEMO_QUESTION:
            parser.error("offline mode scripts the demo question only; use --mode live for custom questions")
        llm: StructuredLLM = demo_script()
    else:
        try:
            llm = AnthropicStructuredLLM(effort_by_role={"planner": "high", "evaluator": "high"})
        except LLMError as exc:
            print(f"cannot start live mode: {exc}", file=sys.stderr)
            return 2

    search, fetch = build_mock_tools(failing_urls=args.fail_url)
    print(f"=== AutonomousResearchAnalyst | mode={args.mode} ===")
    print(f"question: {args.question}")
    try:
        result = AutonomousResearchAnalyst(llm, search, fetch).run(args.question)
    except (ResearchAnalystError, LLMError) as exc:
        print(f"run failed: {exc}", file=sys.stderr)
        return 1
    print_trace(result)
    print()
    print(result.to_markdown(), end="")
    if args.json_out:
        args.json_out.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        print(f"\n(wrote {args.json_out})")
    if isinstance(llm, AnthropicStructuredLLM):
        print(f"usage: {llm.usage.calls} calls, est. cost ${llm.usage.total_cost_usd:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
