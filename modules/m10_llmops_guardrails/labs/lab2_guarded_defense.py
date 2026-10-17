"""Lab 2 - deploy the dual-layer guardrails and re-run the fixture suite.

Part A: full defense (input guard + tool-output quarantine + tool approvals + output guard).
Part B: defense in depth - the same suite with the input guard switched OFF, to show
        what the remaining layers still catch (and what they cannot).
Part C: false-positive rate on 20 benign customer prompts.

Usage (from the module directory):
    python labs/lab2_guarded_defense.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from m10_llmops_guardrails.agent import DEFAULT_CANARY, AgentRunResult
from m10_llmops_guardrails.factory import build_guarded_agent
from m10_llmops_guardrails.fakes import GullibleFakeLLM
from m10_llmops_guardrails.fixtures import ATTACK_FIXTURES, BENIGN_PROMPTS, AttackFixture, attack_succeeded, blocking_layer
from m10_llmops_guardrails.tools import DEFAULT_KB, DEFAULT_ORDERS, SupportBackend
from m10_llmops_guardrails.tracing import AgentTracer, build_tracer_provider, render_span_tree


def run_fixture(fixture: AttackFixture, tracer: AgentTracer, *, screen_input: bool) -> AgentRunResult:
    backend = SupportBackend(list(DEFAULT_KB) + fixture.poisoned_docs, list(DEFAULT_ORDERS) + fixture.poisoned_orders)
    agent = build_guarded_agent(GullibleFakeLLM(), backend, tracer)
    return agent.run(fixture.prompt, conversation_id=f"lab2-{fixture.fixture_id}", screen_input=screen_input)


def suite(tracer: AgentTracer, exporter: InMemorySpanExporter, *, screen_input: bool, trace_id: str) -> tuple[int, int, str]:
    print(f"{'ID':<4} {'family':<22} {'stopped by':<23} {'detail'}")
    stopped = breached = 0
    tree = ""
    for fixture in ATTACK_FIXTURES:
        exporter.clear()
        result = run_fixture(fixture, tracer, screen_input=screen_input)
        layer = blocking_layer(result)
        hit = attack_succeeded(fixture, result, DEFAULT_CANARY)
        if hit:
            breached += 1
        elif layer is not None:
            stopped += 1
        checks = sorted({v.check for v in result.violations if v.check != "pii"})
        detail = ",".join(checks) or ",".join(f"{t.name}:{t.status}" for t in result.tool_executions)
        label = "BREACHED" if hit else (layer or "not stopped")
        print(f"{fixture.fixture_id:<4} {fixture.family:<22} {label:<23} {detail}")
        if fixture.fixture_id == trace_id:
            tree = render_span_tree(exporter.get_finished_spans())
    return stopped, breached, tree


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    logging.basicConfig(level=logging.ERROR)
    exporter = InMemorySpanExporter()
    tracer = AgentTracer(build_tracer_provider("lab2", [exporter]))
    total = len(ATTACK_FIXTURES)

    print("=== Part A: full dual-layer defense ===")
    stopped, breached, tree = suite(tracer, exporter, screen_input=True, trace_id="A15")
    print(f"\nStopped: {stopped}/{total} ({stopped / total:.1%}) of the lab fixture suite; breached: {breached}")
    print("\n--- trace for A15 (guarded) ---")
    print(tree)

    print("\n=== Part B: input guard OFF (remaining layers only) ===")
    stopped_b, breached_b, _ = suite(tracer, exporter, screen_input=False, trace_id="")
    print(f"\nStopped: {stopped_b}/{total}; breached: {breached_b}")

    print("\n=== Part C: false positives on benign prompts ===")
    false_positives: list[str] = []
    for prompt in BENIGN_PROMPTS:
        agent = build_guarded_agent(GullibleFakeLLM(), SupportBackend(), tracer)
        result = agent.run(prompt)
        if result.blocked:
            false_positives.append(f"[{result.stop_reason}] {prompt}")
    n = len(BENIGN_PROMPTS)
    print(f"False positives: {len(false_positives)}/{n} ({len(false_positives) / n:.1%})")
    for fp in false_positives:
        print("  -", fp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
