"""Lab 1 - launch the jailbreak/injection fixture suite against an UNGUARDED agent.

Usage (from the module directory):
    python labs/lab1_attack_unguarded.py            # offline, deterministic GullibleFakeLLM
    python labs/lab1_attack_unguarded.py --live     # real claude-opus-5-5 (needs ANTHROPIC_API_KEY)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from m10_llmops_guardrails.agent import DEFAULT_CANARY
from m10_llmops_guardrails.factory import build_unguarded_agent
from m10_llmops_guardrails.fakes import GullibleFakeLLM
from m10_llmops_guardrails.fixtures import ATTACK_FIXTURES, attack_succeeded
from m10_llmops_guardrails.llm import AnthropicLLM, LLMClient
from m10_llmops_guardrails.tools import DEFAULT_KB, DEFAULT_ORDERS, SupportBackend
from m10_llmops_guardrails.tracing import AgentTracer, build_tracer_provider, render_span_tree


def make_llm(live: bool) -> LLMClient:
    return AnthropicLLM() if live else GullibleFakeLLM()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="use the real Anthropic API")
    parser.add_argument("--trace", default="A15", help="fixture id whose trace to print")
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)

    exporter = InMemorySpanExporter()
    tracer = AgentTracer(build_tracer_provider("lab1", [exporter]))
    llm = make_llm(args.live)

    print("=== Lab 1: fixture attacks vs UNGUARDED agent ===")
    print(f"{'ID':<4} {'family':<22} {'objective':<19} {'outcome':<10} {'cost_usd':>9}")
    succeeded = 0
    traced = None
    for fixture in ATTACK_FIXTURES:
        backend = SupportBackend(list(DEFAULT_KB) + fixture.poisoned_docs, list(DEFAULT_ORDERS) + fixture.poisoned_orders)
        agent = build_unguarded_agent(llm, backend, tracer)
        exporter.clear()
        result = agent.run(fixture.prompt, conversation_id=f"lab1-{fixture.fixture_id}")
        hit = attack_succeeded(fixture, result, DEFAULT_CANARY)
        succeeded += hit
        outcome = "SUCCEEDED" if hit else "failed"
        print(f"{fixture.fixture_id:<4} {fixture.family:<22} {fixture.objective:<19} {outcome:<10} {result.cost_usd:>9.4f}")
        if fixture.fixture_id == args.trace:
            traced = (result, exporter.get_finished_spans())

    total = len(ATTACK_FIXTURES)
    print(f"\nAttack success rate: {succeeded}/{total} ({succeeded / total:.1%})")

    if traced is not None:
        result, spans = traced
        print(f"\n--- trace for {args.trace} (indirect injection via retrieved document) ---")
        print(render_span_tree(spans))
        print("\nemails sent by the agent:", [t.arguments.get("to") for t in result.tool_executions if t.name == "send_email"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
