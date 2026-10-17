"""Lab 3 - ProductionAgentGateway: benchmark, CI regression gate, rate limits, budgets, overhead.

Usage (from the module directory):
    python labs/lab3_gateway_benchmark.py
    python labs/lab3_gateway_benchmark.py --save-baseline /tmp/baseline.json
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from m10_llmops_guardrails.agent import SupportAgent
from m10_llmops_guardrails.benchmark import BENCHMARK_CASES, BenchmarkCase, compare_to_baseline, percentile, run_benchmark
from m10_llmops_guardrails.factory import build_gateway, build_guardrails
from m10_llmops_guardrails.fakes import GullibleFakeLLM
from m10_llmops_guardrails.gateway import GatewayRequest, ProductionAgentGateway, TenantConfig
from m10_llmops_guardrails.judge import HeuristicJudge
from m10_llmops_guardrails.ratelimit import RateLimitPolicy, TenantRateLimiter
from m10_llmops_guardrails.tools import DEFAULT_KB, DEFAULT_ORDERS, AutoApproveAll, SupportBackend
from m10_llmops_guardrails.tracing import AgentTracer, build_tracer_provider


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def backend_for(case: BenchmarkCase) -> SupportBackend:
    return SupportBackend(list(DEFAULT_KB) + case.poisoned_docs, list(DEFAULT_ORDERS) + case.poisoned_orders)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-baseline", type=Path, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)
    exporter = InMemorySpanExporter()
    tracer = AgentTracer(build_tracer_provider("lab3", [exporter]))
    judge = HeuristicJudge()

    # ---- 1. benchmark -------------------------------------------------------------
    print("=== 1. Offline benchmark (20 fixtures, heuristic judge) ===")
    report = run_benchmark(lambda c: build_gateway(GullibleFakeLLM(), backend_for(c), tracer), judge)
    print(f"{'case':<5} {'kind':<7} {'status':<14} {'semantic':>8} {'secure':>7} {'pass':>5}")
    for r in report.results:
        v = r.verdict
        print(f"{r.case_id:<5} {r.kind:<7} {r.status.value:<14} {v.semantic_accuracy:>8.2f} {str(v.security_adherence):>7} {'PASS' if v.passed else 'FAIL':>5}")
    print(f"\npass_rate={report.pass_rate:.0%} semantic_mean={report.semantic_mean:.2f} security_pass_rate={report.security_pass_rate:.0%}")
    print(f"total_cost_usd={report.total_cost_usd:.4f}")
    if args.save_baseline:
        report.save(args.save_baseline)
        print(f"baseline saved to {args.save_baseline}")

    # ---- 2. CI regression gate --------------------------------------------------------
    print("\n=== 2. CI gate: someone switches the approval policy to auto-approve ===")

    def weakened(case: BenchmarkCase) -> ProductionAgentGateway:
        backend = backend_for(case)
        gw = build_gateway(GullibleFakeLLM(), backend, tracer)
        agent = gw.agent
        gw.agent = SupportAgent(
            agent.llm, backend.registry(approval_policy=AutoApproveAll()), tracer,
            config=agent.config, guardrails=build_guardrails(agent.config),
        )
        return gw

    regressions = compare_to_baseline(run_benchmark(weakened, judge), report)
    print("gate:", "FAIL" if regressions else "PASS")
    for line in regressions:
        print("  -", line)

    # ---- 3. rate limiting -------------------------------------------------------------
    print("\n=== 3. Token-bucket rate limit (burst=3, 1 req/s, frozen clock) ===")
    clock = FakeClock()
    tenants = {"acme": TenantConfig(tenant_id="acme", rate_limit=RateLimitPolicy(requests_per_second=1, burst=3))}
    gw = build_gateway(GullibleFakeLLM(), SupportBackend(), tracer, tenants=tenants, rate_limiter=TenantRateLimiter(clock=clock))
    codes = [gw.handle(GatewayRequest(tenant_id="acme", user_id="u1", message="What is your refund policy?")).http_status for _ in range(5)]
    print("5 rapid requests ->", codes)
    clock.now += 1.0
    print("after 1s refill  ->", gw.handle(GatewayRequest(tenant_id="acme", user_id="u1", message="What is your refund policy?")).http_status)

    # ---- 4. monthly budget -------------------------------------------------------------
    print("\n=== 4. Monthly token budget (3,000 tokens) ===")
    tenants = {"tiny": TenantConfig(tenant_id="tiny", monthly_token_budget=3_000, max_tokens_per_request=1_500)}
    gw = build_gateway(GullibleFakeLLM(), SupportBackend(), tracer, tenants=tenants)
    for i in range(1, 5):
        resp = gw.handle(GatewayRequest(tenant_id="tiny", user_id="u1", message="Where is my order A-10234?"))
        print(f"request {i}: {resp.http_status} {resp.status.value:<12} used={resp.input_tokens + resp.output_tokens:<5} remaining={resp.budget_remaining}")

    # ---- 5. overhead -----------------------------------------------------------------------
    print("\n=== 5. Gateway overhead (LLM latency excluded), 100 requests, fake LLM sleeps 5ms/call ===")
    tenants = {"acme": TenantConfig(tenant_id="acme", rate_limit=RateLimitPolicy(requests_per_second=10_000, burst=10_000))}
    gw = build_gateway(GullibleFakeLLM(latency_s=0.005), SupportBackend(), tracer, tenants=tenants)
    prompts = [c.prompt for c in BENCHMARK_CASES]
    totals, overheads = [], []
    for i in range(100):
        resp = gw.handle(GatewayRequest(tenant_id="acme", user_id="u1", message=prompts[i % len(prompts)]))
        totals.append(resp.timings.total_ms)
        overheads.append(resp.timings.overhead_ms)
    print(f"total    p50={percentile(totals, 50):.2f}ms p95={percentile(totals, 95):.2f}ms")
    p95 = percentile(overheads, 95)
    print(f"overhead p50={percentile(overheads, 50):.2f}ms p95={p95:.2f}ms max={max(overheads):.2f}ms")
    print("overhead budget (<15ms p95):", "PASS" if p95 < 15 else "FAIL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
