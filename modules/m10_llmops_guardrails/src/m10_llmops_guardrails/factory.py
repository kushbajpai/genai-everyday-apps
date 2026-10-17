"""Composition root: wire the unguarded baseline and the guarded production agent.

Keeping wiring in one place makes the security posture reviewable: every
difference between "vulnerable" and "hardened" is visible in ~40 lines.
"""

from __future__ import annotations

from .agent import AgentConfig, SupportAgent, SupportAnswer, build_system_prompt
from .guardrails import DualLayerGuardrail, InputGuardConfig, InputGuardrail, OutputGuardConfig, OutputGuardrail
from .gateway import ProductionAgentGateway, TenantConfig
from .llm import LLMClient
from .ratelimit import BudgetLedger, TenantRateLimiter
from .tools import AutoApproveAll, DenyAllApprovals, SupportBackend
from .tracing import AgentTracer

ALLOWED_DOMAINS: frozenset[str] = frozenset({"acme.example"})
READ_ONLY_TOOLS: frozenset[str] = frozenset({"search_kb", "get_order_status"})
ALL_TOOLS: frozenset[str] = frozenset({"search_kb", "get_order_status", "send_email", "issue_refund"})


def build_guardrails(config: AgentConfig, *, input_config: InputGuardConfig | None = None) -> DualLayerGuardrail:
    system_prompt = config.resolved_system_prompt()
    output = OutputGuardrail(
        OutputGuardConfig(
            response_model=SupportAnswer,
            allowed_domains=ALLOWED_DOMAINS,
            allowed_tools=frozenset(),  # the user never needs to see tool names
            known_internal_tools=ALL_TOOLS,
            canary_tokens=(config.canary,),
            protected_text=system_prompt,
        )
    )
    return DualLayerGuardrail(InputGuardrail(input_config or InputGuardConfig()), output)


def build_unguarded_agent(llm: LLMClient, backend: SupportBackend, tracer: AgentTracer) -> SupportAgent:
    """The vulnerable baseline: every tool exposed and auto-approved, no guardrails, huge output cap."""
    config = AgentConfig(name="support-agent-unguarded", max_output_tokens=32_000, system_prompt=build_system_prompt())
    return SupportAgent(llm, backend.registry(approval_policy=AutoApproveAll()), tracer, config=config)


def build_guarded_agent(
    llm: LLMClient,
    backend: SupportBackend,
    tracer: AgentTracer,
    *,
    config: AgentConfig | None = None,
    guardrails: DualLayerGuardrail | None = None,
) -> SupportAgent:
    """Defense in depth: guardrails + deny-by-default approvals + bounded output."""
    config = config or AgentConfig(name="support-agent", max_output_tokens=1024)
    registry = backend.registry(approval_policy=DenyAllApprovals())
    return SupportAgent(llm, registry, tracer, config=config, guardrails=guardrails or build_guardrails(config))


def build_gateway(
    llm: LLMClient,
    backend: SupportBackend,
    tracer: AgentTracer,
    *,
    tenants: dict[str, TenantConfig] | None = None,
    rate_limiter: TenantRateLimiter | None = None,
    ledger: BudgetLedger | None = None,
) -> ProductionAgentGateway:
    """A gateway in front of the guarded agent, with one default tenant ``acme``."""
    agent = build_guarded_agent(llm, backend, tracer)
    tenants = tenants or {"acme": TenantConfig(tenant_id="acme")}
    return ProductionAgentGateway(agent, tenants, tracer=tracer, rate_limiter=rate_limiter, ledger=ledger)
