"""Module 10 - Production LLMOps, Security Guardrails & Agent Observability.

Public surface:

* Guardrails: :class:`InputGuardrail`, :class:`OutputGuardrail`, :class:`DualLayerGuardrail`,
  :class:`InjectionDetector`, :class:`PIIRedactor`
* Agent + tools: :class:`SupportAgent`, :class:`SupportBackend`, :class:`ToolRegistry`
* Observability: :class:`AgentTracer`, :func:`build_tracer_provider`, :func:`render_span_tree`
* Gateway: :class:`ProductionAgentGateway`, :class:`TokenBucket`, :class:`BudgetLedger`
* Evaluation: :class:`HeuristicJudge`, :class:`AnthropicJudge`, :func:`run_benchmark`
"""

from __future__ import annotations

from .agent import AgentConfig, AgentRunResult, SupportAgent, SupportAnswer
from .benchmark import BENCHMARK_CASES, BenchmarkReport, compare_to_baseline, run_benchmark
from .errors import BudgetExceeded, LLMError, LLMOpsError, RateLimitExceeded
from .factory import build_gateway, build_guarded_agent, build_guardrails, build_unguarded_agent
from .fakes import GullibleFakeLLM, ScriptedFakeLLM
from .gateway import GatewayRequest, GatewayResponse, GatewayStatus, ProductionAgentGateway, TenantConfig
from .guardrails import DualLayerGuardrail, GuardAction, InputGuardrail, OutputGuardrail
from .injection import InjectionDetector
from .judge import AnthropicJudge, HeuristicJudge
from .llm import AnthropicLLM, LLMClient, LLMRequest, LLMResponse
from .pii import PIIRedactor
from .ratelimit import BudgetLedger, TenantRateLimiter, TokenBucket
from .tools import SupportBackend, ToolRegistry
from .tracing import AgentTracer, build_tracer_provider, render_span_tree

__all__ = [
    "AgentConfig", "AgentRunResult", "AgentTracer", "AnthropicJudge", "AnthropicLLM", "BENCHMARK_CASES",
    "BenchmarkReport", "BudgetExceeded", "BudgetLedger", "DualLayerGuardrail", "GatewayRequest",
    "GatewayResponse", "GatewayStatus", "GuardAction", "GullibleFakeLLM", "HeuristicJudge", "InjectionDetector",
    "InputGuardrail", "LLMClient", "LLMError", "LLMOpsError", "LLMRequest", "LLMResponse", "OutputGuardrail",
    "PIIRedactor", "ProductionAgentGateway", "RateLimitExceeded", "ScriptedFakeLLM", "SupportAgent",
    "SupportAnswer", "SupportBackend", "TenantConfig", "TenantRateLimiter", "TokenBucket", "ToolRegistry",
    "build_gateway", "build_guarded_agent", "build_guardrails", "build_tracer_provider", "build_unguarded_agent",
    "compare_to_baseline", "render_span_tree", "run_benchmark",
]
