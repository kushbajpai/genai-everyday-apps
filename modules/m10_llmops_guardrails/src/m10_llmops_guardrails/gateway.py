"""ProductionAgentGateway: the policy enforcement point in front of the agent.

Request pipeline (each stage is a span under ``gateway.request``)::

    request ─► tenant lookup ─► rate limit ─► input guardrail ─► budget reserve
                 403             429            422 (blocked)      402
            ─► agent run (chat / execute_tool spans, tool-output quarantine, output guardrail)
            ─► budget commit ─► response (200 / 422 blocked_output / 502 llm error)

Cheap, deterministic rejections happen first so that abusive traffic is turned away
before it costs a token. The budget is *reserved* before the run and *committed* with
actual usage afterwards, and the reservation doubles as the agent's hard token cap -
so a single request can never spend more than its reservation (denial-of-wallet).
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Mapping
from enum import StrEnum

from opentelemetry.trace import SpanKind, Status, StatusCode
from pydantic import BaseModel, Field

from .agent import BLOCKED_INPUT_MESSAGE, BLOCKED_OUTPUT_MESSAGE, SupportAgent, ToolExecution
from .errors import BudgetExceeded, RateLimitExceeded, UnknownTenantError
from .guardrails import Violation
from .llm import cost_usd, estimate_tokens
from .ratelimit import BudgetLedger, RateLimitPolicy, TenantRateLimiter
from .tracing import APP_COST_USD, APP_TENANT_ID, GEN_AI_USAGE_INPUT_TOKENS, GEN_AI_USAGE_OUTPUT_TOKENS, AgentTracer

logger = logging.getLogger(__name__)

MIN_OUTPUT_TOKENS = 256


class TenantConfig(BaseModel):
    tenant_id: str
    rate_limit: RateLimitPolicy = Field(default_factory=RateLimitPolicy)
    monthly_token_budget: int = Field(default=2_000_000, ge=0)
    max_tokens_per_request: int = Field(default=8_000, ge=MIN_OUTPUT_TOKENS)


class GatewayRequest(BaseModel):
    tenant_id: str = Field(min_length=1, max_length=64)
    user_id: str = Field(min_length=1, max_length=128)
    message: str = Field(max_length=1_000_000)
    conversation_id: str | None = None


class GatewayStatus(StrEnum):
    OK = "ok"
    BLOCKED_INPUT = "blocked_input"
    BLOCKED_OUTPUT = "blocked_output"
    RATE_LIMITED = "rate_limited"
    OVER_BUDGET = "over_budget"
    UNKNOWN_TENANT = "unknown_tenant"
    ERROR = "error"


HTTP_STATUS: dict[GatewayStatus, int] = {
    GatewayStatus.OK: 200,
    GatewayStatus.BLOCKED_INPUT: 422,
    GatewayStatus.BLOCKED_OUTPUT: 422,
    GatewayStatus.RATE_LIMITED: 429,
    GatewayStatus.OVER_BUDGET: 402,
    GatewayStatus.UNKNOWN_TENANT: 403,
    GatewayStatus.ERROR: 502,
}


class GatewayTimings(BaseModel):
    total_ms: float = 0.0
    llm_ms: float = 0.0
    overhead_ms: float = 0.0


class GatewayResponse(BaseModel):
    status: GatewayStatus
    http_status: int
    answer: str | None = None
    parsed: dict[str, object] | None = None
    trace_id: str = ""
    conversation_id: str | None = None
    violations: list[Violation] = Field(default_factory=list)
    tool_executions: list[ToolExecution] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    retry_after_s: float | None = None
    budget_remaining: int | None = None
    timings: GatewayTimings = Field(default_factory=GatewayTimings)


def _user_hash(user_id: str) -> str:
    """Pseudonymous user id for traces (never ship raw user ids to a tracing vendor)."""
    return hashlib.sha256(user_id.encode()).hexdigest()[:16]


class ProductionAgentGateway:
    def __init__(
        self,
        agent: SupportAgent,
        tenants: Mapping[str, TenantConfig],
        *,
        tracer: AgentTracer | None = None,
        rate_limiter: TenantRateLimiter | None = None,
        ledger: BudgetLedger | None = None,
    ) -> None:
        if agent.guardrails is None:
            raise ValueError("ProductionAgentGateway requires an agent configured with guardrails")
        self.agent = agent
        self.tenants = dict(tenants)
        self.tracer = tracer or agent.tracer
        self.rate_limiter = rate_limiter or TenantRateLimiter()
        self.ledger = ledger or BudgetLedger()
        self._system_tokens = estimate_tokens(agent.system_prompt)

    def _tenant(self, tenant_id: str) -> TenantConfig:
        tenant = self.tenants.get(tenant_id)
        if tenant is None:
            raise UnknownTenantError(tenant_id)
        return tenant

    def handle(self, request: GatewayRequest) -> GatewayResponse:
        started = time.perf_counter()
        response = GatewayResponse(status=GatewayStatus.ERROR, http_status=502, conversation_id=request.conversation_id)
        llm_s = 0.0
        with self.tracer.span(
            "gateway.request",
            kind=SpanKind.SERVER,
            **{APP_TENANT_ID: request.tenant_id, "app.user.hash": _user_hash(request.user_id)},
        ) as root:
            response.trace_id = format(root.get_span_context().trace_id, "032x")
            try:
                tenant = self._tenant(request.tenant_id)

                with self.tracer.span("gateway.rate_limit"):
                    self.rate_limiter.check(tenant.tenant_id, tenant.rate_limit)

                verdict = self.agent.screen_input(request.message)
                if verdict is None:  # unreachable: the constructor requires guardrails
                    raise RuntimeError("agent has no guardrails")
                response.violations.extend(verdict.violations)
                if verdict.blocked:
                    response.status = GatewayStatus.BLOCKED_INPUT
                    response.answer = BLOCKED_INPUT_MESSAGE
                    return response

                with self.tracer.span("gateway.budget.reserve") as b_span:
                    remaining = self.ledger.remaining(tenant.tenant_id, tenant.monthly_token_budget)
                    minimum = self._system_tokens + estimate_tokens(verdict.sanitized_text) + MIN_OUTPUT_TOKENS
                    wanted = min(tenant.max_tokens_per_request, remaining)
                    if wanted < minimum:
                        raise BudgetExceeded(tenant.tenant_id, minimum, remaining)
                    reservation = self.ledger.reserve(tenant.tenant_id, wanted, tenant.monthly_token_budget)
                    b_span.set_attribute("app.budget.reserved_tokens", reservation.tokens)

                try:
                    result = self.agent.run(
                        verdict.sanitized_text,
                        conversation_id=request.conversation_id,
                        tenant_id=tenant.tenant_id,
                        screen_input=False,
                        token_cap=reservation.tokens,
                    )
                except Exception:
                    self.ledger.release(reservation)
                    raise
                llm_s = result.llm_latency_s

                with self.tracer.span("gateway.budget.commit") as c_span:
                    self.ledger.commit(reservation, result.total_tokens)
                    c_span.set_attribute("app.budget.committed_tokens", result.total_tokens)

                response.conversation_id = result.conversation_id
                response.violations.extend(v for v in result.violations if v not in response.violations)
                response.tool_executions = result.tool_executions
                response.input_tokens = result.input_tokens
                response.output_tokens = result.output_tokens
                response.cost_usd = round(cost_usd(result.input_tokens, result.output_tokens), 8)
                response.answer = result.final_text
                response.parsed = result.parsed
                response.budget_remaining = self.ledger.remaining(tenant.tenant_id, tenant.monthly_token_budget)
                if result.stop_reason == "blocked_output":
                    response.status = GatewayStatus.BLOCKED_OUTPUT
                elif result.stop_reason in ("llm_error", "max_steps", "token_cap"):
                    response.status = GatewayStatus.ERROR
                    response.answer = BLOCKED_OUTPUT_MESSAGE
                else:
                    response.status = GatewayStatus.OK
            except UnknownTenantError:
                response.status = GatewayStatus.UNKNOWN_TENANT
                response.answer = "Unknown tenant."
            except RateLimitExceeded as exc:
                response.status = GatewayStatus.RATE_LIMITED
                response.retry_after_s = round(exc.retry_after_s, 3)
                response.answer = "Too many requests."
            except BudgetExceeded as exc:
                response.status = GatewayStatus.OVER_BUDGET
                response.budget_remaining = exc.remaining
                response.answer = "Monthly token budget exhausted."
            except Exception as exc:  # last-resort boundary: never leak internals to the caller
                logger.exception("gateway failure tenant=%s", request.tenant_id)
                root.record_exception(exc)
                response.status = GatewayStatus.ERROR
                response.answer = BLOCKED_OUTPUT_MESSAGE
            finally:
                response.http_status = HTTP_STATUS[response.status]
                total_s = time.perf_counter() - started
                response.timings = GatewayTimings(
                    total_ms=round(total_s * 1000, 3),
                    llm_ms=round(llm_s * 1000, 3),
                    overhead_ms=round((total_s - llm_s) * 1000, 3),
                )
                root.set_attributes(
                    {
                        "app.gateway.status": response.status.value,
                        "http.response.status_code": response.http_status,
                        GEN_AI_USAGE_INPUT_TOKENS: response.input_tokens,
                        GEN_AI_USAGE_OUTPUT_TOKENS: response.output_tokens,
                        APP_COST_USD: response.cost_usd,
                        "app.gateway.overhead_ms": response.timings.overhead_ms,
                    }
                )
                if response.status is not GatewayStatus.OK:
                    root.set_status(Status(StatusCode.ERROR, response.status.value))
        return response
