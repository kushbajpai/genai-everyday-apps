"""OpenTelemetry tracing + metrics for agent runs, using GenAI semantic conventions.

Span hierarchy produced by the agent and gateway::

    gateway.request                    (SERVER)
    ├── gateway.rate_limit
    ├── guardrail.input
    ├── gateway.budget.reserve
    ├── invoke_agent support-agent     (INTERNAL)
    │   ├── chat claude-opus-5-5       (CLIENT)  gen_ai.usage.*, app.cost.usd
    │   ├── execute_tool search_kb     (INTERNAL) app.tool.status
    │   │   └── guardrail.tool_output
    │   ├── chat claude-opus-5-5
    │   └── guardrail.output
    └── gateway.budget.commit

Design decisions:

* **No global provider mutation.** ``trace.set_tracer_provider`` can only be called once
  per process, which makes tests order-dependent. :class:`AgentTracer` takes an explicit
  ``TracerProvider`` instead; production wires one provider at startup.
* **No raw prompt text in attributes by default.** Prompts contain PII; spans are
  shipped to third-party backends. Content capture is opt-in and always redacted.
* **Cost is a first-class attribute and metric** (``app.cost.usd``), computed from
  ``response.usage`` - not from local token estimates.

Langfuse accepts OTLP/HTTP traces natively (``/api/public/otel``) and understands the
``gen_ai.*`` attributes, so it can be a backend without any Langfuse SDK. Any other
OTLP backend (Jaeger, Tempo, Honeycomb, Datadog) works the same way.
"""

from __future__ import annotations

import base64
import logging
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.metrics import Meter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import Span, SpanKind, Status, StatusCode

from .llm import PROVIDER_NAME, LLMResponse, cost_usd

logger = logging.getLogger(__name__)

# GenAI semantic-convention attribute names (opentelemetry semconv, gen_ai.* namespace).
GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_PROVIDER_NAME = "gen_ai.provider.name"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_REQUEST_MAX_TOKENS = "gen_ai.request.max_tokens"
GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
GEN_AI_RESPONSE_ID = "gen_ai.response.id"
GEN_AI_RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
GEN_AI_AGENT_NAME = "gen_ai.agent.name"
GEN_AI_CONVERSATION_ID = "gen_ai.conversation.id"
GEN_AI_TOOL_NAME = "gen_ai.tool.name"
GEN_AI_TOOL_CALL_ID = "gen_ai.tool.call.id"
GEN_AI_TOOL_TYPE = "gen_ai.tool.type"
GEN_AI_TOKEN_TYPE = "gen_ai.token.type"

# Application-specific attributes live under our own namespace.
APP_COST_USD = "app.cost.usd"
APP_TENANT_ID = "app.tenant.id"
APP_LLM_LATENCY_MS = "app.llm.latency_ms"
APP_TOOL_STATUS = "app.tool.status"
APP_TOOL_PRIVILEGE = "app.tool.privilege"
APP_GUARD_STAGE = "app.guardrail.stage"
APP_GUARD_ACTION = "app.guardrail.action"
APP_GUARD_SCORE = "app.guardrail.score"
APP_GUARD_CATEGORIES = "app.guardrail.categories"
APP_GUARD_CHECKS = "app.guardrail.checks"
APP_AGENT_STEPS = "app.agent.steps"
APP_AGENT_STOP = "app.agent.stop_reason"

INSTRUMENTATION_SCOPE = "m10_llmops_guardrails"


def build_tracer_provider(
    service_name: str = "agent-gateway",
    exporters: Sequence[SpanExporter] = (),
    *,
    batch: bool = False,
) -> TracerProvider:
    """Create a TracerProvider. Use ``batch=True`` in production (non-blocking export)."""
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    for exporter in exporters:
        processor = BatchSpanProcessor(exporter) if batch else SimpleSpanProcessor(exporter)
        provider.add_span_processor(processor)
    return provider


def langfuse_otlp_config(public_key: str, secret_key: str, host: str = "https://cloud.langfuse.com") -> dict[str, Any]:
    """Endpoint + headers for exporting OTLP/HTTP traces to Langfuse.

    Usage (requires ``pip install opentelemetry-exporter-otlp-proto-http``)::

        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        cfg = langfuse_otlp_config(pk, sk)
        provider = build_tracer_provider(exporters=[OTLPSpanExporter(**cfg)], batch=True)
    """
    token = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
    return {
        "endpoint": f"{host.rstrip('/')}/api/public/otel/v1/traces",
        "headers": {"Authorization": f"Basic {token}"},
    }


class AgentTracer:
    """Thin facade over an OTel tracer (+ optional meter) with GenAI-aware helpers."""

    def __init__(
        self,
        tracer_provider: TracerProvider | trace.TracerProvider | None = None,
        meter_provider: MeterProvider | None = None,
    ) -> None:
        provider = tracer_provider or trace.get_tracer_provider()
        self.tracer = provider.get_tracer(INSTRUMENTATION_SCOPE)
        self._meter: Meter | None = meter_provider.get_meter(INSTRUMENTATION_SCOPE) if meter_provider else None
        if self._meter is not None:
            self._token_hist = self._meter.create_histogram(
                "gen_ai.client.token.usage", unit="{token}", description="Tokens per LLM call"
            )
            self._duration_hist = self._meter.create_histogram(
                "gen_ai.client.operation.duration", unit="s", description="LLM call duration"
            )
            self._cost_counter = self._meter.create_counter("app.llm.cost", unit="USD", description="LLM spend")
            self._blocked_counter = self._meter.create_counter(
                "app.guardrail.blocked", unit="{request}", description="Requests blocked by guardrails"
            )

    @contextmanager
    def span(self, name: str, *, kind: SpanKind = SpanKind.INTERNAL, **attributes: Any) -> Iterator[Span]:
        """Generic span; exceptions are recorded and the status set to ERROR."""
        with self.tracer.start_as_current_span(
            name, kind=kind, attributes=_clean(attributes), record_exception=False, set_status_on_exception=False
        ) as span:
            try:
                yield span
            except Exception as exc:
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                span.set_attribute("error.type", type(exc).__name__)
                raise

    @contextmanager
    def agent_span(self, agent_name: str, conversation_id: str, tenant_id: str | None = None) -> Iterator[Span]:
        attrs: dict[str, Any] = {
            GEN_AI_OPERATION_NAME: "invoke_agent",
            GEN_AI_PROVIDER_NAME: PROVIDER_NAME,
            GEN_AI_AGENT_NAME: agent_name,
            GEN_AI_CONVERSATION_ID: conversation_id,
            APP_TENANT_ID: tenant_id,
        }
        with self.span(f"invoke_agent {agent_name}", **attrs) as span:
            yield span

    @contextmanager
    def llm_span(self, model: str, max_tokens: int) -> Iterator[Span]:
        attrs = {
            GEN_AI_OPERATION_NAME: "chat",
            GEN_AI_PROVIDER_NAME: PROVIDER_NAME,
            GEN_AI_REQUEST_MODEL: model,
            GEN_AI_REQUEST_MAX_TOKENS: max_tokens,
        }
        with self.span(f"chat {model}", kind=SpanKind.CLIENT, **attrs) as span:
            yield span

    def record_llm_response(self, span: Span, response: LLMResponse, latency_s: float) -> None:
        cost = cost_usd(response.input_tokens, response.output_tokens)
        span.set_attributes(
            _clean(
                {
                    GEN_AI_RESPONSE_MODEL: response.model,
                    GEN_AI_RESPONSE_ID: response.response_id,
                    GEN_AI_RESPONSE_FINISH_REASONS: (response.stop_reason,),
                    GEN_AI_USAGE_INPUT_TOKENS: response.input_tokens,
                    GEN_AI_USAGE_OUTPUT_TOKENS: response.output_tokens,
                    APP_COST_USD: round(cost, 8),
                    APP_LLM_LATENCY_MS: round(latency_s * 1000, 3),
                }
            )
        )
        if response.stop_reason in ("refusal", "max_tokens"):
            span.add_event("gen_ai.stop_reason.notable", {"stop_reason": response.stop_reason})
        if self._meter is not None:
            base = {GEN_AI_OPERATION_NAME: "chat", GEN_AI_PROVIDER_NAME: PROVIDER_NAME, GEN_AI_REQUEST_MODEL: response.model}
            self._token_hist.record(response.input_tokens, {**base, GEN_AI_TOKEN_TYPE: "input"})
            self._token_hist.record(response.output_tokens, {**base, GEN_AI_TOKEN_TYPE: "output"})
            self._duration_hist.record(latency_s, base)
            self._cost_counter.add(cost, base)

    @contextmanager
    def tool_span(self, tool_name: str, call_id: str, privilege: str) -> Iterator[Span]:
        attrs = {
            GEN_AI_OPERATION_NAME: "execute_tool",
            GEN_AI_TOOL_NAME: tool_name,
            GEN_AI_TOOL_CALL_ID: call_id,
            GEN_AI_TOOL_TYPE: "function",
            APP_TOOL_PRIVILEGE: privilege,
        }
        with self.span(f"execute_tool {tool_name}", **attrs) as span:
            yield span

    @contextmanager
    def guardrail_span(self, stage: str) -> Iterator[Span]:
        with self.span(f"guardrail.{stage}", **{APP_GUARD_STAGE: stage}) as span:
            yield span

    def record_block(self, stage: str) -> None:
        if self._meter is not None:
            self._blocked_counter.add(1, {APP_GUARD_STAGE: stage})


def _clean(attributes: dict[str, Any]) -> dict[str, Any]:
    """Drop None values (OTel rejects them) and convert lists to tuples."""
    out: dict[str, Any] = {}
    for key, value in attributes.items():
        if value is None:
            continue
        out[key] = tuple(value) if isinstance(value, list) else value
    return out


class Stopwatch:
    """Accumulates elapsed time across several timed sections (e.g. all LLM calls)."""

    def __init__(self) -> None:
        self.total_s = 0.0

    @contextmanager
    def measure(self) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.total_s += time.perf_counter() - start


def render_span_tree(spans: Sequence[ReadableSpan], *, show_timing: bool = False, attributes: Sequence[str] = ()) -> str:
    """Render finished spans as an ASCII tree (for labs / debugging)."""
    by_parent: dict[int | None, list[ReadableSpan]] = {}
    ids = {s.context.span_id for s in spans if s.context is not None}
    for s in spans:
        parent = s.parent.span_id if s.parent is not None and s.parent.span_id in ids else None
        by_parent.setdefault(parent, []).append(s)
    for children in by_parent.values():
        children.sort(key=lambda s: s.start_time or 0)

    default_attrs = (
        GEN_AI_USAGE_INPUT_TOKENS,
        GEN_AI_USAGE_OUTPUT_TOKENS,
        APP_COST_USD,
        APP_TOOL_STATUS,
        APP_GUARD_ACTION,
        APP_GUARD_CATEGORIES,
        APP_GUARD_CHECKS,
        APP_AGENT_STOP,
    )
    keys = tuple(attributes) or default_attrs
    lines: list[str] = []

    def describe(s: ReadableSpan) -> str:
        attrs = s.attributes or {}
        parts = []
        for k in keys:
            if k in attrs:
                v = attrs[k]
                if isinstance(v, tuple):
                    if not v:
                        continue
                    v = ",".join(map(str, v))
                label = "cost_usd" if k == APP_COST_USD else k.rsplit(".", 1)[-1]
                parts.append(f"{label}={v}")
        status = "" if s.status.status_code is StatusCode.UNSET else f" [{s.status.status_code.name}]"
        timing = ""
        if show_timing and s.start_time is not None and s.end_time is not None:
            timing = f" ({(s.end_time - s.start_time) / 1e6:.2f}ms)"
        suffix = f"  {' '.join(parts)}" if parts else ""
        return f"{s.name}{status}{timing}{suffix}"

    def walk(parent: int | None, prefix: str) -> None:
        children = by_parent.get(parent, [])
        for idx, child in enumerate(children):
            last = idx == len(children) - 1
            if parent is None:
                lines.append(describe(child))
                walk(child.context.span_id, "")
            else:
                lines.append(f"{prefix}{'└── ' if last else '├── '}{describe(child)}")
                walk(child.context.span_id, prefix + ("    " if last else "│   "))

    walk(None, "")
    return "\n".join(lines)
