"""Module 2: prompt engineering as software design & deterministic structured outputs."""

from __future__ import annotations

from .extractor import (
    AttemptRecord,
    DeadLetter,
    ExtractionSuccess,
    ExtractorConfig,
    SelfHealingExtractor,
)
from .feedback import FailureKind, FailurePoint, render_repair_feedback
from .llm import (
    DEFAULT_MODEL,
    AnthropicStructuredLLM,
    LLMCallError,
    LLMResponse,
    ScriptedLLM,
    StructuredLLM,
    estimate_cost_usd,
)
from .prompts import INVOICE_PROMPT, REPORT_PROMPT, PromptSpec, build_strict_tool, derive_stimulus_hints
from .reports import FinancialReport, ReportingPeriod, ReportLineItem, ReportSection, ReportType
from .resilient import (
    MAX_SELF_HEALING_RETRIES,
    DeadLetterSink,
    InMemoryDeadLetterSink,
    JsonlDeadLetterSink,
    ResilientDataExtractor,
    ResilientExtractorConfig,
)
from .schemas import Invoice, InvoiceBatch, LineItem

__all__ = [
    "DEFAULT_MODEL",
    "INVOICE_PROMPT",
    "MAX_SELF_HEALING_RETRIES",
    "REPORT_PROMPT",
    "AnthropicStructuredLLM",
    "AttemptRecord",
    "DeadLetter",
    "DeadLetterSink",
    "ExtractionSuccess",
    "ExtractorConfig",
    "FailureKind",
    "FailurePoint",
    "FinancialReport",
    "InMemoryDeadLetterSink",
    "Invoice",
    "InvoiceBatch",
    "JsonlDeadLetterSink",
    "LLMCallError",
    "LLMResponse",
    "LineItem",
    "PromptSpec",
    "ReportLineItem",
    "ReportSection",
    "ReportType",
    "ReportingPeriod",
    "ResilientDataExtractor",
    "ResilientExtractorConfig",
    "ScriptedLLM",
    "SelfHealingExtractor",
    "StructuredLLM",
    "build_strict_tool",
    "derive_stimulus_hints",
    "estimate_cost_usd",
    "render_repair_feedback",
]
