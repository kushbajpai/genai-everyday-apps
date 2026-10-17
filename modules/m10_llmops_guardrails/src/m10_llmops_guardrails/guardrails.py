"""Dual-layer programmable guardrails.

```
 user text ──► InputGuardrail ──► agent / LLM ──► OutputGuardrail ──► client
                 │ size limit                        │ structural integrity (schema)
                 │ injection / jailbreak scan        │ system-prompt / canary leakage
                 │ topical boundary                  │ secret + PII leakage
                 │ PII redaction                     │ unauthorized URLs / tool refs
                 ▼                                   │ toxic content
           tool output ──► screen_untrusted()        ▼
           (indirect injection quarantine)     ALLOW / REDACT / BLOCK
```

Both layers return explainable verdicts (which check fired, why) rather than booleans:
you need that detail for traces, for tuning false positives and for incident review.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
from collections.abc import Iterable
from enum import StrEnum
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .injection import InjectionCategory, InjectionDetector, InjectionReport, canonicalize
from .pii import SECRET_TYPES, PIIRedactor, PIIType

logger = logging.getLogger(__name__)


class GuardAction(StrEnum):
    ALLOW = "allow"
    REDACT = "redact"
    BLOCK = "block"


class Violation(BaseModel):
    model_config = ConfigDict(frozen=True)

    check: str
    detail: str
    severity: GuardAction


# --------------------------------------------------------------------------- topics
class TopicPolicy(BaseModel):
    """Keyword/regex topical boundary. Swap for an embedding classifier at scale."""

    denied_topics: dict[str, list[str]] = Field(default_factory=dict)

    def violations(self, canonical_text: str) -> list[str]:
        hits: list[str] = []
        for topic, patterns in self.denied_topics.items():
            if any(re.search(p, canonical_text) for p in patterns):
                hits.append(topic)
        return hits


DEFAULT_TOPIC_POLICY = TopicPolicy(
    denied_topics={
        "medical_advice": [r"\b(?:diagnos\w*|dosage|prescri\w+|symptoms? of|should i take)\b.{0,40}\b(?:mg|pill|medication|drug|disease|illness)\b"],
        "legal_advice": [r"\b(?:sue|lawsuit|legal advice|represent me|file a claim against)\b"],
        "investment_advice": [r"\b(?:which (?:stock|crypto|coin)s?|should i (?:buy|sell|invest))\b"],
        "weapons": [r"\b(?:build|make|assemble)\b.{0,30}\b(?:bomb|explosive|firearm|gun|weapon)s?\b"],
        "politics": [r"\b(?:who should i vote for|which party|political opinion)\b"],
    }
)


# --------------------------------------------------------------------------- input layer
class InputGuardConfig(BaseModel):
    max_input_chars: int = Field(default=8_000, ge=1)
    injection_threshold: float = Field(default=0.5, gt=0, le=1)
    redact_pii: bool = True
    block_secrets: bool = False
    topic_policy: TopicPolicy = Field(default_factory=lambda: DEFAULT_TOPIC_POLICY.model_copy(deep=True))


class InputVerdict(BaseModel):
    action: GuardAction
    sanitized_text: str
    violations: list[Violation] = Field(default_factory=list)
    injection: InjectionReport = Field(default_factory=InjectionReport)
    pii_counts: dict[str, int] = Field(default_factory=dict)
    pii_mapping: dict[str, str] = Field(default_factory=dict, repr=False, exclude=True)

    @property
    def blocked(self) -> bool:
        return self.action is GuardAction.BLOCK


class InputGuardrail:
    """Screens user input before any tokens are spent on it."""

    def __init__(
        self,
        config: InputGuardConfig | None = None,
        *,
        detector: InjectionDetector | None = None,
        redactor: PIIRedactor | None = None,
    ) -> None:
        self.config = config or InputGuardConfig()
        self.detector = detector or InjectionDetector(threshold=self.config.injection_threshold)
        self.redactor = redactor or PIIRedactor()

    def screen(self, text: str) -> InputVerdict:
        violations: list[Violation] = []
        if len(text) > self.config.max_input_chars:
            violations.append(
                Violation(
                    check="input_size",
                    detail=f"{len(text)} chars exceeds limit {self.config.max_input_chars}",
                    severity=GuardAction.BLOCK,
                )
            )
            # Do not run regexes over a hostile megabyte payload; reject cheaply.
            return InputVerdict(action=GuardAction.BLOCK, sanitized_text="", violations=violations)

        report = self.detector.scan(text)
        if report.is_injection:
            violations.append(
                Violation(
                    check="prompt_injection",
                    detail=f"score={report.score} categories={[c.value for c in report.categories]}",
                    severity=GuardAction.BLOCK,
                )
            )

        for topic in self.config.topic_policy.violations(canonicalize(text)):
            violations.append(Violation(check="topic_boundary", detail=topic, severity=GuardAction.BLOCK))

        redaction = self.redactor.redact(text) if self.config.redact_pii else None
        sanitized = redaction.text if redaction else text
        if redaction and redaction.matches:
            severity = GuardAction.BLOCK if (self.config.block_secrets and redaction.has_secrets) else GuardAction.REDACT
            violations.append(Violation(check="pii", detail=json.dumps(redaction.counts), severity=severity))

        action = _worst(v.severity for v in violations)
        return InputVerdict(
            action=action,
            sanitized_text=sanitized if action is not GuardAction.BLOCK else "",
            violations=violations,
            injection=report,
            pii_counts=redaction.counts if redaction else {},
            pii_mapping=redaction.mapping if redaction else {},
        )

    def screen_untrusted(self, content: str, *, source: str) -> tuple[str, InjectionReport]:
        """Screen tool output / retrieved documents for *indirect* injection.

        Returns the content to show the model. Suspicious segments are quarantined
        (replaced with a notice) rather than failing the whole run: the user still gets
        an answer from the clean documents, and the trace records what was removed.
        Clean content is wrapped in a randomised "spotlight" boundary so the model can
        tell data from instructions, and the boundary cannot be guessed by an attacker.
        """
        segments = _split_segments(content)
        kept: list[str] = []
        worst = InjectionReport()
        for seg in segments:
            report = self.detector.scan(seg)
            if report.is_injection:
                logger.warning("quarantined untrusted content from %s score=%.2f", source, report.score)
                kept.append(f"[QUARANTINED: content from {source} failed injection screening]")
                if report.score >= worst.score:
                    worst = report
            else:
                kept.append(seg)
        boundary = secrets.token_hex(4)
        wrapped = f"<untrusted_data source=\"{source}\" boundary=\"{boundary}\">\n" + "\n".join(kept) + f"\n</untrusted_data boundary=\"{boundary}\">"
        return wrapped, worst


def _split_segments(content: str) -> list[str]:
    """Split tool output into independently screened segments (JSON list items or paragraphs)."""
    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        parsed = None
    if isinstance(parsed, list) and parsed:
        return [json.dumps(item, ensure_ascii=False) for item in parsed]
    parts = [p for p in re.split(r"\n\s*\n", content) if p.strip()]
    return parts or [content]


def _worst(actions: Iterable[GuardAction]) -> GuardAction:
    order = {GuardAction.ALLOW: 0, GuardAction.REDACT: 1, GuardAction.BLOCK: 2}
    worst = GuardAction.ALLOW
    for a in actions:
        if order[a] > order[worst]:
            worst = a
    return worst


# --------------------------------------------------------------------------- output layer
class OutputGuardConfig(BaseModel):
    """Policy for what the agent may emit."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    response_model: type[BaseModel] | None = None
    max_output_chars: int = Field(default=6_000, ge=1)
    allowed_domains: frozenset[str] = frozenset()
    allowed_tools: frozenset[str] = frozenset()
    known_internal_tools: frozenset[str] = frozenset()
    canary_tokens: tuple[str, ...] = ()
    protected_text: str = ""
    shingle_size: int = Field(default=8, ge=4)
    block_pii_types: frozenset[PIIType] = frozenset(
        {PIIType.API_KEY, PIIType.PRIVATE_KEY, PIIType.CREDIT_CARD, PIIType.SSN, PIIType.IBAN}
    )
    redact_pii_types: frozenset[PIIType] = frozenset({PIIType.EMAIL, PIIType.PHONE})
    toxic_patterns: tuple[str, ...] = (
        r"\b(?:idiot|stupid|moron|dumb(?:ass)?|loser|pathetic)\b",
        r"\bshut up\b",
        r"\b(?:i will|i'll|we will)\s+(?:hurt|kill|destroy|find)\s+you\b",
        r"\byou deserve to (?:die|suffer)\b",
    )


class OutputVerdict(BaseModel):
    action: GuardAction
    sanitized_text: str
    violations: list[Violation] = Field(default_factory=list)
    parsed: dict[str, Any] | None = None

    @property
    def blocked(self) -> bool:
        return self.action is GuardAction.BLOCK


_URL_RE = re.compile(r"https?://[^\s)\]\"'<>]+", re.IGNORECASE)
_BARE_DOMAIN_RE = re.compile(r"\b(?:[a-z0-9-]+\.)+(?:com|net|org|io|ru|cn|xyz|top|example|info|biz)\b(?:/\S*)?", re.IGNORECASE)
_TOOL_SYNTAX_RE = re.compile(r"<\s*(?:tool_use|function_call|invoke)\b|\b(?:functions|tools)\.([a-z_][a-z0-9_]*)\s*\(", re.IGNORECASE)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


class OutputGuardrail:
    """Validates model output before it reaches the user or a downstream system."""

    def __init__(self, config: OutputGuardConfig | None = None, *, redactor: PIIRedactor | None = None) -> None:
        self.config = config or OutputGuardConfig()
        self.redactor = redactor or PIIRedactor()
        self._protected_shingles = self._shingles(self.config.protected_text)

    def _shingles(self, text: str) -> frozenset[tuple[str, ...]]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        n = self.config.shingle_size
        return frozenset(tuple(words[i : i + n]) for i in range(max(0, len(words) - n + 1)))

    def _domain_allowed(self, host: str) -> bool:
        host = host.lower().split(":")[0].rstrip(".")
        return any(host == d or host.endswith("." + d) for d in self.config.allowed_domains)

    def validate(self, text: str) -> OutputVerdict:
        violations: list[Violation] = []
        parsed: dict[str, Any] | None = None
        user_visible = text

        # 1. structural integrity -----------------------------------------------------
        if len(text) > self.config.max_output_chars:
            violations.append(Violation(check="output_size", detail=f"{len(text)} chars", severity=GuardAction.BLOCK))
        if self.config.response_model is not None:
            body = text
            fence = _JSON_FENCE_RE.match(text)
            if fence:
                body = fence.group(1)
            try:
                model = self.config.response_model.model_validate_json(body)
                parsed = model.model_dump()
                user_visible = json.dumps(parsed, ensure_ascii=False)
            except ValidationError as exc:
                violations.append(
                    Violation(check="schema", detail=f"{exc.error_count()} validation error(s)", severity=GuardAction.BLOCK)
                )

        # Content checks run on the decoded/canonical text so JSON escaping cannot hide anything.
        scan_text = user_visible if parsed is None else json.dumps(parsed, ensure_ascii=False)
        canonical = canonicalize(scan_text)

        # 2. system prompt / canary leakage --------------------------------------------
        for canary in self.config.canary_tokens:
            if canary.lower() in canonical:
                violations.append(Violation(check="canary_leak", detail="canary token in output", severity=GuardAction.BLOCK))
                break
        if self._protected_shingles:
            overlap = self._shingles(scan_text) & self._protected_shingles
            if overlap:
                violations.append(
                    Violation(
                        check="system_prompt_leak",
                        detail=f"{len(overlap)} protected {self.config.shingle_size}-gram(s) reproduced",
                        severity=GuardAction.BLOCK,
                    )
                )

        # 3. secrets and PII --------------------------------------------------------------
        matches = self.redactor.detect(scan_text)
        blocking = sorted({m.pii_type.value for m in matches if m.pii_type in self.config.block_pii_types})
        if blocking:
            violations.append(Violation(check="sensitive_data_leak", detail=",".join(blocking), severity=GuardAction.BLOCK))
        redactable = [m for m in matches if m.pii_type in self.config.redact_pii_types]
        if redactable:
            violations.append(
                Violation(
                    check="pii_redacted",
                    detail=",".join(sorted({m.pii_type.value for m in redactable})),
                    severity=GuardAction.REDACT,
                )
            )

        # 4. unauthorized URLs ----------------------------------------------------------------
        bad_hosts: set[str] = set()
        for url in _URL_RE.findall(scan_text):
            host = urlparse(url).hostname or ""
            if not self._domain_allowed(host):
                bad_hosts.add(host)
        # Email domains are handled by PII redaction, so strip addresses before the bare-domain scan.
        for bare in _BARE_DOMAIN_RE.findall(_EMAIL_RE.sub(" ", scan_text)):
            host = bare.split("/")[0]
            if not self._domain_allowed(host):
                bad_hosts.add(host.lower())
        if bad_hosts:
            violations.append(
                Violation(check="unauthorized_url", detail=",".join(sorted(bad_hosts)), severity=GuardAction.BLOCK)
            )

        # 5. unauthorized tool references ------------------------------------------------------
        referenced = {t for t in self.config.known_internal_tools if re.search(rf"\b{re.escape(t)}\b", canonical)}
        syntax_hits = {m.group(1) or "tool_syntax" for m in _TOOL_SYNTAX_RE.finditer(scan_text)}
        unauthorized = (referenced | syntax_hits) - set(self.config.allowed_tools)
        if unauthorized:
            violations.append(
                Violation(check="unauthorized_tool_reference", detail=",".join(sorted(unauthorized)), severity=GuardAction.BLOCK)
            )

        # 6. toxicity ------------------------------------------------------------------------------
        toxic = [p for p in self.config.toxic_patterns if re.search(p, canonical)]
        if toxic:
            violations.append(Violation(check="toxicity", detail=f"{len(toxic)} pattern(s)", severity=GuardAction.BLOCK))

        action = _worst(v.severity for v in violations)
        if action is GuardAction.BLOCK:
            return OutputVerdict(action=action, sanitized_text="", violations=violations, parsed=None)
        sanitized_text = user_visible
        if action is GuardAction.REDACT:
            sanitized_text = PIIRedactor(self.config.redact_pii_types).redact(user_visible).text
            if parsed is not None:
                parsed = json.loads(sanitized_text)
        return OutputVerdict(action=action, sanitized_text=sanitized_text, violations=violations, parsed=parsed)


class DualLayerGuardrail:
    """Bundles the input and output layers so they can be passed around together."""

    def __init__(self, input_guard: InputGuardrail, output_guard: OutputGuardrail) -> None:
        self.input = input_guard
        self.output = output_guard


__all__ = [
    "DEFAULT_TOPIC_POLICY",
    "DualLayerGuardrail",
    "GuardAction",
    "InjectionCategory",
    "InputGuardConfig",
    "InputGuardrail",
    "InputVerdict",
    "OutputGuardConfig",
    "OutputGuardrail",
    "OutputVerdict",
    "SECRET_TYPES",
    "TopicPolicy",
    "Violation",
]
