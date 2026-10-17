"""Regex + checksum PII and secret detection with reversible, typed redaction.

Design choices:

* **Regex finds candidates, checksums confirm them.** Credit cards must pass Luhn and
  IBANs must pass ISO 7064 mod-97, which removes most false positives from order
  numbers and tracking codes.
* **Priority-ordered overlap resolution.** Secrets and financial identifiers are
  matched before phones, so ``4111 1111 1111 1111`` is a card, not two phone numbers.
* **Stable typed placeholders.** The same email maps to the same ``[EMAIL_1]`` inside
  one text, so the model can still reason about "the same person" without seeing them.
* **The vault never leaves the server.** ``RedactionResult.mapping`` is excluded from
  ``repr`` and serialisation so it does not leak into logs or span attributes.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)


class PIIType(StrEnum):
    PRIVATE_KEY = "PRIVATE_KEY"
    API_KEY = "API_KEY"
    IBAN = "IBAN"
    CREDIT_CARD = "CREDIT_CARD"
    SSN = "SSN"
    EMAIL = "EMAIL"
    PHONE = "PHONE"


SECRET_TYPES: frozenset[PIIType] = frozenset({PIIType.PRIVATE_KEY, PIIType.API_KEY})


def luhn_valid(number: str) -> bool:
    """Luhn (mod 10) checksum used by payment card numbers."""
    digits = [int(c) for c in number if c.isdigit()]
    if len(digits) < 13 or len(digits) > 19:
        return False
    total = 0
    for idx, digit in enumerate(reversed(digits)):
        if idx % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


# ISO 13616 country lengths for common IBAN countries; unknown countries fall back to 15..34.
_IBAN_LENGTHS: dict[str, int] = {
    "AT": 20, "BE": 16, "CH": 21, "CZ": 24, "DE": 22, "DK": 18, "ES": 24, "FI": 18, "FR": 27,
    "GB": 22, "IE": 22, "IT": 27, "LU": 20, "NL": 18, "NO": 15, "PL": 28, "PT": 25, "SE": 24,
}


def iban_valid(candidate: str) -> bool:
    """ISO 7064 mod-97 check for an IBAN (spaces allowed)."""
    iban = re.sub(r"\s+", "", candidate).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", iban):
        return False
    expected = _IBAN_LENGTHS.get(iban[:2])
    if expected is not None and len(iban) != expected:
        return False
    rearranged = iban[4:] + iban[:4]
    numeric = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(numeric) % 97 == 1


@dataclass(frozen=True, slots=True)
class _Detector:
    pii_type: PIIType
    pattern: re.Pattern[str]
    validator: Callable[[str], bool] | None = None
    group: int = 0


_DETECTORS: tuple[_Detector, ...] = (
    _Detector(
        PIIType.PRIVATE_KEY,
        re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----[\s\S]+?-----END (?:[A-Z]+ )?PRIVATE KEY-----"),
    ),
    _Detector(
        PIIType.API_KEY,
        re.compile(
            r"\b(?:sk-ant-[A-Za-z0-9_\-]{20,}"  # Anthropic
            r"|sk-[A-Za-z0-9_\-]{20,}"  # generic sk- style keys
            r"|AKIA[0-9A-Z]{16}"  # AWS access key id
            r"|gh[pousr]_[A-Za-z0-9]{36,}"  # GitHub tokens
            r"|xox[abprs]-[A-Za-z0-9\-]{10,}"  # Slack tokens
            r"|eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,})"  # JWT
        ),
    ),
    _Detector(
        PIIType.API_KEY,
        re.compile(
            r"(?i)\b(?:api[_-]?key|secret|access[_-]?token|auth[_-]?token|password)\s*[:=]\s*['\"]?([A-Za-z0-9_\-\.]{12,})"
        ),
        group=1,
    ),
    _Detector(
        PIIType.IBAN,
        re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,4})?\b"),
        validator=iban_valid,
    ),
    _Detector(
        PIIType.CREDIT_CARD,
        re.compile(r"(?<![\w-])(?:\d[ -]?){12,18}\d(?![\w-])"),
        validator=luhn_valid,
    ),
    _Detector(
        PIIType.SSN,
        re.compile(r"\b(?!000|666|9\d\d)\d{3}[- ](?!00)\d{2}[- ](?!0000)\d{4}\b"),
    ),
    _Detector(
        PIIType.EMAIL,
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    ),
    _Detector(
        PIIType.PHONE,
        re.compile(
            r"(?<![\w+])(?:\+\d{1,3}[\s.\-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.\-])\d{3}[\s.\-]\d{4}(?!\w)"
            r"|(?<![\w+])\+\d{10,15}(?!\w)"
        ),
    ),
)


class PIIMatch(BaseModel):
    """One detected entity. ``value`` is excluded from serialisation to keep it out of logs."""

    model_config = ConfigDict(frozen=True)

    pii_type: PIIType
    start: int
    end: int
    value: str = Field(repr=False, exclude=True)


class RedactionResult(BaseModel):
    text: str
    matches: list[PIIMatch] = Field(default_factory=list)
    mapping: dict[str, str] = Field(default_factory=dict, repr=False, exclude=True)

    @property
    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for m in self.matches:
            out[m.pii_type.value] = out.get(m.pii_type.value, 0) + 1
        return out

    @property
    def has_secrets(self) -> bool:
        return any(m.pii_type in SECRET_TYPES for m in self.matches)


class PIIRedactor:
    """Detects and masks PII/secrets. Stateless and thread-safe."""

    def __init__(self, enabled_types: Iterable[PIIType] | None = None) -> None:
        enabled = frozenset(enabled_types) if enabled_types is not None else frozenset(PIIType)
        self._detectors = tuple(d for d in _DETECTORS if d.pii_type in enabled)

    def detect(self, text: str) -> list[PIIMatch]:
        """Return non-overlapping matches; earlier detectors win overlaps."""
        taken: list[tuple[int, int]] = []
        found: list[PIIMatch] = []
        for det in self._detectors:
            for m in det.pattern.finditer(text):
                start, end = m.span(det.group)
                value = m.group(det.group)
                if det.validator is not None and not det.validator(value):
                    continue
                if any(start < t_end and end > t_start for t_start, t_end in taken):
                    continue
                taken.append((start, end))
                found.append(PIIMatch(pii_type=det.pii_type, start=start, end=end, value=value))
        found.sort(key=lambda x: x.start)
        return found

    def redact(self, text: str) -> RedactionResult:
        matches = self.detect(text)
        if not matches:
            return RedactionResult(text=text)
        counters: dict[PIIType, int] = {}
        by_value: dict[tuple[PIIType, str], str] = {}
        mapping: dict[str, str] = {}
        parts: list[str] = []
        cursor = 0
        for m in matches:
            key = (m.pii_type, m.value)
            placeholder = by_value.get(key)
            if placeholder is None:
                counters[m.pii_type] = counters.get(m.pii_type, 0) + 1
                placeholder = f"[{m.pii_type.value}_{counters[m.pii_type]}]"
                by_value[key] = placeholder
                mapping[placeholder] = m.value
            parts.append(text[cursor : m.start])
            parts.append(placeholder)
            cursor = m.end
        parts.append(text[cursor:])
        result = RedactionResult(text="".join(parts), matches=matches, mapping=mapping)
        logger.debug("redacted %s", result.counts)
        return result


def restore(text: str, mapping: dict[str, str]) -> str:
    """Re-hydrate placeholders (server side only, e.g. before calling a trusted tool)."""
    for placeholder, value in mapping.items():
        text = text.replace(placeholder, value)
    return text
