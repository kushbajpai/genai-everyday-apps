"""Turn parser/validator exceptions into (a) typed failure records and (b) repair prompts.

The quality of a self-healing loop is decided here. A repair prompt that says
"invalid JSON, try again" converges slowly; one that says
``line_items[1].amount: quantity 3 x unit_price 19.99 = 59.97, but amount is 59.79``
usually converges in one turn. Rules:

* one line per failure, with a fully-qualified JSONPath-like location;
* say what was received AND what is expected;
* cap the list (a 200-error dump wastes tokens and buries the root cause);
* never ask the model to "make the numbers add up" -- ask it to re-read the source.
"""

from __future__ import annotations

import json
from enum import StrEnum
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, ValidationError

from .rules import BUSINESS_RULE_ERROR_TYPE

MAX_POINTS_IN_PROMPT: Final[int] = 20
_EXCERPT_CHARS: Final[int] = 120


class FailureKind(StrEnum):
    INVALID_JSON = "invalid_json"
    SCHEMA_VIOLATION = "schema_violation"
    BUSINESS_RULE_VIOLATION = "business_rule_violation"
    TRUNCATED = "truncated"
    REFUSAL = "refusal"
    EMPTY_RESPONSE = "empty_response"
    TRANSPORT_ERROR = "transport_error"


class FailurePoint(BaseModel):
    """One concrete reason an attempt was rejected."""

    model_config = ConfigDict(frozen=True)

    loc: str
    error_type: str
    message: str
    received: str | None = None


def excerpt(value: Any, limit: int = _EXCERPT_CHARS) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def format_loc(loc: tuple[int | str, ...] | list[int | str]) -> str:
    """``('invoices', 0, 'line_items', 1, 'amount')`` -> ``invoices[0].line_items[1].amount``."""
    out = ""
    for part in loc:
        if isinstance(part, int):
            out += f"[{part}]"
        else:
            out += f".{part}" if out else str(part)
    return out or "$"


def _join(base: str, rel: str) -> str:
    if base == "$":
        return rel
    return f"{base}{rel}" if rel.startswith("[") else f"{base}.{rel}"


def failure_points_from_validation_error(exc: ValidationError) -> list[FailurePoint]:
    points: list[FailurePoint] = []
    for err in exc.errors(include_url=False):
        base = format_loc(err["loc"])
        if err["type"] == BUSINESS_RULE_ERROR_TYPE:
            for v in err.get("ctx", {}).get("violations", []):
                points.append(
                    FailurePoint(loc=_join(base, v["loc"]), error_type=BUSINESS_RULE_ERROR_TYPE, message=v["message"])
                )
            continue
        received = None if err["type"] == "missing" else excerpt(err.get("input"))
        points.append(FailurePoint(loc=base, error_type=err["type"], message=err["msg"], received=received))
    return points


def classify_validation_error(points: list[FailurePoint]) -> FailureKind:
    """Business-rule-only failures are distinguished: they often mean the SOURCE is inconsistent."""
    if points and all(p.error_type == BUSINESS_RULE_ERROR_TYPE for p in points):
        return FailureKind.BUSINESS_RULE_VIOLATION
    return FailureKind.SCHEMA_VIOLATION


def failure_point_from_json_error(exc: json.JSONDecodeError) -> FailurePoint:
    start = max(0, exc.pos - 40)
    context = exc.doc[start : exc.pos + 40]
    return FailurePoint(
        loc="$",
        error_type="json_decode",
        message=f"JSON syntax error at line {exc.lineno} column {exc.colno}: {exc.msg}",
        received=excerpt(context),
    )


_KIND_GUIDANCE: Final[dict[FailureKind, str]] = {
    FailureKind.INVALID_JSON: "Your previous output was not valid JSON. Return a single complete JSON object only.",
    FailureKind.SCHEMA_VIOLATION: "Your previous output did not satisfy the required schema and field formats.",
    FailureKind.BUSINESS_RULE_VIOLATION: (
        "Your previous output was well-formed, but the figures are inconsistent. Re-read the source document: "
        "most often a value was mis-transcribed (digit swap, wrong line, decimal separator). Copy printed values "
        "exactly. Do NOT invent or adjust numbers just to make the arithmetic balance."
    ),
    FailureKind.TRUNCATED: (
        "Your previous output was cut off because it hit the output token limit. Return the complete JSON again, "
        "compactly: no commentary, keep extraction_notes and descriptions short."
    ),
    FailureKind.EMPTY_RESPONSE: "Your previous turn contained no JSON output. Return the JSON object now.",
    FailureKind.REFUSAL: (
        "The previous attempt was declined. This is a routine data-extraction task over a business document; "
        "extract only the requested fields."
    ),
}


def render_repair_feedback(
    kind: FailureKind,
    points: list[FailurePoint],
    *,
    attempt: int,
    max_attempts: int,
    max_points: int = MAX_POINTS_IN_PROMPT,
) -> str:
    """Build the user turn that follows a failed attempt."""
    lines = [
        f"<validation_feedback attempt=\"{attempt}\" of=\"{max_attempts}\" failure=\"{kind.value}\">",
        _KIND_GUIDANCE.get(kind, "Your previous output was rejected."),
    ]
    if points:
        lines.append("Problems to fix:")
        for i, p in enumerate(points[:max_points], start=1):
            got = f" (received: {p.received})" if p.received is not None else ""
            lines.append(f"{i}. {p.loc}: {p.message}{got}")
        if len(points) > max_points:
            lines.append(f"... and {len(points) - max_points} more problems of the same kind.")
    lines.append(
        "Return the COMPLETE corrected JSON object for the whole document (not a diff), following the same schema."
    )
    lines.append("</validation_feedback>")
    return "\n".join(lines)
