"""Business-rule plumbing shared by every extraction schema.

Structural problems (wrong type, missing field, bad date format) are reported by
Pydantic one error per field. Cross-field *business* rules (sums, date ordering)
live in ``model_validator(mode="after")`` hooks, which may raise only a single
error. To keep the repair feedback precise we collect every violation of a model
first and raise ONE ``PydanticCustomError`` of type ``business_rule`` whose
``ctx["violations"]`` carries the full list. ``feedback.py`` unpacks that list
into individual failure points with fully-qualified locations.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic_core import PydanticCustomError

BUSINESS_RULE_ERROR_TYPE = "business_rule"


@dataclass(frozen=True, slots=True)
class RuleViolation:
    """One broken invariant. ``loc`` is relative to the model that raised it."""

    loc: str
    message: str


def raise_if_violations(violations: list[RuleViolation]) -> None:
    """Raise a single aggregated ``business_rule`` error if any rule was broken."""
    if not violations:
        return
    raise PydanticCustomError(
        BUSINESS_RULE_ERROR_TYPE,
        "{count} business rule violation(s): {summary}",
        {
            "count": len(violations),
            "summary": "; ".join(f"{v.loc}: {v.message}" for v in violations),
            "violations": [{"loc": v.loc, "message": v.message} for v in violations],
        },
    )
