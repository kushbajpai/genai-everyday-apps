"""Financial report schema for the capstone ``ResilientDataExtractor``.

A report is a three-level tree: report -> sections -> line items. Invariants:

1. ``section_total`` == sum of the section's line ``amount`` values (exact cents).
2. ``grand_total`` == sum of all ``section_total`` values.
3. Every date is an ISO-8601 calendar date (``YYYY-MM-DD``); the period is ordered;
   every ``posted_on`` lies inside the reporting period; ``prepared_on`` is not
   before the period start.
4. Section names are unique (case-insensitive) so downstream ledgers can key on them.
"""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .fields import CurrencyCode, IsoDate, Money
from .rules import RuleViolation, raise_if_violations

_STRICT = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)


class ReportType(StrEnum):
    EXPENSE_REPORT = "expense_report"
    QUARTERLY_STATEMENT = "quarterly_statement"
    REIMBURSEMENT_CLAIM = "reimbursement_claim"


class ReportingPeriod(BaseModel):
    model_config = _STRICT

    start: IsoDate
    end: IsoDate

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.end < self.start:
            raise_if_violations([RuleViolation("end", f"period end {self.end} is before start {self.start}")])
        return self


class ReportLineItem(BaseModel):
    model_config = _STRICT

    description: str = Field(min_length=1)
    posted_on: IsoDate
    amount: Money = Field(description="Signed amount; refunds and credits are negative.")


class ReportSection(BaseModel):
    model_config = _STRICT

    name: str = Field(min_length=1, description="Section heading, e.g. 'Travel' or 'Software'.")
    line_items: list[ReportLineItem] = Field(min_length=1)
    section_total: Money = Field(description="Section total exactly as printed in the report.")

    @model_validator(mode="after")
    def _sum_matches(self) -> Self:
        computed = sum((li.amount for li in self.line_items), Decimal("0.00"))
        if computed != self.section_total:
            raise_if_violations(
                [
                    RuleViolation(
                        "section_total",
                        f"sum of line_items[*].amount is {computed}, but section_total is {self.section_total}",
                    )
                ]
            )
        return self


class FinancialReport(BaseModel):
    model_config = _STRICT

    report_id: str = Field(min_length=1)
    report_type: ReportType
    entity_name: str = Field(min_length=1, description="Company, department or employee the report is about.")
    currency: CurrencyCode
    period: ReportingPeriod
    prepared_on: IsoDate
    sections: list[ReportSection] = Field(min_length=1)
    grand_total: Money = Field(description="Grand total exactly as printed in the report.")

    @model_validator(mode="after")
    def _report_rules(self) -> Self:
        violations: list[RuleViolation] = []
        computed = sum((s.section_total for s in self.sections), Decimal("0.00"))
        if computed != self.grand_total:
            violations.append(
                RuleViolation(
                    "grand_total", f"sum of sections[*].section_total is {computed}, but grand_total is {self.grand_total}"
                )
            )
        if self.prepared_on < self.period.start:
            violations.append(
                RuleViolation("prepared_on", f"prepared_on {self.prepared_on} is before period start {self.period.start}")
            )
        seen: set[str] = set()
        for s_idx, section in enumerate(self.sections):
            key = section.name.casefold()
            if key in seen:
                violations.append(RuleViolation(f"sections[{s_idx}].name", f"duplicate section name '{section.name}'"))
            seen.add(key)
            for l_idx, item in enumerate(section.line_items):
                if not self.period.start <= item.posted_on <= self.period.end:
                    violations.append(
                        RuleViolation(
                            f"sections[{s_idx}].line_items[{l_idx}].posted_on",
                            f"{item.posted_on} is outside the reporting period "
                            f"{self.period.start}..{self.period.end}",
                        )
                    )
        raise_if_violations(violations)
        return self
