"""Invoice extraction schema used by the lab (noisy business emails -> invoices).

Division of labour, which is the core design decision of this module:

* The model TRANSCRIBES what the document prints: quantities, unit prices, line
  amounts, tax rates, subtotal, tax total, grand total, dates.
* The code does the ARITHMETIC: every printed figure is cross-checked against
  values recomputed with exact ``Decimal`` math. Disagreement is a validation
  error that is fed back to the model -- or, when the source document itself is
  wrong, ends in a dead letter for a human.

Rounding policy (stated in the prompt as well, because the validator and the
model must agree): line amount = round(quantity * unit_price) and tax is
computed per tax-rate group = round(sum(group amounts) * rate / 100), all with
ROUND_HALF_UP to cents.
"""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .fields import CurrencyCode, IsoDate, Money, Percent, Quantity, round_money
from .rules import RuleViolation, raise_if_violations

_STRICT = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)


class LineItem(BaseModel):
    """One billed line exactly as printed on the invoice."""

    model_config = _STRICT

    description: str = Field(min_length=1, description="Line description as written in the source.")
    quantity: Quantity
    unit_price: Money = Field(description="Price per unit before tax. Discounts are negative unit prices.")
    amount: Money = Field(description="Line amount before tax (quantity x unit price) as printed or computed.")
    tax_rate_percent: Percent

    @model_validator(mode="after")
    def _check_line_math(self) -> Self:
        expected = round_money(self.quantity * self.unit_price)
        violations: list[RuleViolation] = []
        if expected != self.amount:
            violations.append(
                RuleViolation(
                    "amount",
                    f"quantity {self.quantity} x unit_price {self.unit_price} = {expected}, but amount is {self.amount}",
                )
            )
        raise_if_violations(violations)
        return self


def tax_by_rate(items: list[LineItem]) -> dict[Decimal, Decimal]:
    """Tax per rate group, rounded once per group (the policy the validator enforces)."""
    groups: dict[Decimal, Decimal] = defaultdict(Decimal)
    for item in items:
        groups[item.tax_rate_percent.normalize()] += item.amount
    return {rate: round_money(base * rate / Decimal(100)) for rate, base in groups.items()}


class Invoice(BaseModel):
    """A single invoice with header, line items and printed totals."""

    model_config = _STRICT

    invoice_number: str = Field(min_length=1, description="Invoice identifier exactly as printed.")
    vendor_name: str = Field(min_length=1, description="Legal or trading name of the party issuing the invoice.")
    customer_name: str | None = Field(description="Billed party, or null if not stated.")
    issue_date: IsoDate
    due_date: IsoDate | None = Field(description="Payment due date; derive from terms like 'net 30' if needed.")
    currency: CurrencyCode
    line_items: list[LineItem] = Field(min_length=1)
    subtotal: Money = Field(description="Sum of line amounts before tax, as printed.")
    tax_total: Money = Field(description="Total tax as printed.")
    total: Money = Field(description="Grand total including tax, as printed.")

    @model_validator(mode="after")
    def _check_invoice_math(self) -> Self:
        violations: list[RuleViolation] = []
        computed_subtotal = sum((i.amount for i in self.line_items), Decimal("0.00"))
        if computed_subtotal != self.subtotal:
            violations.append(
                RuleViolation(
                    "subtotal",
                    f"sum of line_items[*].amount is {computed_subtotal}, but subtotal is {self.subtotal}",
                )
            )
        computed_tax = sum(tax_by_rate(list(self.line_items)).values(), Decimal("0.00"))
        if computed_tax != self.tax_total:
            violations.append(
                RuleViolation(
                    "tax_total",
                    f"tax computed per rate group is {computed_tax}, but tax_total is {self.tax_total}",
                )
            )
        if self.subtotal + self.tax_total != self.total:
            violations.append(
                RuleViolation(
                    "total",
                    f"subtotal {self.subtotal} + tax_total {self.tax_total} = {self.subtotal + self.tax_total}, "
                    f"but total is {self.total}",
                )
            )
        if self.due_date is not None and self.due_date < self.issue_date:
            violations.append(
                RuleViolation("due_date", f"due_date {self.due_date} is before issue_date {self.issue_date}")
            )
        raise_if_violations(violations)
        return self


class InvoiceBatch(BaseModel):
    """Everything extracted from one email. An email may carry zero, one or many invoices."""

    model_config = _STRICT

    invoices: list[Invoice] = Field(description="Every distinct invoice in the email; empty if none.")
    extraction_notes: list[str] = Field(
        description="Short notes on ambiguities you resolved (e.g. 'converted 03/04/2025 using US order')."
    )

    @model_validator(mode="after")
    def _unique_numbers(self) -> Self:
        seen: set[str] = set()
        violations: list[RuleViolation] = []
        for idx, inv in enumerate(self.invoices):
            if inv.invoice_number in seen:
                violations.append(
                    RuleViolation(f"invoices[{idx}].invoice_number", f"duplicate invoice_number {inv.invoice_number}")
                )
            seen.add(inv.invoice_number)
        raise_if_violations(violations)
        return self
