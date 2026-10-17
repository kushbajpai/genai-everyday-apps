from __future__ import annotations

import copy
from datetime import date
from decimal import Decimal
from typing import Any

import pytest
from anthropic import transform_schema
from pydantic import BaseModel, ValidationError

from m02_structured_outputs.fields import CurrencyCode, IsoDate, Money, Percent, Quantity, round_money
from m02_structured_outputs.reports import FinancialReport
from m02_structured_outputs.schemas import Invoice, InvoiceBatch, LineItem, tax_by_rate


class _M(BaseModel):
    money: Money
    qty: Quantity
    pct: Percent
    day: IsoDate
    ccy: CurrencyCode


def _m(**overrides: Any) -> _M:
    base: dict[str, Any] = {"money": "10.50", "qty": "2", "pct": "8.25", "day": "2025-03-14", "ccy": "USD"}
    base.update(overrides)
    return _M.model_validate(base)


class TestScalarTypes:
    def test_valid_values_are_exact_decimals(self) -> None:
        m = _m(money=Decimal("0.1"), qty=3)
        assert m.money == Decimal("0.10") and isinstance(m.money, Decimal)
        assert m.qty == Decimal(3)
        assert m.day == date(2025, 3, 14)

    def test_json_serialisation_keeps_strings(self) -> None:
        assert _m().model_dump(mode="json")["money"] == "10.50"

    @pytest.mark.parametrize(
        ("value", "error_type"),
        [
            (10.5, "money_float"),
            (True, "money_type"),
            ("$10.50", "money_format"),
            ("1,234.50", "money_format"),
            ("1.234,50", "money_format"),
            ("10.505", "money_precision"),
            ([1], "money_type"),
        ],
    )
    def test_money_rejections(self, value: Any, error_type: str) -> None:
        with pytest.raises(ValidationError) as exc:
            _m(money=value)
        assert exc.value.errors()[0]["type"] == error_type

    @pytest.mark.parametrize("value", ["03/14/2025", "14.03.2025", "2025-3-14", "March 14, 2025", "2025-02-30", 20250314])
    def test_dates_must_be_strict_iso(self, value: Any) -> None:
        with pytest.raises(ValidationError) as exc:
            _m(day=value)
        assert exc.value.errors()[0]["type"] == "iso_date"

    def test_quantity_and_percent_ranges(self) -> None:
        with pytest.raises(ValidationError, match="quantity must be > 0"):
            _m(qty="0")
        with pytest.raises(ValidationError, match="between 0 and 100"):
            _m(pct="120")

    @pytest.mark.parametrize("value", ["usd", "US$", "EURO", 840])
    def test_currency_codes(self, value: Any) -> None:
        with pytest.raises(ValidationError):
            _m(ccy=value)

    def test_round_half_up_not_bankers(self) -> None:
        assert round_money(Decimal("49.875")) == Decimal("49.88")
        assert round_money(Decimal("0.125")) == Decimal("0.13")


class TestInvoiceRules:
    def test_lab_ground_truth_validates(self) -> None:
        from invoice_fixtures import CORRECT

        for email_id, payload in CORRECT.items():
            if email_id == "email_05_inconsistent_totals":
                with pytest.raises(ValidationError):
                    InvoiceBatch.model_validate(payload)
            else:
                InvoiceBatch.model_validate(payload)

    def test_line_amount_must_match_quantity_times_price(self) -> None:
        with pytest.raises(ValidationError) as exc:
            LineItem.model_validate(
                {"description": "x", "quantity": "3", "unit_price": "19.99", "amount": "59.79", "tax_rate_percent": "0"}
            )
        err = exc.value.errors()[0]
        assert err["type"] == "business_rule"
        assert err["ctx"]["violations"][0]["loc"] == "amount"
        assert "59.97" in err["ctx"]["violations"][0]["message"]

    def test_all_invoice_level_violations_are_reported_together(self, invoice_payload: dict[str, Any]) -> None:
        inv = invoice_payload["invoices"][0]
        inv["subtotal"] = "900.00"
        inv["tax_total"] = "60.00"
        inv["due_date"] = "2025-01-01"
        with pytest.raises(ValidationError) as exc:
            Invoice.model_validate(inv)
        locs = {v["loc"] for v in exc.value.errors()[0]["ctx"]["violations"]}
        assert locs == {"subtotal", "tax_total", "total", "due_date"}

    def test_tax_is_rounded_per_rate_group(self) -> None:
        items = [
            LineItem.model_validate(
                {"description": d, "quantity": "1", "unit_price": p, "amount": p, "tax_rate_percent": "7"}
            )
            for d, p in [("a", "0.07"), ("b", "0.07")]
        ]
        # per-line rounding would give 0.00 + 0.00; per-group gives round(0.14 * 7%) = 0.01
        assert tax_by_rate(items) == {Decimal("7"): Decimal("0.01")}

    def test_duplicate_invoice_numbers_rejected(self, invoice_payload: dict[str, Any]) -> None:
        invoice_payload["invoices"].append(copy.deepcopy(invoice_payload["invoices"][0]))
        with pytest.raises(ValidationError, match="duplicate invoice_number"):
            InvoiceBatch.model_validate(invoice_payload)

    def test_extra_keys_forbidden(self, invoice_payload: dict[str, Any]) -> None:
        invoice_payload["invoices"][0]["paid"] = True
        with pytest.raises(ValidationError) as exc:
            InvoiceBatch.model_validate(invoice_payload)
        assert exc.value.errors()[0]["type"] == "extra_forbidden"


class TestReportRules:
    def test_valid_report(self, report_payload: dict[str, Any]) -> None:
        report = FinancialReport.model_validate(report_payload)
        assert report.grand_total == Decimal("2276.00")

    def test_section_sum_mismatch(self, report_payload: dict[str, Any]) -> None:
        report_payload["sections"][0]["section_total"] = "1981.58"
        with pytest.raises(ValidationError, match="sum of line_items"):
            FinancialReport.model_validate(report_payload)

    def test_grand_total_and_period_rules(self, report_payload: dict[str, Any]) -> None:
        report_payload["grand_total"] = "2000.00"
        report_payload["sections"][1]["line_items"][0]["posted_on"] = "2025-04-02"
        report_payload["prepared_on"] = "2024-12-31"
        with pytest.raises(ValidationError) as exc:
            FinancialReport.model_validate(report_payload)
        locs = {v["loc"] for v in exc.value.errors()[0]["ctx"]["violations"]}
        assert locs == {"grand_total", "prepared_on", "sections[1].line_items[0].posted_on"}

    def test_period_order_and_duplicate_sections(self, report_payload: dict[str, Any]) -> None:
        bad = copy.deepcopy(report_payload)
        bad["period"] = {"start": "2025-03-31", "end": "2025-01-01"}
        with pytest.raises(ValidationError, match="before start"):
            FinancialReport.model_validate(bad)
        dup = copy.deepcopy(report_payload)
        dup["sections"][1]["name"] = "TRAVEL"
        with pytest.raises(ValidationError, match="duplicate section name"):
            FinancialReport.model_validate(dup)


def _walk(node: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(node, dict):
        if node.get("type") == "object":
            found.append(node)
        for v in node.values():
            found.extend(_walk(v))
    elif isinstance(node, list):
        for v in node:
            found.extend(_walk(v))
    return found


@pytest.mark.parametrize("model", [InvoiceBatch, FinancialReport])
def test_wire_schema_is_strict(model: type[BaseModel]) -> None:
    schema = transform_schema(model.model_json_schema())
    objects = _walk(schema)
    assert objects, "expected object schemas"
    for obj in objects:
        assert obj["additionalProperties"] is False
        assert set(obj["required"]) == set(obj["properties"])
    text = str(schema)
    assert "'minimum'" not in text and "'maxLength'" not in text  # unsupported keywords stripped
