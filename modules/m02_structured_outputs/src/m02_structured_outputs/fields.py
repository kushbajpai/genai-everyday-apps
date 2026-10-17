"""Strict, LLM-facing scalar types: money, quantities, percentages, ISO-8601 dates.

Design rules shared by every type in this file:

* The JSON Schema we *send* to the model describes each value as a plain string
  with an explicit format description. Constrained decoding then guarantees the
  model emits a string, and these validators enforce the exact lexical format
  client-side (the API does not enforce ``pattern``/``minimum``/``maximum``).
* Binary floats are rejected for money. JSON numbers are parsed with
  ``json.loads(..., parse_float=Decimal)`` by the extractor, so a numeric
  literal arrives here as an exact ``Decimal``, never as a lossy ``float``.
* Every failure raises ``PydanticCustomError`` with a stable ``type`` string and a
  message written *for the model*: the message is fed back verbatim in the
  repair turn, so it states what was received and what is expected.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Annotated, Any, Final

from pydantic import BeforeValidator, PlainSerializer, WithJsonSchema
from pydantic_core import PydanticCustomError

CENT: Final[Decimal] = Decimal("0.01")
_DECIMAL_STRING = re.compile(r"^-?\d+(\.\d+)?$")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CURRENCY = re.compile(r"^[A-Z]{3}$")


def round_money(value: Decimal) -> Decimal:
    """Round to cents with ROUND_HALF_UP (the commercial rounding rule, not banker's)."""
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def _coerce_decimal(value: Any, *, kind: str, max_places: int) -> Decimal:
    """Convert a raw JSON value into an exact Decimal or raise a model-readable error."""
    if isinstance(value, bool):  # bool is a subclass of int: reject it explicitly
        raise PydanticCustomError(
            f"{kind}_type", "expected a decimal string like \"12.50\", got boolean {value}", {"value": value}
        )
    if isinstance(value, float):
        raise PydanticCustomError(
            f"{kind}_float",
            "binary float {value} is not allowed; emit the amount as a decimal string like \"12.50\"",
            {"value": value},
        )
    if isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, Decimal):
        dec = value
    elif isinstance(value, str):
        text = value.strip()
        if not _DECIMAL_STRING.fullmatch(text):
            raise PydanticCustomError(
                f"{kind}_format",
                "'{value}' is not a plain decimal string; use digits with an optional '-' and a '.' decimal "
                "separator, no currency symbols, spaces or thousands separators (e.g. \"1234.50\")",
                {"value": value},
            )
        try:
            dec = Decimal(text)
        except InvalidOperation as exc:  # pragma: no cover - regex already guarantees parseability
            raise PydanticCustomError(f"{kind}_format", "'{value}' is not a decimal", {"value": value}) from exc
    else:
        raise PydanticCustomError(
            f"{kind}_type",
            "expected a decimal string like \"12.50\", got {type_name}",
            {"type_name": type(value).__name__},
        )
    if not dec.is_finite():
        raise PydanticCustomError(f"{kind}_format", "amount must be finite", {})
    exponent = dec.as_tuple().exponent
    if isinstance(exponent, int) and exponent < -max_places:
        raise PydanticCustomError(
            f"{kind}_precision",
            "'{value}' has more than {max_places} decimal places",
            {"value": str(value), "max_places": max_places},
        )
    return dec


def _to_money(value: Any) -> Decimal:
    return _coerce_decimal(value, kind="money", max_places=2).quantize(CENT)


def _to_quantity(value: Any) -> Decimal:
    dec = _coerce_decimal(value, kind="quantity", max_places=4)
    if dec <= 0:
        raise PydanticCustomError("quantity_range", "quantity must be > 0, got {value}", {"value": str(dec)})
    return dec


def _to_percent(value: Any) -> Decimal:
    dec = _coerce_decimal(value, kind="percent", max_places=3)
    if not Decimal(0) <= dec <= Decimal(100):
        raise PydanticCustomError(
            "percent_range", "percentage must be between 0 and 100, got {value}", {"value": str(dec)}
        )
    return dec


def _to_iso_date(value: Any) -> date:
    if isinstance(value, datetime):
        raise PydanticCustomError(
            "iso_date", "expected a calendar date YYYY-MM-DD, got a datetime {value}", {"value": str(value)}
        )
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not _ISO_DATE.fullmatch(value.strip()):
        raise PydanticCustomError(
            "iso_date",
            "'{value}' is not an ISO-8601 calendar date; use exactly YYYY-MM-DD (e.g. \"2025-03-14\")",
            {"value": str(value)},
        )
    try:
        return date.fromisoformat(value.strip())
    except ValueError as exc:
        raise PydanticCustomError(
            "iso_date", "'{value}' is not a real calendar date ({reason})", {"value": value, "reason": str(exc)}
        ) from exc


def _to_currency(value: Any) -> str:
    if not isinstance(value, str) or not _CURRENCY.fullmatch(value.strip()):
        raise PydanticCustomError(
            "currency_code",
            "'{value}' is not an ISO-4217 code; use three uppercase letters such as \"USD\" or \"EUR\"",
            {"value": str(value)},
        )
    return value.strip()


def _decimal_to_str(value: Decimal) -> str:
    return format(value, "f")


Money = Annotated[
    Decimal,
    BeforeValidator(_to_money),
    PlainSerializer(_decimal_to_str, return_type=str, when_used="json"),
    WithJsonSchema(
        {
            "type": "string",
            "description": 'Monetary amount as a plain decimal string with at most 2 decimal places, e.g. "1234.50" '
            'or "-20.00". No currency symbols, no thousands separators, "." as decimal separator.',
        }
    ),
]
"""Exact money value (Decimal quantized to cents)."""

Quantity = Annotated[
    Decimal,
    BeforeValidator(_to_quantity),
    PlainSerializer(_decimal_to_str, return_type=str, when_used="json"),
    WithJsonSchema(
        {
            "type": "string",
            "description": 'Positive quantity as a decimal string with at most 4 decimal places, e.g. "3" or "1.5".',
        }
    ),
]

Percent = Annotated[
    Decimal,
    BeforeValidator(_to_percent),
    PlainSerializer(_decimal_to_str, return_type=str, when_used="json"),
    WithJsonSchema(
        {
            "type": "string",
            "description": 'Percentage between 0 and 100 as a decimal string, e.g. "8.25" means 8.25%. Use "0" '
            "when the line is untaxed.",
        }
    ),
]

IsoDate = Annotated[
    date,
    BeforeValidator(_to_iso_date),
    WithJsonSchema({"type": "string", "format": "date", "description": "ISO-8601 calendar date YYYY-MM-DD."}),
]

CurrencyCode = Annotated[
    str,
    BeforeValidator(_to_currency),
    WithJsonSchema({"type": "string", "description": 'ISO-4217 currency code, three uppercase letters, e.g. "USD".'}),
]
