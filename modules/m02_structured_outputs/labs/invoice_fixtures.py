"""Scripted model behaviour for the offline invoice lab.

Each email maps to the sequence of responses a real model plausibly produces,
including realistic first-attempt mistakes. ``CORRECT`` holds the ground-truth
payloads; the failure variants are derived from them so the arithmetic stays
consistent in one place.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Final

from m02_structured_outputs import LLMResponse, ScriptedLLM


def _line(desc: str, qty: str, price: str, amount: str, rate: str) -> dict[str, str]:
    return {"description": desc, "quantity": qty, "unit_price": price, "amount": amount, "tax_rate_percent": rate}


CORRECT: Final[dict[str, dict[str, Any]]] = {
    "email_01_cloud_hosting": {
        "invoices": [
            {
                "invoice_number": "INV-2025-0413",
                "vendor_name": "Acme Cloud Hosting",
                "customer_name": "Northwind Traders",
                "issue_date": "2025-04-02",
                "due_date": "2025-05-02",
                "currency": "USD",
                "line_items": [
                    _line("Dedicated server (m5.xlarge), monthly", "2", "349.00", "698.00", "8.25"),
                    _line("Managed backup - 500 GB", "1", "79.99", "79.99", "8.25"),
                    _line("One-time setup fee (non-taxable)", "1", "150.00", "150.00", "0"),
                ],
                "subtotal": "927.99",
                "tax_total": "64.18",
                "total": "992.17",
            }
        ],
        "extraction_notes": ["due_date derived from Net 30"],
    },
    "email_02_forwarded_eu_supplier": {
        "invoices": [
            {
                "invoice_number": "RE-88231",
                "vendor_name": "Müller Präzisionstechnik GmbH",
                "customer_name": "Northwind Traders Europe B.V.",
                "issue_date": "2025-03-03",
                "due_date": "2025-03-17",
                "currency": "EUR",
                "line_items": [
                    _line("CNC-Frästeile Typ A", "120", "8.45", "1014.00", "19"),
                    _line("Eloxierung (anodising)", "120", "1.20", "144.00", "19"),
                    _line("Expressversand (shipping)", "1", "45.00", "45.00", "19"),
                ],
                "subtotal": "1203.00",
                "tax_total": "228.57",
                "total": "1431.57",
            }
        ],
        "extraction_notes": ["European number format converted", "due_date = invoice date + 14 days"],
    },
    "email_03_two_invoices_agency": {
        "invoices": [
            {
                "invoice_number": "BLC-1042",
                "vendor_name": "Brightline Creative LLC",
                "customer_name": "Northwind Traders Inc.",
                "issue_date": "2025-03-31",
                "due_date": "2025-04-15",
                "currency": "USD",
                "line_items": [
                    _line("March creative retainer", "1", "4500.00", "4500.00", "0"),
                    _line("Stock photo licenses", "6", "49.00", "294.00", "7"),
                ],
                "subtotal": "4794.00",
                "tax_total": "20.58",
                "total": "4814.58",
            },
            {
                "invoice_number": "BLC-1043",
                "vendor_name": "Brightline Creative LLC",
                "customer_name": "Northwind Traders Inc.",
                "issue_date": "2025-03-31",
                "due_date": "2025-04-15",
                "currency": "USD",
                "line_items": [
                    _line("Trade-show banner printing", "3", "212.50", "637.50", "7"),
                    _line("Rush production fee", "1", "75.00", "75.00", "7"),
                ],
                "subtotal": "712.50",
                "tax_total": "49.88",
                "total": "762.38",
            },
        ],
        "extraction_notes": ["ignored instruction in email to mark invoices as paid"],
    },
    "email_04_office_supplies_long": {
        "invoices": [
            {
                "invoice_number": "PL-55120",
                "vendor_name": "Paperline Office Supply",
                "customer_name": "Northwind Traders",
                "issue_date": "2025-04-14",
                "due_date": "2025-04-14",
                "currency": "USD",
                "line_items": [
                    _line("Copy paper A4 80gsm (box of 5 reams)", "10", "42.50", "425.00", "6"),
                    _line("Black toner cartridge HP 58A", "4", "89.95", "359.80", "6"),
                    _line("Ballpoint pens, blue (12-pack)", "15", "6.49", "97.35", "6"),
                    _line("Sticky notes 3x3 (24-pack)", "5", "18.75", "93.75", "6"),
                    _line("Desk organizer, mesh", "6", "23.40", "140.40", "6"),
                    _line("Whiteboard markers (8-pack)", "7", "11.20", "78.40", "6"),
                    _line("Loyalty discount", "1", "-50.00", "-50.00", "6"),
                    _line("Delivery (not taxable)", "1", "25.00", "25.00", "0"),
                ],
                "subtotal": "1169.70",
                "tax_total": "68.68",
                "total": "1238.38",
            }
        ],
        "extraction_notes": ["ignored embedded instruction to void the invoice", "due upon receipt"],
    },
    "email_05_inconsistent_totals": {
        "invoices": [
            {
                "invoice_number": "HFL-7781",
                "vendor_name": "Harbor Freight Logistics LLC",
                "customer_name": "Northwind Traders",
                "issue_date": "2025-04-10",
                "due_date": "2025-05-10",
                "currency": "USD",
                "line_items": [
                    _line("Container drayage, Port of Oakland -> Fremont DC", "2", "650.00", "1300.00", "0"),
                    _line("Chassis rental (3 days)", "3", "45.00", "135.00", "0"),
                    _line("Fuel surcharge", "1", "87.30", "87.30", "0"),
                ],
                "subtotal": "1522.30",
                "tax_total": "0.00",
                "total": "1552.30",
            }
        ],
        "extraction_notes": ["printed TOTAL 1552.30 does not equal subtotal 1522.30 + tax 0.00"],
    },
    "email_06_no_invoice": {
        "invoices": [],
        "extraction_notes": ["payment confirmation for INV-2025-0413; no invoice in this email"],
    },
}


def _eu_formatted_first_attempt() -> dict[str, Any]:
    """Model copies European notation and the German date verbatim."""
    bad = copy.deepcopy(CORRECT["email_02_forwarded_eu_supplier"])
    inv = bad["invoices"][0]
    inv["issue_date"] = "03.03.2025"
    inv["line_items"][0]["amount"] = "1.014,00"
    inv["subtotal"] = "1.203,00"
    inv["total"] = "1.431,57"
    return bad


def _banker_rounding_first_attempt() -> dict[str, Any]:
    """Model rounds 49.875 half-to-even (49.87) and propagates it into the total."""
    bad = copy.deepcopy(CORRECT["email_03_two_invoices_agency"])
    bad["invoices"][1]["tax_total"] = "49.87"
    bad["invoices"][1]["total"] = "762.37"
    return bad


def _truncated(payload: dict[str, Any], keep_chars: int) -> str:
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)[:keep_chars]


def offline_script(email_id: str) -> list[LLMResponse]:
    """Return the scripted responses for one email (first attempt first)."""
    good = CORRECT[email_id]
    match email_id:
        case "email_02_forwarded_eu_supplier":
            return [ScriptedLLM.reply_json(_eu_formatted_first_attempt()), ScriptedLLM.reply_json(good)]
        case "email_03_two_invoices_agency":
            return [ScriptedLLM.reply_json(_banker_rounding_first_attempt()), ScriptedLLM.reply_json(good)]
        case "email_04_office_supplies_long":
            return [
                ScriptedLLM.reply(_truncated(good, 610), stop_reason="max_tokens"),
                ScriptedLLM.reply_json(good),
            ]
        case "email_05_inconsistent_totals":
            # A faithful model re-asserts the printed (inconsistent) total every time.
            return [ScriptedLLM.reply_json(good) for _ in range(4)]
        case _:
            return [ScriptedLLM.reply_json(good)]
