"""Scripted model behaviour for the offline ResilientDataExtractor demo (capstone solution)."""

from __future__ import annotations

import copy
import json
from typing import Any, Final

from m02_structured_outputs import LLMResponse, ScriptedLLM


def _item(desc: str, posted_on: str, amount: str) -> dict[str, str]:
    return {"description": desc, "posted_on": posted_on, "amount": amount}


CORRECT: Final[dict[str, dict[str, Any]]] = {
    "report_01_expense_report": {
        "report_id": "EXP-2025-Q1-0042",
        "report_type": "expense_report",
        "entity_name": "Jordan Lee (Sales, EMEA)",
        "currency": "USD",
        "period": {"start": "2025-01-01", "end": "2025-03-31"},
        "prepared_on": "2025-04-03",
        "sections": [
            {
                "name": "Travel",
                "line_items": [
                    _item("Flight SFO-LHR (economy plus)", "2025-01-14", "1240.60"),
                    _item("Hotel, London, 3 nights", "2025-01-15", "687.00"),
                    _item("Taxi to client site", "2025-01-17", "54.25"),
                ],
                "section_total": "1981.85",
            },
            {
                "name": "Meals",
                "line_items": [
                    _item("Client dinner (4 attendees)", "2025-01-16", "212.40"),
                    _item("Team lunch", "2025-02-20", "86.75"),
                ],
                "section_total": "299.15",
            },
            {
                "name": "Software",
                "line_items": [
                    _item("Notion seat", "2025-03-01", "10.00"),
                    _item("Figma seat refund", "2025-03-02", "-15.00"),
                ],
                "section_total": "-5.00",
            },
        ],
        "grand_total": "2276.00",
    },
    "report_02_quarterly_statement": {
        "report_id": "FAC-Q2-2025",
        "report_type": "quarterly_statement",
        "entity_name": "Northwind Traders -- Facilities Dept.",
        "currency": "USD",
        "period": {"start": "2025-04-01", "end": "2025-06-30"},
        "prepared_on": "2025-07-05",
        "sections": [
            {
                "name": "Utilities",
                "line_items": [
                    _item("Electricity, April", "2025-04-30", "3412.18"),
                    _item("Electricity, May", "2025-05-31", "3198.44"),
                    _item("Water, Q2", "2025-06-30", "842.10"),
                ],
                "section_total": "7452.72",
            },
            {
                "name": "Maintenance",
                "line_items": [
                    _item("HVAC service contract", "2025-05-12", "1850.00"),
                    _item("Elevator inspection", "2025-06-03", "600.00"),
                    _item("Warranty credit (vendor)", "2025-06-15", "-250.00"),
                ],
                "section_total": "2200.00",
            },
        ],
        "grand_total": "9652.72",
    },
    "report_03_reimbursement_claim": {
        "report_id": "RC-3391",
        "report_type": "reimbursement_claim",
        "entity_name": "Sam Ortiz",
        "currency": "USD",
        "period": {"start": "2025-02-01", "end": "2025-02-28"},
        "prepared_on": "2025-02-28",
        "sections": [
            {
                "name": "Conference: DevCon Berlin",
                "line_items": [
                    _item("Registration fee", "2025-02-10", "899.00"),
                    _item("Train", "2025-02-11", "112.40"),
                    _item("Hotel, 2 nights", "2025-02-11", "398.00"),
                ],
                "section_total": "1409.40",
            },
            {
                "name": "Misc",
                "line_items": [_item("Adapter cable", "2025-02-12", "24.99")],
                "section_total": "24.99",
            },
        ],
        "grand_total": "1434.39",
    },
}


def _dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, separators=(",", ":"))


def offline_script(report_id: str) -> list[LLMResponse]:
    good = CORRECT[report_id]
    match report_id:
        case "report_02_quarterly_statement":
            # Attempt 1: dates copied verbatim ("Apr 30th"). Attempt 2: dates fixed, but the
            # parenthesised credit "(250.00)" read as positive -> section sum fails. Attempt 3: correct.
            bad_dates = copy.deepcopy(good)
            bad_dates["sections"][0]["line_items"][0]["posted_on"] = "Apr 30th"
            bad_dates["sections"][1]["line_items"][1]["posted_on"] = "Jun 3rd"
            bad_sign = copy.deepcopy(good)
            bad_sign["sections"][1]["line_items"][2]["amount"] = "250.00"
            return [ScriptedLLM.reply_json(bad_dates), ScriptedLLM.reply_json(bad_sign), ScriptedLLM.reply_json(good)]
        case "report_03_reimbursement_claim":
            # Four different failures in a row -> dead letter after 3 self-healing retries.
            wrong_type = copy.deepcopy(good)
            wrong_type["sections"][1]["line_items"] = {"description": "Adapter cable", "amount": "24.99"}
            sum_mismatch = copy.deepcopy(good)
            sum_mismatch["sections"][0]["section_total"] = "1409.00"
            bad_date = copy.deepcopy(good)
            bad_date["sections"][1]["line_items"][0]["posted_on"] = "2025-02-30"
            return [
                ScriptedLLM.reply(_dumps(good)[:-1] + ",}"),  # malformed JSON (trailing comma)
                ScriptedLLM.reply_json(wrong_type),
                ScriptedLLM.reply_json(sum_mismatch),
                ScriptedLLM.reply_json(bad_date),
            ]
        case _:
            return [ScriptedLLM.reply_json(good)]
