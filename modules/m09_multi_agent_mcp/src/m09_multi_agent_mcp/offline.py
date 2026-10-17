"""Scripted stand-ins for Claude, shared by the labs and the test-suite.

Nothing here calls the network.  The scripts are written the way a real model would
behave on these tasks - including its mistakes (a SQL query with a wrong column, a
patch that violates the style guide) - so the offline runs exercise the same
self-correction and review loops a live run does.
"""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .llm import ScriptedLLM, ScriptStep
from .messages import AnalysisRequest, DelegationPlan, ExecutiveSummary, SQLDraft
from .triage.models import PatchDraft, RootCauseHypothesis, TextEdit, TriageAssessment

# ------------------------------------------------------------ Messages API fake


def make_message(content: Sequence[Mapping[str, Any]], stop_reason: str, *, message_id: str = "msg_offline") -> Any:
    """Build a real ``anthropic`` ``BetaMessage`` object from plain dicts."""
    from anthropic.types.beta import BetaMessage

    return BetaMessage.model_validate(
        {
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": list(content),
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }
    )


MessageStep = Any | Callable[[dict[str, Any]], Any]


class ScriptedMessagesAPI:
    """Implements ``create(**kwargs)``; each step is a message or ``kwargs -> message``."""

    def __init__(self, steps: Sequence[MessageStep]) -> None:
        self._steps: deque[MessageStep] = deque(steps)
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        # Snapshot the list: the caller keeps appending to the same `messages` object,
        # exactly as a real client serializes the request at call time.
        self.requests.append({**kwargs, "messages": list(kwargs.get("messages", []))})
        if not self._steps:
            raise RuntimeError("ScriptedMessagesAPI has no responses left")
        step = self._steps.popleft()
        return step(kwargs) if callable(step) else step


def _last_tool_results(kwargs: Mapping[str, Any]) -> list[dict[str, Any]]:
    last = kwargs["messages"][-1]
    return [b for b in last["content"] if isinstance(b, dict) and b.get("type") == "tool_result"]


def ops_assistant_script() -> ScriptedMessagesAPI:
    """Turn 1: call two MCP tools in parallel. Turn 2: answer from the tool results."""

    def answer(kwargs: dict[str, Any]) -> Any:
        texts = {}
        for result in _last_tool_results(kwargs):
            texts[result["tool_use_id"]] = "".join(b["text"] for b in result["content"] if b["type"] == "text")
        rows = json.loads(texts["toolu_02"])["rows"]
        best_region, best_revenue = rows[0]
        diag = json.loads(texts["toolu_01"])
        text = (
            f"The server runs Python {diag['python_version']}. "
            f"{best_region} leads 2025 revenue with ${best_revenue:,.2f}; "
            f"{len(rows)} regions reported sales."
        )
        return make_message([{"type": "text", "text": text}], "end_turn", message_id="msg_offline_2")

    first = make_message(
        [
            {"type": "text", "text": "I'll check the server and query revenue by region."},
            {"type": "tool_use", "id": "toolu_01", "name": "ops__system_diagnostics", "input": {}},
            {
                "type": "tool_use",
                "id": "toolu_02",
                "name": "ops__query_database",
                "input": {
                    "sql": (
                        "SELECT r.name, ROUND(SUM(o.quantity * p.unit_price * (1 - o.discount)), 2) AS revenue "
                        "FROM orders o JOIN regions r ON r.id = o.region_id JOIN products p ON p.id = o.product_id "
                        "WHERE o.order_date BETWEEN ? AND ? GROUP BY r.name ORDER BY revenue DESC"
                    ),
                    "params": ["2025-01-01", "2025-12-31"],
                },
            },
        ],
        "tool_use",
        message_id="msg_offline_1",
    )
    return ScriptedMessagesAPI([first, answer])


# ------------------------------------------------------- analytics team script
REVENUE_EXPR = "o.quantity * p.unit_price * (1 - o.discount)"


def _summary_from_prompt(prompt: str) -> ExecutiveSummary:
    findings = {
        m.group(1): json.loads(m.group(2))
        for m in re.finditer(r'<finding task="([^"]+)">(.*?)</finding>', prompt, flags=re.S)
    }
    regions = findings["t1"]["rows"]
    quarters = findings["t2"]["rows"]
    top_product = findings["t3"]["rows"][0]
    total = sum(r[1] for r in regions)
    leader, leader_rev = regions[0]
    laggard, laggard_rev = regions[-1]
    best_q = max(quarters, key=lambda r: r[1])
    worst_q = min(quarters, key=lambda r: r[1])
    return ExecutiveSummary(
        headline=f"2025 revenue reached ${total:,.2f}, led by {leader} ({leader_rev / total:.0%} of total)",
        key_points=[
            f"{leader} generated ${leader_rev:,.2f}; {laggard} trailed at ${laggard_rev:,.2f}.",
            f"Strongest quarter: {best_q[0]} (${best_q[1]:,.2f}); weakest: {worst_q[0]} (${worst_q[1]:,.2f}).",
            f"Top product: {top_product[0]} with ${top_product[1]:,.2f}.",
        ],
        risks=[f"Revenue concentration: {leader} alone is {leader_rev / total:.0%} of sales."],
        recommendation=f"Fund a {laggard} growth pilot and protect {leader} renewals.",
    )


def analytics_script() -> ScriptedLLM:
    plan = DelegationPlan(
        objective="Explain 2025 revenue performance for the board",
        analyses=[
            AnalysisRequest(question="What was 2025 revenue by region?", rationale="Where the money comes from"),
            AnalysisRequest(question="What was 2025 revenue by quarter?", rationale="Momentum through the year"),
            AnalysisRequest(question="Which product earned the most revenue in 2025?", rationale="Product bets"),
        ],
    )
    joins = "FROM orders o JOIN products p ON p.id = o.product_id"
    steps: dict[str, list[ScriptStep]] = {
        "supervisor": [plan],
        "data_engineer": [
            SQLDraft(
                sql=(
                    f"SELECT r.name AS region, ROUND(SUM({REVENUE_EXPR}), 2) AS revenue {joins} "
                    "JOIN regions r ON r.id = o.region_id WHERE o.order_date BETWEEN ? AND ? "
                    "GROUP BY r.name ORDER BY revenue DESC"
                ),
                params=["2025-01-01", "2025-12-31"],
                explanation="Sum discounted line revenue per region.",
            ),
            SQLDraft(  # first attempt references a column that does not exist -> self-correction
                sql=f"SELECT o.quarter, ROUND(SUM({REVENUE_EXPR}), 2) {joins} GROUP BY o.quarter",
                params=[],
                explanation="Revenue per quarter.",
            ),
            SQLDraft(
                sql=(
                    "SELECT 'Q' || ((CAST(strftime('%m', o.order_date) AS INTEGER) + 2) / 3) AS quarter, "
                    f"ROUND(SUM({REVENUE_EXPR}), 2) AS revenue {joins} "
                    "WHERE o.order_date BETWEEN ? AND ? GROUP BY quarter ORDER BY quarter"
                ),
                params=["2025-01-01", "2025-12-31"],
                explanation="Derive the quarter from order_date (there is no quarter column).",
            ),
            SQLDraft(
                sql=(
                    f"SELECT p.name AS product, ROUND(SUM({REVENUE_EXPR}), 2) AS revenue {joins} "
                    "GROUP BY p.name ORDER BY revenue DESC LIMIT ?"
                ),
                params=[1],
                explanation="Rank products by revenue.",
            ),
        ],
        "report_writer": [_summary_from_prompt],
    }
    return ScriptedLLM(steps)


# ----------------------------------------------------------- bug triage script
BUGGY_BLOCK = "    totals = [order_total(order) for order in orders]\n    return round(sum(totals) / len(totals), 2)"
REGRESSION_TEST = (
    "def test_average_order_value_empty_orders_returns_zero() -> None:\n"
    "    assert average_order_value([]) == 0.0\n"
)


def triage_patch_drafts() -> tuple[PatchDraft, PatchDraft]:
    """Revision 1 breaks style rule E501 (a 110-char comment); revision 2 is clean."""
    long_comment = (
        "    # An empty region (no orders yet this period) has no meaningful average, so we report 0.0 here."
    )
    rev1 = PatchDraft(
        edits=[
            TextEdit(
                old=BUGGY_BLOCK,
                new=(
                    "    totals = [order_total(order) for order in orders]\n"
                    f"    if not totals:\n    {long_comment}\n        return 0.0\n"
                    "    return round(sum(totals) / len(totals), 2)"
                ),
            )
        ],
        test_code=REGRESSION_TEST,
        rationale="Guard the empty sequence so the mean is defined.",
    )
    rev2 = PatchDraft(
        edits=[
            TextEdit(
                old=BUGGY_BLOCK,
                new=(
                    "    totals = [order_total(order) for order in orders]\n"
                    "    if not totals:\n"
                    "        # No orders yet this period: report 0.0 so dashboards still render.\n"
                    "        return 0.0\n"
                    "    return round(sum(totals) / len(totals), 2)"
                ),
            )
        ],
        test_code=REGRESSION_TEST,
        rationale="Guard the empty sequence; comment wrapped to satisfy E501.",
    )
    return rev1, rev2


def triage_script(*, patch_steps: Sequence[ScriptStep] | None = None) -> ScriptedLLM:
    rev1, rev2 = triage_patch_drafts()
    return ScriptedLLM(
        {
            "triage": [
                TriageAssessment(
                    severity="sev2",
                    summary="Regional dashboard returns HTTP 500 for any region with zero orders in the period.",
                )
            ],
            "code_analysis": [
                RootCauseHypothesis(
                    root_cause=(
                        "average_order_value divides by len(totals) without handling an empty sequence; "
                        "a region with no orders passes [] and len([]) == 0 raises ZeroDivisionError."
                    ),
                    confidence=0.95,
                )
            ],
            "patch": list(patch_steps) if patch_steps is not None else [rev1, rev2],
        }
    )
