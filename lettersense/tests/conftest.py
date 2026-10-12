"""Test doubles: a fake Anthropic client so tests run offline, fast and free."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from lettersense.models import (
    ActionItem,
    Deadline,
    LetterAnalysis,
    Level,
    MoneyItem,
    ScamAssessment,
)


def sample_analysis(**overrides: Any) -> LetterAnalysis:
    data: dict[str, Any] = {
        "document_type": "Electricity bill",
        "sender": "City Power Co.",
        "plain_summary": "You owe $84.20 for March. Pay by April 15 to avoid a late fee.",
        "urgency": Level.MEDIUM,
        "amounts": [MoneyItem(label="Amount due", amount=84.2, currency="USD")],
        "deadlines": [
            Deadline(description="Pay the bill", date="2026-04-15", is_hard_deadline=True),
            Deadline(description="Call if you dispute it", date=None, is_hard_deadline=False),
        ],
        "action_items": [ActionItem(step="Pay $84.20 online", priority=Level.HIGH)],
        "scam_risk": ScamAssessment(level=Level.LOW, signals=[]),
        "questions_to_ask": ["Can I set up autopay?"],
    }
    data.update(overrides)
    return LetterAnalysis(**data)


@dataclass
class FakeMessages:
    parsed: LetterAnalysis | None = None
    stop_reason: str = "end_turn"
    answer: str = "Yes, you can."
    error: Exception | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def parse(self, **kwargs: Any) -> Any:
        self.calls.append({"method": "parse", **kwargs})
        if self.error:
            raise self.error
        return SimpleNamespace(parsed_output=self.parsed, stop_reason=self.stop_reason)

    async def create(self, **kwargs: Any) -> Any:
        # Snapshot messages: the analyzer appends to the same list after the call returns.
        self.calls.append({"method": "create", **kwargs, "messages": list(kwargs["messages"])})
        if self.error:
            raise self.error
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=self.answer)],
            stop_reason=self.stop_reason,
        )


@dataclass
class FakeClient:
    messages: FakeMessages


@pytest.fixture
def fake_client() -> FakeClient:
    return FakeClient(FakeMessages(parsed=sample_analysis()))
