"""Domain models. These double as the JSON schema Claude must fill in (structured outputs)."""

from __future__ import annotations

import datetime as dt
from enum import StrEnum

from pydantic import BaseModel, Field


class Level(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class MoneyItem(BaseModel):
    label: str = Field(description="What the money is for, e.g. 'Amount due' or 'Late fee'.")
    amount: float = Field(description="Numeric amount, no currency symbol.")
    currency: str = Field(description="ISO 4217 code such as USD, EUR, INR. Guess from context.")


class Deadline(BaseModel):
    description: str = Field(description="What must happen by this date.")
    date: str | None = Field(
        description="The date in YYYY-MM-DD format, or null if the letter gives no exact date."
    )
    is_hard_deadline: bool = Field(
        description="True if missing it has consequences (penalty, cancellation, legal action)."
    )

    def parsed_date(self) -> dt.date | None:
        """The deadline as a date, or None when missing or not a valid ISO date."""
        if not self.date:
            return None
        try:
            return dt.date.fromisoformat(self.date)
        except ValueError:
            return None


class ActionItem(BaseModel):
    step: str = Field(description="One concrete thing the reader should do, in plain words.")
    priority: Level


class ScamAssessment(BaseModel):
    level: Level = Field(description="How likely this document is a scam or phishing attempt.")
    signals: list[str] = Field(
        description="Specific red flags found in the document. Empty if none."
    )


class LetterAnalysis(BaseModel):
    document_type: str = Field(
        description="Short label, e.g. 'Electricity bill', 'Tax notice', 'Insurance renewal'."
    )
    sender: str | None = Field(description="Who sent it, or null if unclear.")
    plain_summary: str = Field(description="3-5 sentences a 12-year-old could follow. No jargon.")
    urgency: Level
    amounts: list[MoneyItem]
    deadlines: list[Deadline]
    action_items: list[ActionItem]
    scam_risk: ScamAssessment
    questions_to_ask: list[str] = Field(
        description="Questions the reader may want to ask the sender before acting."
    )
