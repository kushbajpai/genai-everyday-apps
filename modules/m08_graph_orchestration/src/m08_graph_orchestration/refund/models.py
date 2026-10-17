"""Domain models and the graph state schema for the CustomerRefundGraph.

Money is always integer cents. Floats in a payments path are a bug waiting to
happen (``0.1 + 0.2 != 0.3``), and integers serialise losslessly into
checkpoints.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from ..state import append_list


class Intent(StrEnum):
    REFUND_REQUEST = "refund_request"
    ORDER_STATUS = "order_status"
    OTHER = "other"


class TriageResult(BaseModel):
    """Structured output of the triage classifier (LLM or fake)."""

    model_config = ConfigDict(extra="forbid")

    intent: Intent
    order_id: str | None = Field(default=None, description="Order id like 'ORD-1001' if the customer gave one")
    requested_amount_cents: int | None = Field(
        default=None, ge=0, description="Refund amount the customer asked for, in cents; null = full refund"
    )
    reason: str = Field(description="One-sentence justification of the classification")
    confidence: float = Field(ge=0.0, le=1.0)


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str
    customer_id: str
    total_cents: int = Field(ge=0)
    refunded_cents: int = Field(ge=0, default=0)
    currency: str = "USD"
    status: Literal["placed", "shipped", "delivered", "cancelled"]
    placed_at: str

    @property
    def refundable_cents(self) -> int:
        return max(self.total_cents - self.refunded_cents, 0)


class PaymentReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payment_id: str
    idempotency_key: str
    order_id: str
    amount_cents: int = Field(gt=0)
    currency: str
    status: Literal["succeeded"]
    replayed: bool = Field(default=False, description="True if the gateway returned a cached result for the key")


class Notification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str = Field(min_length=1, max_length=120)
    body: str = Field(min_length=1, max_length=2000)


class Decision(StrEnum):
    AUTO_APPROVED = "auto_approved"
    PENDING_HUMAN = "pending_human"
    HUMAN_APPROVED = "human_approved"
    HUMAN_REJECTED = "human_rejected"
    DENIED = "denied"  # policy says no (exceeds refundable balance, cancelled order, ...)
    NOT_APPLICABLE = "not_applicable"  # not a refund, order not found, etc.


APPROVED_DECISIONS = frozenset({Decision.AUTO_APPROVED, Decision.HUMAN_APPROVED})


class RefundState(TypedDict, total=False):
    """Graph state. Each key is a channel; un-annotated channels use last-write-wins."""

    customer_id: str
    message: str
    triage: dict[str, Any]
    order: dict[str, Any] | None
    order_history: list[dict[str, Any]]
    refund_amount_cents: int
    decision: str
    decision_reason: str
    approval: dict[str, Any] | None
    payment: dict[str, Any] | None
    payment_error: str | None
    notification: dict[str, Any] | None
    audit_log: Annotated[list[dict[str, Any]], append_list]
    errors: Annotated[list[str], append_list]


class RefundOutcome(BaseModel):
    """API-facing view of a run, derived from its head checkpoint."""

    run_id: str
    status: str
    decision: str | None = None
    decision_reason: str | None = None
    amount_cents: int | None = None
    order_id: str | None = None
    payment_id: str | None = None
    notification: Notification | None = None
    awaiting_approval: bool = False
    checkpoint_id: str
