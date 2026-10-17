"""Confirmation notification generation + an idempotent outbox.

Two generators share one protocol:

* :class:`TemplateNotificationGenerator` -- deterministic, used offline and as
  the fallback when the LLM fails. Money amounts and ids come from state, never
  from model text.
* :class:`LLMNotificationGenerator` -- asks Claude for a friendlier wording via
  structured outputs, then *verifies* that the facts (amount, order id) survived.

Sending goes through an outbox keyed by run id, so a replayed notify node does
not email the customer twice.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from pathlib import Path
from typing import Any, Protocol, Self

from ..llm import LLMError, StructuredLLM
from .models import Decision, Notification

logger = logging.getLogger(__name__)


def format_usd(cents: int) -> str:
    return f"${cents // 100:,}.{cents % 100:02d}"


class NotificationGenerator(Protocol):
    def generate(self, facts: dict[str, Any]) -> Notification: ...


class TemplateNotificationGenerator:
    """Deterministic templates keyed by the outcome. The facts dict is built by the graph."""

    def generate(self, facts: dict[str, Any]) -> Notification:
        outcome = facts["outcome"]
        order_id = facts.get("order_id") or "your order"
        amount = format_usd(facts["amount_cents"]) if facts.get("amount_cents") else None
        match outcome:
            case "refunded":
                return Notification(
                    subject=f"Your refund for {order_id} is on its way",
                    body=(
                        f"We have issued a refund of {amount} for {order_id} "
                        f"(reference {facts['payment_id']}). It usually appears within 5-10 business days."
                    ),
                )
            case Decision.HUMAN_REJECTED | Decision.DENIED:
                return Notification(
                    subject=f"Update on your refund request for {order_id}",
                    body=f"We could not approve this refund: {facts.get('reason', 'policy')}. "
                    "Reply to this message if you would like a specialist to review it.",
                )
            case "payment_failed":
                return Notification(
                    subject=f"We hit a problem refunding {order_id}",
                    body="Your refund was approved but the payment processor declined it. "
                    "A specialist will contact you within one business day.",
                )
            case "order_status":
                return Notification(
                    subject=f"Status of {order_id}",
                    body=f"Your order {order_id} is currently '{facts.get('order_status', 'unknown')}'.",
                )
            case "order_not_found":
                return Notification(
                    subject="We could not find that order",
                    body="We could not match that order number to your account. "
                    "Please double-check the number (format ORD-1234).",
                )
            case "need_order_id":
                return Notification(
                    subject="Which order is this about?",
                    body="Happy to help with a refund -- please reply with your order number (format ORD-1234).",
                )
            case _:
                return Notification(
                    subject="We received your message",
                    body="Thanks for reaching out. A member of our support team will reply shortly.",
                )


NOTIFY_SYSTEM_PROMPT = """You write short, warm customer-support emails.
Use ONLY the facts provided in <facts>. Never promise anything not in the facts.
Always include the exact order id and the exact amount string if they are present."""


class LLMNotificationGenerator:
    """LLM-drafted wording with fact verification and a deterministic fallback."""

    def __init__(self, llm: StructuredLLM, fallback: NotificationGenerator | None = None) -> None:
        self._llm = llm
        self._fallback = fallback or TemplateNotificationGenerator()

    def generate(self, facts: dict[str, Any]) -> Notification:
        try:
            draft = self._llm.parse(
                system=NOTIFY_SYSTEM_PROMPT,
                user=f"<facts>{json.dumps(facts, sort_keys=True)}</facts>",
                schema=Notification,
                max_tokens=600,
            )
        except LLMError as exc:
            logger.warning("notification LLM failed (%s); using template", exc)
            return self._fallback.generate(facts)
        required = [str(facts["order_id"])] if facts.get("order_id") else []
        if facts.get("amount_cents") and facts.get("outcome") == "refunded":
            required.append(format_usd(facts["amount_cents"]))
        missing = [r for r in required if r not in draft.body]
        if missing:
            logger.warning("LLM draft dropped facts %s; using template", missing)
            return self._fallback.generate(facts)
        return draft


class OutboxError(Exception):
    pass


class SqliteOutbox:
    """Transactional outbox: one message per (run_id) -- a replay cannot double-send.

    A separate relay process would read ``status='queued'`` rows and deliver them.
    """

    _DDL = """
    CREATE TABLE IF NOT EXISTS outbox (
        dedupe_key  TEXT PRIMARY KEY,
        customer_id TEXT NOT NULL,
        subject     TEXT NOT NULL,
        body        TEXT NOT NULL,
        status      TEXT NOT NULL DEFAULT 'queued'
    );
    """

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        try:
            self._conn = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(self._DDL)
        except sqlite3.Error as exc:
            raise OutboxError(f"cannot open outbox {self.path!r}: {exc}") from exc

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def enqueue(self, *, dedupe_key: str, customer_id: str, notification: Notification) -> bool:
        """Queue a message; returns False if this dedupe key was already queued."""
        with self._lock:
            try:
                cur = self._conn.execute(
                    "INSERT OR IGNORE INTO outbox (dedupe_key, customer_id, subject, body) VALUES (?, ?, ?, ?)",
                    (dedupe_key, customer_id, notification.subject, notification.body),
                )
            except sqlite3.Error as exc:
                raise OutboxError(f"enqueue failed: {exc}") from exc
        return cur.rowcount == 1

    def count(self, customer_id: str | None = None) -> int:
        with self._lock:
            if customer_id is None:
                row = self._conn.execute("SELECT COUNT(*) FROM outbox").fetchone()
            else:
                row = self._conn.execute("SELECT COUNT(*) FROM outbox WHERE customer_id = ?", (customer_id,)).fetchone()
        return int(row[0])
