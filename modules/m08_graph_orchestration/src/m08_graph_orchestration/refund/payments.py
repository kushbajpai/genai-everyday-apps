"""Payment gateway tool with Stripe-style idempotency keys.

Why idempotency is non-negotiable in a checkpointed graph: the engine
guarantees *at-least-once* execution of a node, not exactly-once. A node can
run again after

* a crash between "gateway charged" and "checkpoint written",
* a retry after a timeout whose request actually succeeded,
* a time-travel replay from a checkpoint before the payment node.

The only way to make the *effect* exactly-once is for the side-effecting
system to dedupe on a key that is stable across all of those re-executions.
The graph derives that key from the run id (thread id) + order id.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
from pathlib import Path
from typing import Protocol, Self

from ..errors import TransientError
from .models import PaymentReceipt

logger = logging.getLogger(__name__)


class PaymentError(Exception):
    """Base class for payment failures."""


class PaymentDeclinedError(PaymentError):
    """Permanent failure (e.g. card closed, refund window expired). Do not retry."""


class IdempotencyConflictError(PaymentError):
    """The idempotency key was reused with *different* parameters -- a caller bug."""


class TransientPaymentError(TransientError, PaymentError):
    """Timeout / 5xx from the processor. Safe to retry with the same idempotency key."""


class PaymentGateway(Protocol):
    def refund(self, *, order_id: str, amount_cents: int, currency: str, idempotency_key: str) -> PaymentReceipt: ...


def refund_idempotency_key(run_id: str, order_id: str) -> str:
    """One refund per (run, order). Stable across resumes, retries and replays."""
    return f"refund:{run_id}:{order_id}"


_DDL = """
CREATE TABLE IF NOT EXISTS refunds (
    idempotency_key TEXT PRIMARY KEY,
    payment_id      TEXT NOT NULL UNIQUE,
    order_id        TEXT NOT NULL,
    amount_cents    INTEGER NOT NULL CHECK (amount_cents > 0),
    currency        TEXT NOT NULL,
    request_hash    TEXT NOT NULL,
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
"""


class SqliteLedgerGateway:
    """A local stand-in for a payment processor that persists a refund ledger.

    It implements the processor-side semantics you rely on in production:
    same key + same request -> cached result (no new money movement);
    same key + different request -> ``IdempotencyConflictError``.
    """

    def __init__(self, path: str | Path, *, declined_orders: frozenset[str] = frozenset()) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._declined = declined_orders
        self._lock = threading.Lock()
        try:
            self._conn = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_DDL)
        except sqlite3.Error as exc:
            raise TransientPaymentError(f"payment ledger unavailable: {exc}") from exc

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def refund(self, *, order_id: str, amount_cents: int, currency: str, idempotency_key: str) -> PaymentReceipt:
        if amount_cents <= 0:
            raise PaymentDeclinedError(f"refund amount must be positive, got {amount_cents}")
        request_hash = hashlib.sha256(
            json.dumps([order_id, amount_cents, currency], separators=(",", ":")).encode()
        ).hexdigest()
        payment_id = "pay_" + hashlib.sha256(idempotency_key.encode()).hexdigest()[:16]
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                row = self._conn.execute(
                    "SELECT * FROM refunds WHERE idempotency_key = ?", (idempotency_key,)
                ).fetchone()
                if row is not None:
                    self._conn.execute("COMMIT")
                    if row["request_hash"] != request_hash:
                        raise IdempotencyConflictError(
                            f"key {idempotency_key!r} reused with different parameters "
                            f"(stored {row['order_id']}/{row['amount_cents']}, got {order_id}/{amount_cents})"
                        )
                    logger.info("idempotent replay key=%s payment=%s", idempotency_key, row["payment_id"])
                    return PaymentReceipt(
                        payment_id=row["payment_id"],
                        idempotency_key=idempotency_key,
                        order_id=row["order_id"],
                        amount_cents=row["amount_cents"],
                        currency=row["currency"],
                        status="succeeded",
                        replayed=True,
                    )
                if order_id in self._declined:
                    self._conn.execute("ROLLBACK")
                    raise PaymentDeclinedError(f"processor declined refund for {order_id}")
                self._conn.execute(
                    """INSERT INTO refunds (idempotency_key, payment_id, order_id, amount_cents, currency, request_hash)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (idempotency_key, payment_id, order_id, amount_cents, currency, request_hash),
                )
                self._conn.execute("COMMIT")
            except sqlite3.Error as exc:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise TransientPaymentError(f"ledger write failed: {exc}") from exc
        logger.info("refund issued key=%s payment=%s amount=%d", idempotency_key, payment_id, amount_cents)
        return PaymentReceipt(
            payment_id=payment_id,
            idempotency_key=idempotency_key,
            order_id=order_id,
            amount_cents=amount_cents,
            currency=currency,
            status="succeeded",
        )

    def refund_count(self, order_id: str | None = None) -> int:
        """How many distinct refunds actually moved money (test/audit helper)."""
        with self._lock:
            if order_id is None:
                row = self._conn.execute("SELECT COUNT(*) AS n FROM refunds").fetchone()
            else:
                row = self._conn.execute("SELECT COUNT(*) AS n FROM refunds WHERE order_id = ?", (order_id,)).fetchone()
        return int(row["n"])

    def total_refunded(self, order_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(amount_cents), 0) AS s FROM refunds WHERE order_id = ?", (order_id,)
            ).fetchone()
        return int(row["s"])
