"""Order repository: the 'database lookup' tool of the refund graph.

The graph depends on the :class:`OrderRepository` protocol; the shipped
implementation is SQLite so the labs and tests can share state across
processes without any infrastructure.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol, Self

from .models import Order

logger = logging.getLogger(__name__)


class RepositoryError(Exception):
    """The order store is unavailable or returned corrupt data."""


class OrderRepository(Protocol):
    def get_order(self, order_id: str) -> Order | None: ...

    def list_orders(self, customer_id: str, *, limit: int = 20) -> list[Order]: ...

    def record_refund(self, *, order_id: str, payment_id: str, amount_cents: int) -> bool:
        """Apply a refund to the order. Idempotent per ``payment_id``; returns False if already applied."""
        ...


_DDL = """
CREATE TABLE IF NOT EXISTS orders (
    order_id       TEXT PRIMARY KEY,
    customer_id    TEXT NOT NULL,
    total_cents    INTEGER NOT NULL CHECK (total_cents >= 0),
    refunded_cents INTEGER NOT NULL DEFAULT 0 CHECK (refunded_cents >= 0),
    currency       TEXT NOT NULL DEFAULT 'USD',
    status         TEXT NOT NULL,
    placed_at      TEXT NOT NULL,
    CHECK (refunded_cents <= total_cents)
);
CREATE INDEX IF NOT EXISTS ix_orders_customer ON orders (customer_id, placed_at DESC);
CREATE TABLE IF NOT EXISTS applied_refunds (
    payment_id   TEXT PRIMARY KEY,
    order_id     TEXT NOT NULL REFERENCES orders (order_id),
    amount_cents INTEGER NOT NULL
);
"""

DEMO_ORDERS: tuple[Order, ...] = (
    Order(order_id="ORD-1001", customer_id="cust-ada", total_cents=2_499, status="delivered", placed_at="2026-09-02"),
    Order(order_id="ORD-1002", customer_id="cust-ada", total_cents=18_900, status="delivered", placed_at="2026-09-20"),
    Order(order_id="ORD-1003", customer_id="cust-ada", total_cents=5_000, status="delivered", placed_at="2026-10-01"),
    Order(order_id="ORD-2001", customer_id="cust-grace", total_cents=7_450, status="shipped", placed_at="2026-10-10"),
    Order(order_id="ORD-2002", customer_id="cust-grace", total_cents=3_000, status="cancelled", placed_at="2026-10-11"),
)


class SqliteOrderRepository:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        try:
            self._conn = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(_DDL)
        except sqlite3.Error as exc:
            raise RepositoryError(f"cannot open order db {self.path!r}: {exc}") from exc

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def seed(self, orders: Iterable[Order] = DEMO_ORDERS) -> None:
        """Insert-or-replace demo orders (resets refunded amounts)."""
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                for o in orders:
                    self._conn.execute(
                        """INSERT OR REPLACE INTO orders
                           (order_id, customer_id, total_cents, refunded_cents, currency, status, placed_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (o.order_id, o.customer_id, o.total_cents, o.refunded_cents, o.currency, o.status, o.placed_at),
                    )
                self._conn.execute("COMMIT")
            except sqlite3.Error as exc:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise RepositoryError(f"seeding failed: {exc}") from exc

    def get_order(self, order_id: str) -> Order | None:
        row = self._one("SELECT * FROM orders WHERE order_id = ?", (order_id,))
        return Order(**dict(row)) if row else None

    def list_orders(self, customer_id: str, *, limit: int = 20) -> list[Order]:
        with self._lock:
            try:
                rows = self._conn.execute(
                    "SELECT * FROM orders WHERE customer_id = ? ORDER BY placed_at DESC LIMIT ?", (customer_id, limit)
                ).fetchall()
            except sqlite3.Error as exc:
                raise RepositoryError(f"list_orders failed: {exc}") from exc
        return [Order(**dict(r)) for r in rows]

    def record_refund(self, *, order_id: str, payment_id: str, amount_cents: int) -> bool:
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                cur = self._conn.execute(
                    "INSERT OR IGNORE INTO applied_refunds (payment_id, order_id, amount_cents) VALUES (?, ?, ?)",
                    (payment_id, order_id, amount_cents),
                )
                applied = cur.rowcount == 1
                if applied:
                    self._conn.execute(
                        "UPDATE orders SET refunded_cents = refunded_cents + ? WHERE order_id = ?",
                        (amount_cents, order_id),
                    )
                self._conn.execute("COMMIT")
            except sqlite3.Error as exc:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise RepositoryError(f"record_refund failed: {exc}") from exc
        if not applied:
            logger.info("refund %s already applied to %s; skipping", payment_id, order_id)
        return applied

    def _one(self, sql: str, args: tuple[object, ...]) -> sqlite3.Row | None:
        with self._lock:
            try:
                return self._conn.execute(sql, args).fetchone()
            except sqlite3.Error as exc:
                raise RepositoryError(f"query failed: {exc}") from exc
