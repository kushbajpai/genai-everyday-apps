"""Seeded SQLite sales warehouse plus a hardened, read-only query executor.

The executor is the single choke point every SQL-writing agent (and the MCP
``query_database`` tool) goes through.  Defence in depth, outermost first:

1. the database file is opened with ``mode=ro`` (the OS-level handle cannot write);
2. ``PRAGMA query_only = ON`` (SQLite refuses any write even on a rw handle);
3. an authorizer callback that allows only SELECT/READ/FUNCTION/RECURSIVE actions;
4. ``sqlite3`` itself rejects multi-statement strings (``execute`` runs one statement);
5. values travel as bound parameters, never via string formatting;
6. a progress handler enforces a wall-clock budget and ``fetchmany`` caps row count.
"""

from __future__ import annotations

import logging
import random
import sqlite3
import time
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

SqlParam = str | int | float | None

REGIONS: tuple[tuple[int, str], ...] = ((1, "North America"), (2, "EMEA"), (3, "APAC"), (4, "LATAM"))
PRODUCTS: tuple[tuple[int, str, str, float], ...] = (
    (1, "Edge Gateway", "hardware", 1200.0),
    (2, "Sensor Pack", "hardware", 240.0),
    (3, "Fleet Analytics", "software", 900.0),
    (4, "Anomaly Detector", "software", 650.0),
    (5, "Support Plus", "services", 400.0),
)

SCHEMA_SQL = """
CREATE TABLE regions  (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL,
                       unit_price REAL NOT NULL CHECK (unit_price > 0));
CREATE TABLE orders   (id INTEGER PRIMARY KEY, order_date TEXT NOT NULL,
                       region_id INTEGER NOT NULL REFERENCES regions(id),
                       product_id INTEGER NOT NULL REFERENCES products(id),
                       quantity INTEGER NOT NULL CHECK (quantity > 0),
                       discount REAL NOT NULL DEFAULT 0 CHECK (discount BETWEEN 0 AND 0.5));
CREATE INDEX idx_orders_date ON orders(order_date);
"""


class QueryError(Exception):
    """Base class for query failures that are safe to show to a model."""


class QueryRejectedError(QueryError):
    """The statement was refused before or during authorization (not read-only, malformed)."""


class QueryTimeoutError(QueryError):
    """The statement exceeded its wall-clock budget and was interrupted."""


class QueryExecutionError(QueryError):
    """SQLite reported an error while executing an authorized statement (bad column, etc.)."""


class ColumnInfo(BaseModel):
    name: str
    type: str
    nullable: bool
    primary_key: bool


class TableInfo(BaseModel):
    name: str
    columns: list[ColumnInfo]
    row_count: int


class DatabaseSchema(BaseModel):
    tables: list[TableInfo]


class QueryResult(BaseModel):
    columns: list[str]
    rows: list[list[SqlParam]]
    row_count: int = Field(description="Rows returned (after the max_rows cap).")
    truncated: bool = Field(description="True when more rows existed than max_rows.")
    elapsed_ms: float


def seed_database(path: Path, *, seed: int = 7, orders: int = 240) -> Path:
    """Create (or recreate) the demo warehouse at ``path`` deterministically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    rng = random.Random(seed)
    start = date(2025, 1, 1)
    rows: list[tuple[int, str, int, int, int, float]] = []
    for order_id in range(1, orders + 1):
        day = start + timedelta(days=rng.randrange(0, 365))
        region_id = rng.choices([1, 2, 3, 4], weights=[40, 30, 20, 10])[0]
        product_id = rng.randint(1, len(PRODUCTS))
        quantity = rng.randint(1, 12)
        discount = rng.choice([0.0, 0.0, 0.05, 0.1, 0.15])
        rows.append((order_id, day.isoformat(), region_id, product_id, quantity, discount))
    with sqlite3.connect(path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.executemany("INSERT INTO regions VALUES (?, ?)", REGIONS)
        conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", PRODUCTS)
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", rows)
    conn.close()
    logger.info("seeded %s with %d orders", path, orders)
    return path


_ALLOWED_ACTIONS = frozenset(
    {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
)
_DENIED_FUNCTIONS = frozenset({"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"})


class ReadOnlyQueryExecutor:
    """Executes a single parameterized SELECT against a SQLite file, read-only."""

    def __init__(self, db_path: Path, *, max_rows: int = 200, timeout_s: float = 2.0) -> None:
        self._db_path = Path(db_path).resolve()
        if not self._db_path.is_file():
            raise FileNotFoundError(f"database not found: {self._db_path}")
        if max_rows < 1:
            raise ValueError("max_rows must be >= 1")
        self._max_rows = max_rows
        self._timeout_s = timeout_s

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"{self._db_path.as_uri()}?mode=ro", uri=True, timeout=self._timeout_s)
        conn.execute("PRAGMA query_only = ON")
        conn.set_authorizer(self._authorize)
        return conn

    @staticmethod
    def _authorize(action: int, arg1: str | None, arg2: str | None, _db: str | None, _trigger: str | None) -> int:
        if action not in _ALLOWED_ACTIONS:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in _DENIED_FUNCTIONS:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def execute(self, sql: str, params: Sequence[SqlParam] = ()) -> QueryResult:
        statement = sql.strip().rstrip(";").strip()
        if not statement:
            raise QueryRejectedError("empty SQL statement")
        if len(statement) > 10_000:
            raise QueryRejectedError("SQL statement exceeds 10,000 characters")
        conn = self._connect()
        deadline = time.monotonic() + self._timeout_s
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 5_000)
        started = time.perf_counter()
        try:
            cursor = conn.execute(statement, tuple(params))
            if cursor.description is None:
                raise QueryRejectedError("statement returned no result set; only SELECT queries are allowed")
            columns = [col[0] for col in cursor.description]
            fetched = cursor.fetchmany(self._max_rows + 1)
        except sqlite3.ProgrammingError as exc:
            # Subclass of DatabaseError, so it must be caught first. Raised for
            # "You can only execute one statement at a time." and parameter-count mismatches.
            raise QueryRejectedError(str(exc)) from exc
        except sqlite3.DatabaseError as exc:
            message = str(exc)
            if "interrupted" in message:
                raise QueryTimeoutError(f"query exceeded {self._timeout_s:.1f}s budget") from exc
            if "not authorized" in message or "prohibited" in message or "readonly" in message:
                raise QueryRejectedError(f"only read-only SELECT statements are allowed ({message})") from exc
            raise QueryExecutionError(message) from exc
        finally:
            conn.close()
        truncated = len(fetched) > self._max_rows
        rows = [list(row) for row in fetched[: self._max_rows]]
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        logger.debug("query ok rows=%d truncated=%s elapsed_ms=%.1f", len(rows), truncated, elapsed_ms)
        return QueryResult(columns=columns, rows=rows, row_count=len(rows), truncated=truncated, elapsed_ms=elapsed_ms)

    def describe(self) -> DatabaseSchema:
        """Introspect tables and columns (bypasses the authorizer via a separate ro handle)."""
        conn = sqlite3.connect(f"{self._db_path.as_uri()}?mode=ro", uri=True, timeout=self._timeout_s)
        try:
            names = [
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                )
            ]
            tables: list[TableInfo] = []
            for name in names:
                cols = [
                    ColumnInfo(name=c[1], type=c[2], nullable=not c[3], primary_key=bool(c[5]))
                    for c in conn.execute(f'PRAGMA table_info("{name}")')
                ]
                (count,) = conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()
                tables.append(TableInfo(name=name, columns=cols, row_count=int(count)))
            return DatabaseSchema(tables=tables)
        finally:
            conn.close()

    def schema_ddl(self) -> str:
        """Compact ``CREATE TABLE`` text for prompts."""
        conn = sqlite3.connect(f"{self._db_path.as_uri()}?mode=ro", uri=True)
        try:
            ddl = [r[0] for r in conn.execute("SELECT sql FROM sqlite_master WHERE type='table' ORDER BY name")]
        finally:
            conn.close()
        return "\n".join(" ".join(stmt.split()) + ";" for stmt in ddl if stmt)
