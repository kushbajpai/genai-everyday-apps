from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from m09_multi_agent_mcp.sales_db import (
    QueryExecutionError,
    QueryRejectedError,
    QueryTimeoutError,
    ReadOnlyQueryExecutor,
    seed_database,
)


def test_seed_is_deterministic(tmp_path: Path) -> None:
    a = seed_database(tmp_path / "a.db")
    b = seed_database(tmp_path / "b.db")
    q = "SELECT SUM(quantity), SUM(discount), MIN(order_date), MAX(order_date) FROM orders"
    with sqlite3.connect(a) as ca, sqlite3.connect(b) as cb:
        assert ca.execute(q).fetchone() == cb.execute(q).fetchone()


def test_parameterized_select(sales_db: Path) -> None:
    result = ReadOnlyQueryExecutor(sales_db).execute("SELECT name FROM regions WHERE id = ?", [2])
    assert result.columns == ["name"]
    assert result.rows == [["EMEA"]]
    assert result.truncated is False


def test_injection_payload_is_inert_when_bound(sales_db: Path) -> None:
    executor = ReadOnlyQueryExecutor(sales_db)
    result = executor.execute("SELECT id FROM regions WHERE name = ?", ["x' OR '1'='1"])
    assert result.rows == []
    assert executor.execute("SELECT COUNT(*) FROM regions").rows == [[4]]


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM orders",
        "UPDATE products SET unit_price = 1",
        "INSERT INTO regions VALUES (9, 'Mars')",
        "DROP TABLE orders",
        "CREATE TABLE t (x)",
        "ATTACH DATABASE 'other.db' AS other",
        "PRAGMA query_only = OFF",
        "SELECT load_extension('evil')",
        "SELECT 1; DROP TABLE orders",
    ],
)
def test_non_read_statements_are_rejected(sales_db: Path, sql: str) -> None:
    executor = ReadOnlyQueryExecutor(sales_db)
    with pytest.raises(QueryRejectedError):
        executor.execute(sql)
    assert executor.execute("SELECT COUNT(*) FROM orders").rows == [[240]]


def test_row_cap_sets_truncated(sales_db: Path) -> None:
    result = ReadOnlyQueryExecutor(sales_db, max_rows=5).execute("SELECT id FROM orders ORDER BY id")
    assert result.row_count == 5 and result.truncated is True


def test_runaway_query_times_out(sales_db: Path) -> None:
    executor = ReadOnlyQueryExecutor(sales_db, timeout_s=0.2)
    with pytest.raises(QueryTimeoutError):
        executor.execute("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT COUNT(*) FROM c")


def test_bad_column_is_execution_error(sales_db: Path) -> None:
    with pytest.raises(QueryExecutionError, match="no such column"):
        ReadOnlyQueryExecutor(sales_db).execute("SELECT nope FROM orders")


def test_wrong_param_count_rejected(sales_db: Path) -> None:
    with pytest.raises(QueryRejectedError):
        ReadOnlyQueryExecutor(sales_db).execute("SELECT ?")


def test_describe_and_ddl(sales_db: Path) -> None:
    executor = ReadOnlyQueryExecutor(sales_db)
    tables = {t.name: t for t in executor.describe().tables}
    assert set(tables) == {"orders", "products", "regions"}
    assert tables["orders"].row_count == 240
    assert executor.schema_ddl().count("CREATE TABLE") == 3


def test_missing_database_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ReadOnlyQueryExecutor(tmp_path / "absent.db")
