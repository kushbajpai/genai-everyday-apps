"""Deterministic generator for a realistic technical error-log corpus.

The corpus is synthetic but modelled on real production logs: database
errors with vendor codes (``ORA-00942``, ``SQLSTATE 40P01``), kernel/container
memory kills (``OOMKilled``, exit code 137), POSIX errno names
(``ECONNREFUSED``, ``ENOSPC``), HTTP status families, TLS/x509 failures, Kafka
broker errors and payment declines carrying unique transaction IDs.

It deliberately contains the three failure modes the lesson discusses:

* acronyms / vendor codes that a neural tokenizer fragments,
* unique identifiers (``TXN-48213-QZ``) that only exact matching finds,
* healthy INFO lines that *negate* an error ("no timeout observed").

Generation is seeded, so the lab's expected output is reproducible.
"""

from __future__ import annotations

import json
import logging
import random
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from .hybrid import Document

logger = logging.getLogger(__name__)


class LogRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    timestamp: str
    service: str
    host: str
    level: str
    message: str

    def to_document(self) -> Document:
        return Document(
            id=self.id,
            text=f"{self.level} {self.service} {self.message}",
            metadata={"timestamp": self.timestamp, "host": self.host, "service": self.service},
        )


SERVICES = [
    "checkout-api", "payments-svc", "inventory-svc", "auth-gateway", "search-api", "order-worker", "billing-cron",
]  # fmt: skip
DB_HOSTS = ["db-primary", "db-replica-1", "db-replica-2", "orders-db", "ledger-db"]
TABLES = ["orders", "invoices", "customers", "ledger_entries", "inventory_items", "sessions"]
_ID_ALPHABET = "ABCDEFGHJKMNPRSTUVWXYZ"  # no I/L/O/Q: ambiguous in logs
TOPICS = ["orders.created", "payments.settled", "inventory.reserved", "audit.events"]

# (level, template) pairs. Slots: {db} {table} {ip} {port} {ms} {pct} {topic} {n} {txn} {pod} {cert} {user}
TEMPLATES: list[tuple[str, str]] = [
    ("ERROR", "psycopg.OperationalError: connection to server at {ip}, port 5432 failed: Connection refused ({db})"),
    ("ERROR", "connect ECONNREFUSED {ip}:{port} while calling {db} pool"),
    ("ERROR", "FATAL: sorry, too many clients already; {db} max_connections reached"),
    ("ERROR", "ERROR: deadlock detected SQLSTATE 40P01 on table {table}; transaction rolled back"),
    ("ERROR", "ORA-00942: table or view does not exist ({table}) in {db}"),
    ("ERROR", "ORA-12541: TNS:no listener at {ip}:1521"),
    ("WARN", "slow query on {db}: SELECT * FROM {table} took {ms} ms (threshold 500 ms)"),
    ("ERROR", "java.lang.OutOfMemoryError: Java heap space in {pod}"),
    ("ERROR", "container {pod} OOMKilled: exit code 137, memory limit 512Mi exceeded"),
    ("WARN", "memory usage at {pct}% of limit for {pod}; GC pause {ms} ms"),
    ("ERROR", "upstream timed out (110: Connection timed out) while reading response header from {ip}:{port}"),
    ("ERROR", "request to {db} failed: ETIMEDOUT after {ms} ms"),
    ("ERROR", "getaddrinfo ENOTFOUND {db}.internal: DNS lookup NXDOMAIN"),
    ("ERROR", "TLS handshake failed: x509: certificate has expired or is not yet valid ({cert})"),
    ("ERROR", "HTTP 503 Service Unavailable from {db} proxy; circuit breaker OPEN"),
    ("WARN", "HTTP 429 Too Many Requests: rate limit exceeded for client {user}"),
    ("ERROR", "HTTP 502 Bad Gateway: upstream {ip}:{port} closed connection prematurely"),
    ("WARN", "JWT validation failed: token expired for user {user}"),
    ("ERROR", "401 Unauthorized: invalid API key presented by {user}"),
    ("ERROR", "permission denied for relation {table} (role {user})"),
    ("ERROR", "Kafka producer error LEADER_NOT_AVAILABLE for topic {topic}"),
    ("WARN", "consumer group lag {n} messages on topic {topic}; rebalance in progress"),
    ("ERROR", "write failed: No space left on device (ENOSPC) on /var/lib/{db}"),
    ("ERROR", "payment declined: card_declined insufficient_funds txn_id={txn}"),
    ("ERROR", "payment gateway timeout after {ms} ms txn_id={txn}; will retry"),
    ("INFO", "health check passed for {db}: latency {ms} ms, no timeout observed"),
    ("INFO", "retry succeeded for {db}: connection established on attempt 2"),
    ("INFO", "certificate {cert} renewed; valid for 90 days"),
]

#: Hand-written records the lab queries are designed around.
ANCHORS: list[tuple[str, str, str]] = [
    ("ERROR", "payments-svc", "payment declined: do_not_honor txn_id=TXN-48213-QZ amount=1499.00 EUR"),
    ("ERROR", "payments-svc", "chargeback dispute opened for txn_id=TXN-48213-QX (similar id, different txn)"),
    ("INFO", "checkout-api", "database connection pool healthy: zero refused connections, no timeout in last hour"),
    ("ERROR", "checkout-api", "database connection refused by db-primary; pool exhausted, requests failing"),
    ("ERROR", "order-worker", "kernel oom-killer terminated order-worker (out of memory, RSS 2.1Gi)"),
]


def _fill(template: str, rng: random.Random) -> str:
    return template.format(
        db=rng.choice(DB_HOSTS),
        table=rng.choice(TABLES),
        ip=f"10.{rng.randint(0, 3)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}",
        port=rng.choice([5432, 6379, 8080, 9092, 443]),
        ms=rng.randint(501, 30000),
        pct=rng.randint(80, 99),
        topic=rng.choice(TOPICS),
        n=rng.randint(1_000, 900_000),
        txn=f"TXN-{rng.randint(10000, 99999)}-{rng.choice(_ID_ALPHABET)}{rng.choice(_ID_ALPHABET)}",
        pod=f"{rng.choice(SERVICES)}-{rng.randint(1000, 9999):x}",
        cert=f"*.{rng.choice(['shop', 'api', 'internal'])}.example.com",
        user=f"svc-{rng.choice(['mobile', 'web', 'partner', 'batch'])}-{rng.randint(1, 99):02d}",
    )


def generate_error_logs(n: int = 400, seed: int = 7, *, include_anchors: bool = True) -> list[LogRecord]:
    """Return ``n`` log records (anchors included in the count when enabled)."""
    if n < 0:
        raise ValueError("n must be >= 0")
    rng = random.Random(seed)
    start = datetime(2026, 3, 14, 2, 0, 0, tzinfo=UTC)
    rows: list[tuple[str, str, str]] = []
    anchors = ANCHORS if include_anchors else []
    for _ in range(max(0, n - len(anchors))):
        level, template = rng.choice(TEMPLATES)
        rows.append((level, rng.choice(SERVICES), _fill(template, rng)))
    # Insert anchors at fixed, spread-out positions so they are not all at the end.
    for j, anchor in enumerate(anchors[:n]):
        rows.insert(min(len(rows), (j + 1) * max(1, len(rows) // (len(anchors) + 1))), anchor)
    records: list[LogRecord] = []
    ts = start
    for i, (level, service, message) in enumerate(rows, start=1):
        ts += timedelta(seconds=rng.randint(1, 90))
        records.append(
            LogRecord(
                id=f"LOG-{i:05d}",
                timestamp=ts.isoformat().replace("+00:00", "Z"),
                service=service,
                host=f"ip-10-0-{rng.randint(0, 9)}-{rng.randint(1, 254)}",
                level=level,
                message=message,
            )
        )
    return records


def write_jsonl(records: list[LogRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(r.model_dump_json() + "\n")
    logger.info("wrote %d records to %s", len(records), path)


def iter_jsonl(path: Path) -> Iterator[LogRecord]:
    """Stream records, reporting the line number of any malformed row."""
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                yield LogRecord.model_validate(json.loads(line))
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"{path}:{lineno}: invalid log record: {exc}") from exc


def load_documents(path: Path) -> list[Document]:
    return [r.to_document() for r in iter_jsonl(path)]
