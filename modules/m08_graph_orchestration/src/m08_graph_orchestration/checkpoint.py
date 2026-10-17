"""Checkpoint model and checkpointer backends (in-memory and SQLite).

A checkpoint is an immutable snapshot written after every step of a run:

    (thread_id, seq) -> values, next_node, status, parent pointer

Checkpoints form a tree per thread: normally a single chain, but a time-travel
replay forks a new branch from an older checkpoint. The *head* of a thread is
always the checkpoint with the highest ``seq`` -- that is what ``resume`` and
``get_state`` read.

Writes are guarded by optimistic concurrency: ``put(cp, expected_head=...)``
fails with :class:`ConcurrentUpdateError` if someone else advanced the thread
since we read it. That is what stops two approvers from resuming the same
paused run twice.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, Self, runtime_checkable

from .errors import CheckpointError, ConcurrentUpdateError

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1


class RunStatus(StrEnum):
    """Status of the run *as of* a checkpoint. The head's status is the run's status."""

    PENDING = "pending"  # more nodes to execute
    INTERRUPTED = "interrupted"  # halted at a gate, waiting for an external decision
    COMPLETED = "completed"  # reached END
    FAILED = "failed"  # a node raised; next_node is the node to retry


class CheckpointSource(StrEnum):
    """Why a checkpoint was written -- makes the history self-explanatory."""

    INPUT = "input"  # initial state from invoke()
    LOOP = "loop"  # a node finished
    INTERRUPT = "interrupt"  # the engine halted before/inside a node
    UPDATE = "update"  # external state edit (human decision, correction)
    FORK = "fork"  # time-travel replay branched from an older checkpoint
    ERROR = "error"  # a node failed


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def make_checkpoint_id(thread_id: str, seq: int) -> str:
    """Deterministic, human-readable id: ``<thread>:<seq>`` (e.g. ``run-42:0003``)."""
    return f"{thread_id}:{seq:04d}"


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """Immutable snapshot of a run after one step."""

    thread_id: str
    seq: int
    parent_id: str | None
    step: int
    values: dict[str, Any]
    next_node: str | None
    status: RunStatus
    source: CheckpointSource
    node: str | None = None
    interrupt: dict[str, Any] | None = None
    error: str | None = None
    created_at: str = field(default_factory=utc_now)

    @property
    def checkpoint_id(self) -> str:
        return make_checkpoint_id(self.thread_id, self.seq)


@runtime_checkable
class Checkpointer(Protocol):
    """Storage contract. Implementations must be safe across processes if they persist."""

    def put(self, checkpoint: Checkpoint, *, expected_head: str | None) -> None:
        """Append ``checkpoint``; fail if the thread head is not ``expected_head``."""
        ...

    def get(self, thread_id: str, checkpoint_id: str | None = None) -> Checkpoint | None:
        """Return a specific checkpoint, or the thread head when ``checkpoint_id`` is None."""
        ...

    def list(self, thread_id: str, *, limit: int | None = None) -> list[Checkpoint]:
        """Return the thread's checkpoints, newest first."""
        ...

    def threads(self) -> list[str]:
        """Return all thread ids, most recently updated first."""
        ...


class InMemoryCheckpointer:
    """Process-local checkpointer for unit tests and notebooks. Not durable."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_thread: dict[str, list[Checkpoint]] = {}

    def put(self, checkpoint: Checkpoint, *, expected_head: str | None) -> None:
        with self._lock:
            chain = self._by_thread.setdefault(checkpoint.thread_id, [])
            head = chain[-1].checkpoint_id if chain else None
            if head != expected_head:
                raise ConcurrentUpdateError(
                    f"thread {checkpoint.thread_id!r} head is {head!r}, expected {expected_head!r}"
                )
            chain.append(checkpoint)

    def get(self, thread_id: str, checkpoint_id: str | None = None) -> Checkpoint | None:
        with self._lock:
            chain = self._by_thread.get(thread_id, [])
            if not chain:
                return None
            if checkpoint_id is None:
                return chain[-1]
            return next((cp for cp in chain if cp.checkpoint_id == checkpoint_id), None)

    def list(self, thread_id: str, *, limit: int | None = None) -> list[Checkpoint]:
        with self._lock:
            newest_first = list(reversed(self._by_thread.get(thread_id, [])))
        return newest_first[:limit] if limit is not None else newest_first

    def threads(self) -> list[str]:
        with self._lock:
            items = [(chain[-1].created_at, tid) for tid, chain in self._by_thread.items() if chain]
        return [tid for _, tid in sorted(items, reverse=True)]


_DDL = """
CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_id  TEXT PRIMARY KEY,
    thread_id      TEXT    NOT NULL,
    seq            INTEGER NOT NULL,
    parent_id      TEXT,
    step           INTEGER NOT NULL,
    status         TEXT    NOT NULL,
    source         TEXT    NOT NULL,
    node           TEXT,
    next_node      TEXT,
    values_json    TEXT    NOT NULL,
    interrupt_json TEXT,
    error          TEXT,
    created_at     TEXT    NOT NULL,
    schema_version INTEGER NOT NULL,
    UNIQUE (thread_id, seq)
);
CREATE INDEX IF NOT EXISTS ix_checkpoints_thread_seq ON checkpoints (thread_id, seq DESC);
"""


class SqliteCheckpointer:
    """Durable checkpointer backed by a single SQLite file.

    * WAL journal mode so readers (dashboards, ``status`` CLI) never block the writer.
    * ``BEGIN IMMEDIATE`` around the head check + insert, so the optimistic
      concurrency check is atomic *across processes*, not just threads.
    * ``UNIQUE(thread_id, seq)`` as a second line of defence.
    """

    def __init__(self, path: str | Path, *, timeout_s: float = 30.0) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        try:
            self._conn = sqlite3.connect(
                self.path, timeout=timeout_s, isolation_level=None, check_same_thread=False
            )
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_DDL)
        except sqlite3.Error as exc:
            raise CheckpointError(f"cannot open checkpoint database {self.path!r}: {exc}") from exc

    # -- lifecycle ---------------------------------------------------------- #
    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
            except sqlite3.Error as exc:
                raise CheckpointError(f"cannot start transaction: {exc}") from exc
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    # -- Checkpointer protocol --------------------------------------------- #
    def put(self, checkpoint: Checkpoint, *, expected_head: str | None) -> None:
        try:
            values_json = json.dumps(checkpoint.values, sort_keys=True, allow_nan=False)
            interrupt_json = json.dumps(checkpoint.interrupt) if checkpoint.interrupt is not None else None
        except (TypeError, ValueError) as exc:
            raise CheckpointError(f"checkpoint {checkpoint.checkpoint_id} is not serializable: {exc}") from exc
        try:
            with self._tx() as conn:
                row = conn.execute(
                    "SELECT checkpoint_id FROM checkpoints WHERE thread_id = ? ORDER BY seq DESC LIMIT 1",
                    (checkpoint.thread_id,),
                ).fetchone()
                head = row["checkpoint_id"] if row else None
                if head != expected_head:
                    raise ConcurrentUpdateError(
                        f"thread {checkpoint.thread_id!r} head is {head!r}, expected {expected_head!r}"
                    )
                conn.execute(
                    """INSERT INTO checkpoints (checkpoint_id, thread_id, seq, parent_id, step, status, source,
                           node, next_node, values_json, interrupt_json, error, created_at, schema_version)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        checkpoint.checkpoint_id,
                        checkpoint.thread_id,
                        checkpoint.seq,
                        checkpoint.parent_id,
                        checkpoint.step,
                        checkpoint.status.value,
                        checkpoint.source.value,
                        checkpoint.node,
                        checkpoint.next_node,
                        values_json,
                        interrupt_json,
                        checkpoint.error,
                        checkpoint.created_at,
                        SCHEMA_VERSION,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ConcurrentUpdateError(f"duplicate checkpoint {checkpoint.checkpoint_id}: {exc}") from exc
        except sqlite3.Error as exc:
            raise CheckpointError(f"failed to write checkpoint {checkpoint.checkpoint_id}: {exc}") from exc
        logger.debug("checkpoint written id=%s status=%s", checkpoint.checkpoint_id, checkpoint.status)

    def get(self, thread_id: str, checkpoint_id: str | None = None) -> Checkpoint | None:
        if checkpoint_id is None:
            sql, args = "SELECT * FROM checkpoints WHERE thread_id = ? ORDER BY seq DESC LIMIT 1", (thread_id,)
        else:
            sql, args = "SELECT * FROM checkpoints WHERE thread_id = ? AND checkpoint_id = ?", (thread_id, checkpoint_id)
        row = self._query(sql, args, one=True)
        return self._row_to_checkpoint(row) if row else None

    def list(self, thread_id: str, *, limit: int | None = None) -> list[Checkpoint]:
        sql = "SELECT * FROM checkpoints WHERE thread_id = ? ORDER BY seq DESC"
        args: tuple[Any, ...] = (thread_id,)
        if limit is not None:
            sql += " LIMIT ?"
            args = (thread_id, limit)
        return [self._row_to_checkpoint(r) for r in self._query(sql, args)]

    def threads(self) -> list[str]:
        rows = self._query(
            "SELECT thread_id, MAX(created_at) AS last FROM checkpoints GROUP BY thread_id ORDER BY last DESC", ()
        )
        return [r["thread_id"] for r in rows]

    # -- helpers ------------------------------------------------------------ #
    def _query(self, sql: str, args: tuple[Any, ...], *, one: bool = False) -> Any:
        try:
            with self._lock:
                cur = self._conn.execute(sql, args)
                return cur.fetchone() if one else cur.fetchall()
        except sqlite3.Error as exc:
            raise CheckpointError(f"checkpoint query failed: {exc}") from exc

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> Checkpoint:
        if row["schema_version"] != SCHEMA_VERSION:
            raise CheckpointError(
                f"checkpoint {row['checkpoint_id']} has schema_version {row['schema_version']}, "
                f"engine supports {SCHEMA_VERSION}; run a checkpoint migration first"
            )
        return Checkpoint(
            thread_id=row["thread_id"],
            seq=row["seq"],
            parent_id=row["parent_id"],
            step=row["step"],
            values=json.loads(row["values_json"]),
            next_node=row["next_node"],
            status=RunStatus(row["status"]),
            source=CheckpointSource(row["source"]),
            node=row["node"],
            interrupt=json.loads(row["interrupt_json"]) if row["interrupt_json"] else None,
            error=row["error"],
            created_at=row["created_at"],
        )
