"""Thread-safe SQLite persistence for agent memory.

Concurrency model
-----------------
* One ``sqlite3.Connection`` per thread (``threading.local``). Connections
  are never shared across threads, which is the only safe way to use the
  stdlib driver without serializing every read.
* WAL journal mode: readers never block the writer and the writer never
  blocks readers; each read sees a consistent snapshot.
* Writes take an in-process ``RLock`` *and* ``BEGIN IMMEDIATE``. SQLite
  allows one writer per database file anyway; the lock turns would-be
  ``SQLITE_BUSY`` spinning into a cheap queue inside this process, while
  ``busy_timeout`` covers writers in *other* processes.
* Every write is a single explicit transaction: either all rows of a turn
  (message + extracted facts) land, or none do.

Fault injection
---------------
``fault_hook`` is called with a checkpoint name at well-defined points
inside transactions (e.g. ``"turn.after_message"``). Tests install a hook
that raises to prove the rollback path leaves no partial state behind.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from .errors import ConcurrentCompactionError, StoreError
from .models import (
    Cardinality,
    ChatMessage,
    ExecutionNode,
    Fact,
    FactCandidate,
    NodeStatus,
    Role,
    Summary,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
FaultHook = Callable[[str], None]
Retention = Literal["archive", "delete"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_sessions_user ON sessions(user_id, updated_at);

CREATE TABLE IF NOT EXISTS summaries (
    id                        INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id                TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    level                     INTEGER NOT NULL CHECK (level >= 0),
    content                   TEXT NOT NULL,
    tokens                    INTEGER NOT NULL CHECK (tokens >= 0),
    covers_through_message_id INTEGER NOT NULL,
    created_at                REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_summaries_session ON summaries(session_id, id);

CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    role        TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system', 'tool')),
    content     TEXT NOT NULL,
    tokens      INTEGER NOT NULL CHECK (tokens >= 0),
    created_at  REAL NOT NULL,
    archived_by INTEGER REFERENCES summaries(id) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS ix_messages_live ON messages(session_id, archived_by, id);

CREATE TABLE IF NOT EXISTS facts (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id           TEXT NOT NULL,
    subject           TEXT NOT NULL,
    predicate         TEXT NOT NULL,
    object            TEXT NOT NULL,
    object_norm       TEXT NOT NULL,
    cardinality       TEXT NOT NULL CHECK (cardinality IN ('one', 'many')),
    confidence        REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    source_session    TEXT,
    source_message_id INTEGER,
    embedder_id       TEXT,
    embedding         BLOB,
    created_at        REAL NOT NULL,
    updated_at        REAL NOT NULL,
    UNIQUE (user_id, subject, predicate, object_norm)
);
CREATE INDEX IF NOT EXISTS ix_facts_key ON facts(user_id, subject, predicate);

CREATE TABLE IF NOT EXISTS fact_history (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id        TEXT NOT NULL,
    subject        TEXT NOT NULL,
    predicate      TEXT NOT NULL,
    old_object     TEXT NOT NULL,
    new_object     TEXT NOT NULL,
    source_session TEXT,
    changed_at     REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS execution_nodes (
    session_id TEXT NOT NULL,
    node_id    TEXT NOT NULL,
    parent_id  TEXT,
    kind       TEXT NOT NULL,
    status     TEXT NOT NULL,
    payload    TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (session_id, node_id)
);
CREATE INDEX IF NOT EXISTS ix_nodes_parent ON execution_nodes(session_id, parent_id);
"""


@dataclass(frozen=True, slots=True)
class FactWriteResult:
    """Outcome of a fact upsert, used to update the in-memory vector index *after* commit."""

    written: list[tuple[Fact, np.ndarray | None]] = field(default_factory=list)
    removed_ids: list[int] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class TurnResult:
    message: ChatMessage
    facts: FactWriteResult


@dataclass(frozen=True, slots=True)
class StoredFactRow:
    fact: Fact
    embedder_id: str | None
    embedding: bytes | None


def _row_to_fact(row: sqlite3.Row) -> Fact:
    return Fact(
        id=row["id"],
        user_id=row["user_id"],
        subject=row["subject"],
        predicate=row["predicate"],
        object=row["object"],
        cardinality=Cardinality(row["cardinality"]),
        confidence=row["confidence"],
        source_session=row["source_session"],
        source_message_id=row["source_message_id"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_message(row: sqlite3.Row) -> ChatMessage:
    return ChatMessage(
        id=row["id"],
        session_id=row["session_id"],
        role=row["role"],
        content=row["content"],
        tokens=row["tokens"],
        created_at=row["created_at"],
    )


def _row_to_summary(row: sqlite3.Row) -> Summary:
    return Summary(
        id=row["id"],
        session_id=row["session_id"],
        level=row["level"],
        content=row["content"],
        tokens=row["tokens"],
        covers_through_message_id=row["covers_through_message_id"],
        created_at=row["created_at"],
    )


class SQLiteMemoryStore:
    """Durable, thread-safe storage for messages, summaries, facts and execution trees."""

    def __init__(
        self,
        path: str | Path,
        *,
        busy_timeout_ms: int = 5_000,
        fault_hook: FaultHook | None = None,
    ) -> None:
        path_str = str(path)
        if path_str == ":memory:" or path_str.startswith("file::memory:"):
            # Each per-thread connection would get its own private in-memory DB.
            raise ValueError("SQLiteMemoryStore needs a file path; use a tmp file for tests")
        self._path = path_str
        self._busy_timeout_ms = busy_timeout_ms
        self._local = threading.local()
        self._write_lock = threading.RLock()
        self._connections: list[sqlite3.Connection] = []
        self._connections_lock = threading.Lock()
        self._closed = False
        self.fault_hook = fault_hook
        try:
            self._init_schema()
        except BaseException:
            self.close()  # do not leak the connection opened for the failed migration
            raise

    # ------------------------------------------------------------------ #
    # connection & transaction plumbing
    # ------------------------------------------------------------------ #

    @property
    def path(self) -> str:
        return self._path

    def _connect(self) -> sqlite3.Connection:
        if self._closed:
            raise StoreError("store is closed")
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is not None:
            return conn
        try:
            conn = sqlite3.connect(
                self._path,
                timeout=self._busy_timeout_ms / 1000,
                isolation_level=None,  # we issue BEGIN/COMMIT explicitly
                check_same_thread=False,  # only so close() can run from another thread
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")  # durable across app crashes in WAL mode
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute(f"PRAGMA busy_timeout={int(self._busy_timeout_ms)}")
        except sqlite3.Error as exc:
            raise StoreError(f"cannot open {self._path}: {exc}") from exc
        self._local.conn = conn
        self._local.in_txn = False
        with self._connections_lock:
            self._connections.append(conn)
        return conn

    def _fire(self, checkpoint: str) -> None:
        if self.fault_hook is not None:
            self.fault_hook(checkpoint)

    @contextmanager
    def transaction(self, name: str) -> Iterator[sqlite3.Connection]:
        """Run a write transaction; any exception rolls back everything.

        ``name`` prefixes the fault-injection checkpoints and log lines.
        Nested transactions on the same thread are a programming error and
        are rejected instead of silently committing early.
        """
        conn = self._connect()
        if getattr(self._local, "in_txn", False):
            raise StoreError(f"nested transaction '{name}' on the same thread")
        with self._write_lock:
            try:
                conn.execute("BEGIN IMMEDIATE")
            except sqlite3.Error as exc:
                raise StoreError(f"{name}: cannot begin transaction: {exc}") from exc
            self._local.in_txn = True
            try:
                yield conn
                self._fire(f"{name}.before_commit")
                conn.execute("COMMIT")
            except BaseException as exc:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    logger.exception("%s: ROLLBACK failed", name)
                logger.warning("%s: transaction rolled back: %s", name, exc)
                if isinstance(exc, sqlite3.Error):
                    raise StoreError(f"{name}: {exc}") from exc
                raise
            finally:
                self._local.in_txn = False

    @contextmanager
    def snapshot(self) -> Iterator[sqlite3.Connection]:
        """A read transaction: all statements inside see the same WAL snapshot."""
        conn = self._connect()
        if getattr(self._local, "in_txn", False):
            yield conn  # already inside a write txn on this thread: reuse it
            return
        try:
            conn.execute("BEGIN DEFERRED")
            self._local.in_txn = True
            yield conn
        except sqlite3.Error as exc:
            raise StoreError(f"read failed: {exc}") from exc
        finally:
            self._local.in_txn = False
            if conn.in_transaction:
                conn.execute("COMMIT")

    def _init_schema(self) -> None:
        with self.transaction("schema") as conn:
            for statement in filter(None, (s.strip() for s in _SCHEMA.split(";"))):
                conn.execute(statement)
            row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),)
                )
            elif int(row["value"]) > SCHEMA_VERSION:
                raise StoreError(
                    f"database schema v{row['value']} is newer than this code (v{SCHEMA_VERSION})"
                )

    def close(self) -> None:
        """Close every per-thread connection. Idempotent."""
        self._closed = True
        with self._connections_lock:
            for conn in self._connections:
                try:
                    conn.close()
                except sqlite3.Error:
                    logger.exception("error closing connection")
            self._connections.clear()

    def __enter__(self) -> SQLiteMemoryStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ #
    # sessions & messages
    # ------------------------------------------------------------------ #

    def _ensure_session(self, conn: sqlite3.Connection, session_id: str, user_id: str) -> None:
        now = time.time()
        conn.execute(
            "INSERT INTO sessions(session_id, user_id, created_at, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(session_id) DO UPDATE SET updated_at = excluded.updated_at",
            (session_id, user_id, now, now),
        )
        owner = conn.execute("SELECT user_id FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        if owner["user_id"] != user_id:
            raise StoreError(f"session {session_id!r} belongs to another user")

    def _insert_message(
        self, conn: sqlite3.Connection, session_id: str, role: Role, content: str, tokens: int
    ) -> ChatMessage:
        now = time.time()
        cur = conn.execute(
            "INSERT INTO messages(session_id, role, content, tokens, created_at) VALUES (?, ?, ?, ?, ?)",
            (session_id, role, content, tokens, now),
        )
        return ChatMessage(
            id=cur.lastrowid, session_id=session_id, role=role, content=content, tokens=tokens, created_at=now
        )

    def append_message(
        self, session_id: str, user_id: str, role: Role, content: str, tokens: int
    ) -> ChatMessage:
        with self.transaction("append") as conn:
            self._ensure_session(conn, session_id, user_id)
            message = self._insert_message(conn, session_id, role, content, tokens)
            self._fire("append.after_message")
            return message

    def commit_turn(
        self,
        session_id: str,
        user_id: str,
        role: Role,
        content: str,
        tokens: int,
        candidates: Sequence[FactCandidate] = (),
        vectors: np.ndarray | None = None,
        embedder_id: str | None = None,
    ) -> TurnResult:
        """Persist a message and the facts extracted from it atomically."""
        with self.transaction("turn") as conn:
            self._ensure_session(conn, session_id, user_id)
            message = self._insert_message(conn, session_id, role, content, tokens)
            self._fire("turn.after_message")
            facts = self._upsert_facts(
                conn, user_id, session_id, message.id, candidates, vectors, embedder_id
            )
            self._fire("turn.after_facts")
            return TurnResult(message=message, facts=facts)

    def session_owner(self, session_id: str) -> str | None:
        row = self._connect().execute(
            "SELECT user_id FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        return None if row is None else str(row["user_id"])

    def live_messages(self, session_id: str) -> list[ChatMessage]:
        rows = self._connect().execute(
            "SELECT * FROM messages WHERE session_id = ? AND archived_by IS NULL ORDER BY id",
            (session_id,),
        ).fetchall()
        return [_row_to_message(r) for r in rows]

    def latest_summary(self, session_id: str) -> Summary | None:
        row = self._connect().execute(
            "SELECT * FROM summaries WHERE session_id = ? ORDER BY id DESC LIMIT 1", (session_id,)
        ).fetchone()
        return None if row is None else _row_to_summary(row)

    def context_snapshot(self, session_id: str) -> tuple[Summary | None, list[ChatMessage]]:
        """Summary + live buffer read from one consistent snapshot."""
        with self.snapshot() as conn:
            srow = conn.execute(
                "SELECT * FROM summaries WHERE session_id = ? ORDER BY id DESC LIMIT 1", (session_id,)
            ).fetchone()
            mrows = conn.execute(
                "SELECT * FROM messages WHERE session_id = ? AND archived_by IS NULL ORDER BY id",
                (session_id,),
            ).fetchall()
        return (None if srow is None else _row_to_summary(srow)), [_row_to_message(r) for r in mrows]

    def message_counts(self, session_id: str) -> dict[str, int]:
        row = self._connect().execute(
            "SELECT COUNT(*) AS total, "
            "COALESCE(SUM(CASE WHEN archived_by IS NULL THEN 1 ELSE 0 END), 0) AS live "
            "FROM messages WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        summaries = self._connect().execute(
            "SELECT COUNT(*) AS n FROM summaries WHERE session_id = ?", (session_id,)
        ).fetchone()
        return {
            "stored": int(row["total"]),
            "live": int(row["live"]),
            "archived": int(row["total"]) - int(row["live"]),
            "summaries": int(summaries["n"]),
        }

    # ------------------------------------------------------------------ #
    # compaction
    # ------------------------------------------------------------------ #

    def commit_compaction(
        self,
        session_id: str,
        *,
        expected_summary_id: int | None,
        content: str,
        tokens: int,
        level: int,
        through_message_id: int,
        retention: Retention = "archive",
    ) -> Summary:
        """Atomically install a new summary and retire the messages it covers.

        Uses optimistic concurrency: if another worker installed a summary
        since we read ``expected_summary_id``, raise instead of clobbering it.
        """
        with self.transaction("compaction") as conn:
            current = conn.execute(
                "SELECT id FROM summaries WHERE session_id = ? ORDER BY id DESC LIMIT 1", (session_id,)
            ).fetchone()
            current_id = None if current is None else int(current["id"])
            if current_id != expected_summary_id:
                raise ConcurrentCompactionError(
                    f"session {session_id}: summary moved from {expected_summary_id} to {current_id}"
                )
            now = time.time()
            cur = conn.execute(
                "INSERT INTO summaries(session_id, level, content, tokens, covers_through_message_id, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, level, content, tokens, through_message_id, now),
            )
            summary_id = int(cur.lastrowid or 0)
            self._fire("compaction.after_summary")
            if retention == "delete":
                conn.execute(
                    "DELETE FROM messages WHERE session_id = ? AND id <= ? AND archived_by IS NULL",
                    (session_id, through_message_id),
                )
            else:
                conn.execute(
                    "UPDATE messages SET archived_by = ? WHERE session_id = ? AND id <= ? AND archived_by IS NULL",
                    (summary_id, session_id, through_message_id),
                )
            self._fire("compaction.after_prune")
            return Summary(
                id=summary_id,
                session_id=session_id,
                level=level,
                content=content,
                tokens=tokens,
                covers_through_message_id=through_message_id,
                created_at=now,
            )

    # ------------------------------------------------------------------ #
    # facts
    # ------------------------------------------------------------------ #

    def _upsert_facts(
        self,
        conn: sqlite3.Connection,
        user_id: str,
        session_id: str | None,
        message_id: int | None,
        candidates: Sequence[FactCandidate],
        vectors: np.ndarray | None,
        embedder_id: str | None,
    ) -> FactWriteResult:
        if vectors is not None and len(vectors) != len(candidates):
            raise StoreError("vectors must align with candidates")
        result = FactWriteResult()
        now = time.time()
        for idx, cand in enumerate(candidates):
            vector = None if vectors is None else np.asarray(vectors[idx], dtype=np.float32)
            blob = None if vector is None else vector.tobytes()
            norm = cand.object.lower()
            if cand.cardinality is Cardinality.ONE:
                stale = conn.execute(
                    "SELECT id, object FROM facts WHERE user_id = ? AND subject = ? AND predicate = ? "
                    "AND object_norm != ?",
                    (user_id, cand.subject, cand.predicate, norm),
                ).fetchall()
                for row in stale:
                    conn.execute(
                        "INSERT INTO fact_history(user_id, subject, predicate, old_object, new_object, "
                        "source_session, changed_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (user_id, cand.subject, cand.predicate, row["object"], cand.object, session_id, now),
                    )
                    conn.execute("DELETE FROM facts WHERE id = ?", (row["id"],))
                    result.removed_ids.append(int(row["id"]))
            row = conn.execute(
                """
                INSERT INTO facts(user_id, subject, predicate, object, object_norm, cardinality, confidence,
                                  source_session, source_message_id, embedder_id, embedding,
                                  created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, subject, predicate, object_norm) DO UPDATE SET
                    object = excluded.object,
                    confidence = MAX(facts.confidence, excluded.confidence),
                    source_session = excluded.source_session,
                    source_message_id = excluded.source_message_id,
                    embedder_id = COALESCE(excluded.embedder_id, facts.embedder_id),
                    embedding = COALESCE(excluded.embedding, facts.embedding),
                    updated_at = excluded.updated_at
                RETURNING *
                """,
                (
                    user_id, cand.subject, cand.predicate, cand.object, norm, cand.cardinality.value,
                    cand.confidence, session_id, message_id, embedder_id, blob, now, now,
                ),
            ).fetchone()
            result.written.append((_row_to_fact(row), vector))
            self._fire("facts.after_upsert")
        return result

    def upsert_facts(
        self,
        user_id: str,
        candidates: Sequence[FactCandidate],
        *,
        vectors: np.ndarray | None = None,
        embedder_id: str | None = None,
        session_id: str | None = None,
    ) -> FactWriteResult:
        with self.transaction("facts") as conn:
            return self._upsert_facts(conn, user_id, session_id, None, candidates, vectors, embedder_id)

    def get_facts(self, user_id: str, predicate: str | None = None) -> list[Fact]:
        sql = "SELECT * FROM facts WHERE user_id = ?"
        params: tuple[str, ...] = (user_id,)
        if predicate is not None:
            sql += " AND predicate = ?"
            params = (user_id, predicate)
        rows = self._connect().execute(sql + " ORDER BY id", params).fetchall()
        return [_row_to_fact(r) for r in rows]

    def load_fact_rows(self, user_id: str) -> list[StoredFactRow]:
        rows = self._connect().execute(
            "SELECT * FROM facts WHERE user_id = ? ORDER BY id", (user_id,)
        ).fetchall()
        return [StoredFactRow(_row_to_fact(r), r["embedder_id"], r["embedding"]) for r in rows]

    def update_embeddings(self, updates: Sequence[tuple[int, str, np.ndarray]]) -> None:
        """Persist re-computed vectors (embedder migration)."""
        if not updates:
            return
        with self.transaction("reembed") as conn:
            conn.executemany(
                "UPDATE facts SET embedder_id = ?, embedding = ? WHERE id = ?",
                [(eid, np.asarray(vec, dtype=np.float32).tobytes(), fid) for fid, eid, vec in updates],
            )

    def fact_history(self, user_id: str) -> list[dict[str, str | float | None]]:
        rows = self._connect().execute(
            "SELECT predicate, old_object, new_object, source_session, changed_at FROM fact_history "
            "WHERE user_id = ? ORDER BY id",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def forget_user(self, user_id: str) -> int:
        """Erase every trace of a user (right-to-be-forgotten). Returns rows deleted."""
        with self.transaction("forget") as conn:
            deleted = conn.execute("DELETE FROM facts WHERE user_id = ?", (user_id,)).rowcount
            deleted += conn.execute("DELETE FROM fact_history WHERE user_id = ?", (user_id,)).rowcount
            sessions = [
                r["session_id"]
                for r in conn.execute("SELECT session_id FROM sessions WHERE user_id = ?", (user_id,))
            ]
            for sid in sessions:
                deleted += conn.execute("DELETE FROM execution_nodes WHERE session_id = ?", (sid,)).rowcount
            # messages and summaries cascade from sessions (foreign_keys=ON)
            deleted += conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,)).rowcount
            return deleted

    # ------------------------------------------------------------------ #
    # execution trees
    # ------------------------------------------------------------------ #

    def save_node(self, node: ExecutionNode) -> None:
        """Upsert one execution-tree node (children are stored as their own rows)."""
        payload = json.dumps(node.payload, sort_keys=True, default=str)
        with self.transaction("node") as conn:
            if node.parent_id is not None:
                parent = conn.execute(
                    "SELECT 1 FROM execution_nodes WHERE session_id = ? AND node_id = ?",
                    (node.session_id, node.parent_id),
                ).fetchone()
                if parent is None:
                    raise StoreError(f"parent {node.parent_id!r} not found for node {node.node_id!r}")
            conn.execute(
                """
                INSERT INTO execution_nodes(session_id, node_id, parent_id, kind, status, payload,
                                            created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id, node_id) DO UPDATE SET
                    status = excluded.status, payload = excluded.payload, updated_at = excluded.updated_at
                """,
                (node.session_id, node.node_id, node.parent_id, node.kind, node.status.value, payload,
                 node.created_at, time.time()),
            )

    def update_node_status(
        self, session_id: str, node_id: str, status: NodeStatus, payload_patch: dict[str, object] | None = None
    ) -> None:
        with self.transaction("node_status") as conn:
            row = conn.execute(
                "SELECT payload FROM execution_nodes WHERE session_id = ? AND node_id = ?",
                (session_id, node_id),
            ).fetchone()
            if row is None:
                raise StoreError(f"node {node_id!r} not found in session {session_id!r}")
            payload = json.loads(row["payload"])
            payload.update(payload_patch or {})
            conn.execute(
                "UPDATE execution_nodes SET status = ?, payload = ?, updated_at = ? "
                "WHERE session_id = ? AND node_id = ?",
                (status.value, json.dumps(payload, sort_keys=True, default=str), time.time(), session_id, node_id),
            )

    def load_tree(self, session_id: str) -> list[ExecutionNode]:
        """Rebuild the execution forest for a session (roots in creation order)."""
        rows = self._connect().execute(
            "SELECT * FROM execution_nodes WHERE session_id = ? ORDER BY created_at, rowid", (session_id,)
        ).fetchall()
        nodes: dict[str, ExecutionNode] = {}
        for r in rows:
            nodes[r["node_id"]] = ExecutionNode(
                node_id=r["node_id"],
                session_id=r["session_id"],
                parent_id=r["parent_id"],
                kind=r["kind"],
                status=NodeStatus(r["status"]),
                payload=json.loads(r["payload"]),
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
        roots: list[ExecutionNode] = []
        for node in nodes.values():
            parent = nodes.get(node.parent_id) if node.parent_id else None
            (parent.children if parent else roots).append(node)
        return roots

    def resumable_nodes(self, session_id: str) -> list[ExecutionNode]:
        """Nodes that were in flight when the previous worker died."""
        rows = self._connect().execute(
            "SELECT node_id FROM execution_nodes WHERE session_id = ? AND status IN ('pending', 'running') "
            "ORDER BY created_at, rowid",
            (session_id,),
        ).fetchall()
        wanted = {r["node_id"] for r in rows}
        found: list[ExecutionNode] = []

        def walk(nodes: list[ExecutionNode]) -> None:
            for n in nodes:
                if n.node_id in wanted:
                    found.append(n)
                walk(n.children)

        walk(self.load_tree(session_id))
        return found
