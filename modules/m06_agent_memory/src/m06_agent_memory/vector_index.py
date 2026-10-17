"""In-memory, per-user vector index over persisted facts.

SQLite is the source of truth; this index is a cache that makes recall a
single matrix-vector product instead of a table scan plus BLOB decoding.

Design points:
* **Copy-on-write snapshots.** Each user's index is an immutable
  ``_UserIndex``; writers build a new one and swap the reference under a
  lock. Readers grab the reference (one lock acquisition) and compute
  without holding the lock, so recall never waits on a writer's numpy work.
* **Apply only after commit.** The vault calls ``apply`` with the result of
  a *committed* transaction, so a rolled-back write can never leak into
  recall.
* **Bounded staleness.** Another process may write facts to the same DB;
  snapshots older than ``ttl_seconds`` are reloaded on next access.
* **Embedder migration.** Rows embedded by a different embedder (or with a
  missing/wrong-sized vector) are re-embedded on load and written back.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .embeddings import Embedder
from .models import Fact, ScoredFact
from .store import FactWriteResult, SQLiteMemoryStore

logger = logging.getLogger(__name__)


#: Below this many rows a single-threaded kernel beats BLAS on *tail* latency.
#: ``matrix @ q`` dispatches to OpenBLAS, which wakes its thread pool even for a
#: 1000x512 mat-vec; on a busy host those threads wait for a scheduler tick
#: (~4 ms), turning a 10 us median into a 4 ms p95. ``einsum`` without
#: ``optimize`` runs numpy's own single-threaded loop: ~0.1 ms, flat tail.
BLAS_MIN_ROWS = 50_000


def cosine_scores(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Dot products of L2-normalized rows with a normalized query (= cosine)."""
    if matrix.shape[0] >= BLAS_MIN_ROWS:
        return matrix @ query
    return np.einsum("ij,j->i", matrix, query)


@dataclass(frozen=True, slots=True)
class _UserIndex:
    ids: np.ndarray  # (n,) int64
    matrix: np.ndarray  # (n, dim) float32, L2-normalized rows
    facts: tuple[Fact, ...]
    loaded_at: float

    @classmethod
    def empty(cls, dim: int) -> _UserIndex:
        return cls(np.zeros(0, dtype=np.int64), np.zeros((0, dim), dtype=np.float32), (), time.monotonic())


class FactVectorIndex:
    def __init__(
        self,
        store: SQLiteMemoryStore,
        embedder: Embedder,
        *,
        ttl_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._ttl = ttl_seconds
        self._clock = clock
        self._lock = threading.Lock()  # guards the dict swap only (held for microseconds)
        self._apply_lock = threading.Lock()  # serializes read-modify-write of snapshots
        self._users: dict[str, _UserIndex] = {}

    # ------------------------------------------------------------------ #
    # loading
    # ------------------------------------------------------------------ #

    def _load(self, user_id: str) -> _UserIndex:
        # Stamp with the *start* time: a load that began before a concurrent
        # commit must never win against the post-commit snapshot from apply().
        started = self._clock()
        rows = self._store.load_fact_rows(user_id)
        dim = self._embedder.dim
        eid = self._embedder.embedder_id
        matrix = np.zeros((len(rows), dim), dtype=np.float32)
        stale: list[int] = []
        for i, row in enumerate(rows):
            vec = None
            if row.embedder_id == eid and row.embedding is not None:
                candidate = np.frombuffer(row.embedding, dtype=np.float32)
                if candidate.shape == (dim,):
                    vec = candidate
            if vec is None:
                stale.append(i)
            else:
                matrix[i] = vec
        if stale:
            fresh = self._embedder.embed([rows[i].fact.embedding_text() for i in stale])
            for j, i in enumerate(stale):
                matrix[i] = fresh[j]
            self._store.update_embeddings([(rows[i].fact.id, eid, fresh[j]) for j, i in enumerate(stale)])
            logger.info("re-embedded %d facts for %s with %s", len(stale), user_id, eid)
        return _UserIndex(
            ids=np.fromiter((r.fact.id for r in rows), dtype=np.int64, count=len(rows)),
            matrix=matrix,
            facts=tuple(r.fact for r in rows),
            loaded_at=started,
        )

    def _snapshot(self, user_id: str) -> _UserIndex:
        with self._lock:
            snap = self._users.get(user_id)
        if snap is not None and self._clock() - snap.loaded_at < self._ttl:
            return snap
        fresh = self._load(user_id)  # outside the lock: DB I/O
        with self._lock:
            current = self._users.get(user_id)
            # Keep whichever is newer if a writer raced us.
            if current is None or current.loaded_at <= fresh.loaded_at:
                self._users[user_id] = fresh
                return fresh
            return current

    def warm(self, user_id: str) -> int:
        """Pre-load a user's facts (e.g. at session start). Returns fact count."""
        return len(self._snapshot(user_id).facts)

    def invalidate(self, user_id: str | None = None) -> None:
        with self._lock:
            if user_id is None:
                self._users.clear()
            else:
                self._users.pop(user_id, None)

    # ------------------------------------------------------------------ #
    # writes (post-commit)
    # ------------------------------------------------------------------ #

    def apply(self, user_id: str, result: FactWriteResult) -> None:
        """Merge a committed write into the user's snapshot (copy-on-write)."""
        if not result.written and not result.removed_ids:
            return
        with self._apply_lock:
            self._apply_locked(user_id, result)

    def _apply_locked(self, user_id: str, result: FactWriteResult) -> None:
        base = self._snapshot(user_id)
        drop = set(result.removed_ids) | {fact.id for fact, _ in result.written}
        keep_mask = np.array([fid not in drop for fid in base.ids.tolist()], dtype=bool)
        new_vectors: list[np.ndarray] = []
        need_embed: list[int] = []
        for i, (fact, vec) in enumerate(result.written):
            if vec is None or vec.shape != (self._embedder.dim,):
                need_embed.append(i)
                new_vectors.append(np.zeros(self._embedder.dim, dtype=np.float32))
            else:
                new_vectors.append(vec.astype(np.float32, copy=False))
        if need_embed:
            fresh = self._embedder.embed([result.written[i][0].embedding_text() for i in need_embed])
            for j, i in enumerate(need_embed):
                new_vectors[i] = fresh[j]
        added = np.vstack(new_vectors) if new_vectors else np.zeros((0, self._embedder.dim), np.float32)
        snap = _UserIndex(
            ids=np.concatenate([base.ids[keep_mask], np.array([f.id for f, _ in result.written], np.int64)]),
            matrix=np.vstack([base.matrix[keep_mask], added]),
            facts=tuple(f for f, k in zip(base.facts, keep_mask, strict=True) if k)
            + tuple(f for f, _ in result.written),
            loaded_at=max(base.loaded_at, self._clock()),
        )
        with self._lock:
            self._users[user_id] = snap

    # ------------------------------------------------------------------ #
    # reads
    # ------------------------------------------------------------------ #

    def search(
        self,
        user_id: str,
        query: str,
        *,
        k: int = 5,
        min_score: float = 0.0,
        predicates: Sequence[str] | None = None,
    ) -> list[ScoredFact]:
        snap = self._snapshot(user_id)
        if not snap.facts or k <= 0:
            return []
        q = self._embedder.embed([query])[0]
        if not q.any():
            return []  # query is all stopwords: nothing to match on
        scores = cosine_scores(snap.matrix, q)
        if predicates is not None:
            allowed = set(predicates)
            mask = np.fromiter((f.predicate in allowed for f in snap.facts), dtype=bool, count=len(snap.facts))
            scores = np.where(mask, scores, -np.inf)
        n = scores.shape[0]
        top = np.argpartition(-scores, k - 1)[:k] if n > k else np.arange(n)
        top = top[np.argsort(-scores[top], kind="stable")]
        return [
            ScoredFact(fact=snap.facts[i], score=float(scores[i]))
            for i in top.tolist()
            if scores[i] >= min_score
        ]

    def size(self, user_id: str) -> int:
        return len(self._snapshot(user_id).facts)
