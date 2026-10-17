"""AgentMemoryVault: the benchmark solution for the module assignment.

Combines three memory tiers behind one object:

* **Short-term**: the rolling conversation buffer in SQLite, compacted in the
  background by ``MemoryCondenser`` when it reaches 80% of the budget.
* **Semantic long-term**: user facts as (subject, predicate, object) triples,
  extracted from every user turn and written *in the same transaction* as the
  message that stated them.
* **Recall**: a per-user in-memory vector index over those facts, giving
  sub-millisecond lookups that are only injected when relevant
  (score >= ``min_score``).
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from .condenser import CompactionPolicy
from .embeddings import Embedder, HashingEmbedder
from .errors import MemoryLLMError
from .llm import FactExtractor, RuleBasedMemoryLLM, Summarizer
from .manager import AppendResult, MemoryManager
from .models import ContextWindow, Fact, FactCandidate, Role, ScoredFact, embedding_text
from .store import FaultHook, SQLiteMemoryStore, TurnResult
from .tokens import TokenCounter, message_tokens
from .vector_index import FactVectorIndex

logger = logging.getLogger(__name__)


class VaultConfig(BaseModel):
    policy: CompactionPolicy = Field(default_factory=CompactionPolicy)
    recall_k: int = Field(default=5, ge=1, le=100)
    min_score: float = Field(default=0.25, ge=-1.0, le=1.0)
    extract_from_roles: tuple[Role, ...] = ("user",)
    index_ttl_seconds: float = Field(default=30.0, gt=0)


@dataclass(frozen=True, slots=True)
class ObserveResult:
    append: AppendResult
    facts_written: list[Fact] = field(default_factory=list)
    facts_removed: list[int] = field(default_factory=list)
    extraction_error: str | None = None


@dataclass(frozen=True, slots=True)
class VaultContext:
    facts: list[ScoredFact]
    window: ContextWindow

    def render_memory_block(self) -> str:
        """Text to prepend to the system prompt for the next model call."""
        parts: list[str] = []
        if self.facts:
            lines = "\n".join(f"- {sf.fact.predicate}: {sf.fact.object}" for sf in self.facts)
            parts.append(f"<user_facts>\n{lines}\n</user_facts>")
        if self.window.summary:
            parts.append(f"<conversation_summary>\n{self.window.summary}\n</conversation_summary>")
        return "\n".join(parts)


class AgentMemoryVault:
    """Thread-safe hybrid memory: SQLite state + vector recall + rolling context."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        summarizer: Summarizer | None = None,
        extractor: FactExtractor | None = None,
        embedder: Embedder | None = None,
        counter: TokenCounter | None = None,
        config: VaultConfig | None = None,
        fault_hook: FaultHook | None = None,
    ) -> None:
        offline = RuleBasedMemoryLLM()
        self.config = config or VaultConfig()
        self.store = SQLiteMemoryStore(db_path, fault_hook=fault_hook)
        self.embedder: Embedder = embedder or HashingEmbedder()
        self.extractor: FactExtractor = extractor or offline
        self.manager = MemoryManager(
            self.store, summarizer or offline, counter=counter, policy=self.config.policy
        )
        self.index = FactVectorIndex(self.store, self.embedder, ttl_seconds=self.config.index_ttl_seconds)
        # Commit + index publish happen under one lock so in-process writers
        # publish to the index in the same order they committed to SQLite.
        self._publish_lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # writes
    # ------------------------------------------------------------------ #

    def _commit_and_publish(
        self,
        session_id: str,
        user_id: str,
        role: Role,
        content: str,
        candidates: Sequence[FactCandidate],
    ) -> TurnResult:
        vectors = (
            self.embedder.embed([embedding_text(c.subject, c.predicate, c.object) for c in candidates])
            if candidates
            else None
        )
        tokens = message_tokens(self.manager.counter, content)
        with self._publish_lock:
            result = self.store.commit_turn(
                session_id, user_id, role, content, tokens,
                candidates=candidates, vectors=vectors, embedder_id=self.embedder.embedder_id,
            )
            # Only reached if COMMIT succeeded: rolled-back facts never reach recall.
            self.index.apply(user_id, result.facts)
        return result

    async def observe(self, user_id: str, session_id: str, role: Role, content: str) -> ObserveResult:
        """Record one turn; extract and persist facts atomically with it.

        Raises whatever the transaction raised (``StoreError``, or an injected
        fault in tests) after rolling back - the turn is then *not* stored.
        Extraction failures are degraded, not fatal: the message is stored
        without facts and ``extraction_error`` says why.
        """
        if not content.strip():
            raise ValueError("refusing to store an empty message")
        candidates: list[FactCandidate] = []
        extraction_error: str | None = None
        if role in self.config.extract_from_roles:
            known = await asyncio.to_thread(self.store.get_facts, user_id)
            try:
                candidates = await self.extractor.extract_facts(content, known)
            except MemoryLLMError as exc:
                extraction_error = str(exc)
                logger.warning("fact extraction failed for %s; storing turn without facts: %s", user_id, exc)

        result = await asyncio.to_thread(self._commit_and_publish, session_id, user_id, role, content, candidates)
        append = await self.manager.after_write(session_id, result.message)
        return ObserveResult(
            append=append,
            facts_written=[f for f, _ in result.facts.written],
            facts_removed=list(result.facts.removed_ids),
            extraction_error=extraction_error,
        )

    def remember(self, user_id: str, candidates: Sequence[FactCandidate]) -> list[Fact]:
        """Write facts directly (admin tools, imports, explicit 'remember this' commands)."""
        vectors = self.embedder.embed([embedding_text(c.subject, c.predicate, c.object) for c in candidates])
        with self._publish_lock:
            result = self.store.upsert_facts(
                user_id, candidates, vectors=vectors, embedder_id=self.embedder.embedder_id
            )
            self.index.apply(user_id, result)
        return [f for f, _ in result.written]

    def forget_user(self, user_id: str) -> int:
        with self._publish_lock:
            deleted = self.store.forget_user(user_id)
            self.index.invalidate(user_id)
        return deleted

    # ------------------------------------------------------------------ #
    # reads
    # ------------------------------------------------------------------ #

    def recall(
        self,
        user_id: str,
        query: str,
        *,
        k: int | None = None,
        min_score: float | None = None,
        predicates: Sequence[str] | None = None,
    ) -> list[ScoredFact]:
        """Vector lookup over the user's facts; sync and sub-millisecond when warm."""
        return self.index.search(
            user_id,
            query,
            k=k or self.config.recall_k,
            min_score=self.config.min_score if min_score is None else min_score,
            predicates=predicates,
        )

    def facts(self, user_id: str) -> list[Fact]:
        return self.store.get_facts(user_id)

    def profile(self, user_id: str) -> dict[str, list[str]]:
        """All facts grouped by predicate - handy for prompts and debugging."""
        out: dict[str, list[str]] = {}
        for fact in self.store.get_facts(user_id):
            out.setdefault(fact.predicate, []).append(fact.object)
        return out

    async def build_context(self, user_id: str, session_id: str, query: str) -> VaultContext:
        window = await self.manager.build_context(session_id)
        facts = self.recall(user_id, query)
        return VaultContext(facts=facts, window=window)

    # ------------------------------------------------------------------ #
    # lifecycle
    # ------------------------------------------------------------------ #

    async def aclose(self) -> None:
        await self.manager.aclose()
        self.store.close()

    async def __aenter__(self) -> AgentMemoryVault:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()
