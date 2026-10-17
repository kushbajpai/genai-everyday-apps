"""Asynchronous background condenser for conversation buffers.

When a session's context (rolling summary + live messages) reaches
``trigger_ratio`` (80% by default) of the budget, ``maybe_schedule`` starts
one background ``asyncio.Task`` for that session. The task:

1. reads a consistent snapshot of summary + live buffer,
2. picks the oldest messages to retire (always keeping the most recent
   ``keep_recent_messages`` so the model sees the immediate thread),
3. folds them into the rolling summary with the LLM - *outside* any DB
   transaction, because LLM calls take seconds,
4. re-summarizes the summary itself (hierarchical step) if it outgrew its
   allowance,
5. commits summary + pruning in one transaction guarded by an optimistic
   check that nobody else compacted the session in the meantime.

Messages appended while the LLM call is in flight have higher ids than the
snapshot's cut-off and are untouched, so the agent keeps talking while the
condenser works.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field, model_validator

from .errors import AgentMemoryError, ConcurrentCompactionError
from .llm import Summarizer
from .models import ChatMessage, Summary
from .store import Retention, SQLiteMemoryStore
from .tokens import TokenCounter

logger = logging.getLogger(__name__)


class CompactionPolicy(BaseModel):
    """Thresholds that drive compaction. All ratios are fractions of the budget."""

    context_budget_tokens: int = Field(default=8_000, gt=0)
    trigger_ratio: float = Field(default=0.8, gt=0, le=1)
    target_ratio: float = Field(default=0.5, gt=0, lt=1)
    max_summary_ratio: float = Field(default=0.25, gt=0, lt=1)
    keep_recent_messages: int = Field(default=6, ge=1)
    retention: Retention = "archive"

    @model_validator(mode="after")
    def _check_ratios(self) -> CompactionPolicy:
        if self.target_ratio >= self.trigger_ratio:
            raise ValueError("target_ratio must be below trigger_ratio, or compaction would loop")
        if self.max_summary_ratio >= self.target_ratio:
            raise ValueError("max_summary_ratio must be below target_ratio")
        return self

    @property
    def trigger_tokens(self) -> int:
        return int(self.context_budget_tokens * self.trigger_ratio)

    @property
    def target_tokens(self) -> int:
        return int(self.context_budget_tokens * self.target_ratio)

    @property
    def max_summary_tokens(self) -> int:
        return int(self.context_budget_tokens * self.max_summary_ratio)


@dataclass(frozen=True, slots=True)
class CompactionReport:
    session_id: str
    compacted_messages: int
    tokens_before: int
    tokens_after: int
    summary_id: int
    summary_level: int
    summary_tokens: int
    duration_ms: float


def context_tokens(summary: Summary | None, messages: Sequence[ChatMessage]) -> int:
    return (summary.tokens if summary else 0) + sum(m.tokens for m in messages)


class MemoryCondenser:
    """Schedules and runs compaction; at most one in-flight task per session."""

    def __init__(
        self,
        store: SQLiteMemoryStore,
        summarizer: Summarizer,
        counter: TokenCounter,
        policy: CompactionPolicy,
        *,
        on_compacted: Callable[[CompactionReport], None] | None = None,
    ) -> None:
        self._store = store
        self._summarizer = summarizer
        self._counter = counter
        self.policy = policy
        self._on_compacted = on_compacted
        self._tasks: dict[str, asyncio.Task[CompactionReport | None]] = {}
        self.reports: list[CompactionReport] = []
        self.failures = 0
        self.last_error: BaseException | None = None

    # ------------------------------------------------------------------ #
    # scheduling
    # ------------------------------------------------------------------ #

    def should_compact(self, tokens: int) -> bool:
        return tokens >= self.policy.trigger_tokens

    def in_flight(self, session_id: str) -> bool:
        task = self._tasks.get(session_id)
        return task is not None and not task.done()

    def maybe_schedule(self, session_id: str, current_tokens: int) -> asyncio.Task[CompactionReport | None] | None:
        """Start a background compaction if over threshold and none is running.

        Must be called from inside a running event loop. Returns the task (so
        callers *may* await it) or ``None`` when nothing was scheduled.
        """
        if not self.should_compact(current_tokens):
            return None
        if self.in_flight(session_id):
            logger.debug("compaction already in flight for %s", session_id)
            return None
        loop = asyncio.get_running_loop()
        task = loop.create_task(self._run_guarded(session_id), name=f"compact:{session_id}")
        self._tasks[session_id] = task
        logger.info(
            "scheduled compaction for %s at %d/%d tokens (%.0f%%)",
            session_id, current_tokens, self.policy.context_budget_tokens,
            100 * current_tokens / self.policy.context_budget_tokens,
        )
        return task

    async def _run_guarded(self, session_id: str) -> CompactionReport | None:
        """Background wrapper: a failed compaction must never crash the agent."""
        try:
            return await self.compact_now(session_id)
        except ConcurrentCompactionError as exc:
            logger.info("compaction skipped, lost optimistic race: %s", exc)
            return None
        except asyncio.CancelledError:
            logger.warning("compaction for %s cancelled", session_id)
            raise
        except Exception as exc:  # noqa: BLE001 - background task boundary
            self.failures += 1
            self.last_error = exc
            logger.error("compaction for %s failed (will retry on next trigger): %s", session_id, exc)
            return None

    async def drain(self) -> None:
        """Wait for every in-flight compaction (call on shutdown and in tests)."""
        pending = [t for t in self._tasks.values() if not t.done()]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    # ------------------------------------------------------------------ #
    # the compaction itself
    # ------------------------------------------------------------------ #

    def _select_victims(self, messages: list[ChatMessage], summary_allowance: int) -> list[ChatMessage]:
        """Oldest-first selection that keeps the recent window when possible."""
        keep = self.policy.keep_recent_messages
        split = max(0, len(messages) - keep)
        victims, remaining = messages[:split], messages[split:]
        budget_for_live = self.policy.target_tokens - summary_allowance
        # Huge recent messages: eat into the recent window, but never the newest message.
        while len(remaining) > 1 and sum(m.tokens for m in remaining) > budget_for_live:
            victims.append(remaining.pop(0))
        return victims

    async def compact_now(self, session_id: str) -> CompactionReport | None:
        started = time.perf_counter()
        summary, messages = await asyncio.to_thread(self._store.context_snapshot, session_id)
        tokens_before = context_tokens(summary, messages)
        victims = self._select_victims(messages, self.policy.max_summary_tokens)
        if not victims:
            logger.debug("nothing to compact for %s", session_id)
            return None

        max_summary = self.policy.max_summary_tokens
        previous = summary.content if summary else None
        level = summary.level if summary else 0
        new_text = await self._summarizer.summarize(previous, victims, max_summary)
        new_tokens = self._counter.count(new_text)

        if new_tokens > max_summary:
            # Hierarchical step: summarize the summary into half the allowance.
            level += 1
            logger.info("summary for %s over budget (%d > %d); re-summarizing at level %d",
                        session_id, new_tokens, max_summary, level)
            new_text = await self._summarizer.summarize(new_text, [], max_summary // 2)
            new_tokens = self._counter.count(new_text)
            if new_tokens > max_summary:
                # Last resort: hard-truncate rather than blow the context window.
                new_text = new_text[: max_summary * 4]
                new_tokens = self._counter.count(new_text)
                logger.warning("summary for %s hard-truncated to %d tokens", session_id, new_tokens)

        if not new_text.strip():
            raise AgentMemoryError("summarizer returned empty text; refusing to drop history")

        through_id = victims[-1].id
        if through_id is None:
            raise AgentMemoryError("cannot compact unsaved messages")
        installed = await asyncio.to_thread(
            self._store.commit_compaction,
            session_id,
            expected_summary_id=summary.id if summary else None,
            content=new_text,
            tokens=new_tokens,
            level=level,
            through_message_id=through_id,
            retention=self.policy.retention,
        )
        remaining_tokens = sum(m.tokens for m in messages if m.id is not None and m.id > through_id)
        report = CompactionReport(
            session_id=session_id,
            compacted_messages=len(victims),
            tokens_before=tokens_before,
            tokens_after=installed.tokens + remaining_tokens,
            summary_id=installed.id or 0,
            summary_level=installed.level,
            summary_tokens=installed.tokens,
            duration_ms=(time.perf_counter() - started) * 1000,
        )
        self.reports.append(report)
        logger.info("compacted %s: %d msgs, %d -> %d tokens", session_id, report.compacted_messages,
                    report.tokens_before, report.tokens_after)
        if self._on_compacted is not None:
            self._on_compacted(report)
        return report
