"""MemoryCondenser + MemoryManager: 80% trigger, background execution, safety."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path

import pytest

from m06_agent_memory import (
    ChatMessage,
    CompactionPolicy,
    InjectedFault,
    MemoryLLMError,
    MemoryManager,
    RuleBasedMemoryLLM,
    SQLiteMemoryStore,
    to_anthropic_messages,
)
from m06_agent_memory.models import ContextWindow
from m06_agent_memory.tokens import message_tokens


class GatedSummarizer:
    """Blocks inside summarize() until released, to observe true concurrency."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    async def summarize(self, previous: str | None, messages: Sequence[ChatMessage], max_tokens: int) -> str:
        self.calls += 1
        self.entered.set()
        await self.release.wait()
        return f"summary of {len(messages)} messages"


class FailingSummarizer:
    async def summarize(self, previous: str | None, messages: Sequence[ChatMessage], max_tokens: int) -> str:
        raise MemoryLLMError("upstream 529")


class VerboseSummarizer:
    """Ignores the budget on the first pass; complies on the hierarchical pass."""

    def __init__(self) -> None:
        self.budgets: list[int] = []

    async def summarize(self, previous: str | None, messages: Sequence[ChatMessage], max_tokens: int) -> str:
        self.budgets.append(max_tokens)
        if messages:
            return "word " * 2000
        return "condensed summary"


def make_manager(db: Path, summarizer, policy: CompactionPolicy, **store_kw) -> MemoryManager:
    return MemoryManager(SQLiteMemoryStore(db, **store_kw), summarizer, policy=policy)


def test_policy_validation() -> None:
    with pytest.raises(ValueError):
        CompactionPolicy(trigger_ratio=0.5, target_ratio=0.6)
    with pytest.raises(ValueError):
        CompactionPolicy(target_ratio=0.3, max_summary_ratio=0.4)
    p = CompactionPolicy(context_budget_tokens=1000)
    assert (p.trigger_tokens, p.target_tokens, p.max_summary_tokens) == (800, 500, 250)


async def test_trigger_fires_exactly_at_80_percent(db_path: Path, small_policy: CompactionPolicy) -> None:
    mgr = make_manager(db_path, RuleBasedMemoryLLM(), small_policy)
    try:
        trigger = small_policy.trigger_tokens  # 320 of 400
        text = "x" * 36  # 9 + 4 overhead = 13 tokens per message
        per = message_tokens(mgr.counter, text)
        scheduled_at: list[int] = []
        for _ in range(40):
            result = await mgr.append("s1", "u1", "user", text)
            if result.compaction_scheduled:
                scheduled_at.append(result.context_tokens)
                break
            assert result.context_tokens < trigger
        assert scheduled_at and trigger <= scheduled_at[0] < trigger + per
        await mgr.aclose()
        assert len(mgr.condenser.reports) == 1
        assert await mgr.context_tokens("s1") <= small_policy.target_tokens
    finally:
        mgr.store.close()


async def test_compaction_runs_in_background_and_is_single_flight(db_path: Path, small_policy: CompactionPolicy) -> None:
    gate = GatedSummarizer()
    mgr = make_manager(db_path, gate, small_policy)
    try:
        filler = "y" * 120  # 34 tokens each
        while not (await mgr.append("s1", "u1", "user", filler)).compaction_scheduled:
            pass
        await asyncio.wait_for(gate.entered.wait(), timeout=2)
        # The agent keeps writing while the summarizer is blocked: no second task is scheduled.
        late = [await mgr.append("s1", "u1", "assistant", f"late reply {i}") for i in range(3)]
        assert not any(r.compaction_scheduled for r in late)
        assert mgr.condenser.in_flight("s1")
        gate.release.set()
        await mgr.aclose()
        assert gate.calls == 1
        live = mgr.store.live_messages("s1")
        # Messages written during the LLM call were not in the snapshot and must survive.
        assert [m.content for m in live[-3:]] == ["late reply 0", "late reply 1", "late reply 2"]
        assert mgr.store.latest_summary("s1") is not None
    finally:
        mgr.store.close()


async def test_recent_window_is_kept(db_path: Path, small_policy: CompactionPolicy) -> None:
    mgr = make_manager(db_path, RuleBasedMemoryLLM(), small_policy)
    try:
        for i in range(30):
            await mgr.append("s1", "u1", "user", f"message number {i} with some padding text")
            await mgr.condenser.drain()
        live = mgr.store.live_messages("s1")
        assert live[-1].content.startswith("message number 29")
        assert len(live) >= small_policy.keep_recent_messages
        window = await mgr.build_context("s1")
        assert window.summary and window.tokens <= small_policy.context_budget_tokens
    finally:
        await mgr.aclose()
        mgr.store.close()


async def test_failed_compaction_does_not_crash_or_lose_data(db_path: Path, small_policy: CompactionPolicy) -> None:
    mgr = make_manager(db_path, FailingSummarizer(), small_policy)
    try:
        for i in range(20):
            await mgr.append("s1", "u1", "user", f"padding message {i} " * 3)
        await mgr.aclose()
        assert mgr.condenser.failures >= 1
        assert isinstance(mgr.condenser.last_error, MemoryLLMError)
        assert len(mgr.store.live_messages("s1")) == 20
        assert mgr.store.latest_summary("s1") is None
    finally:
        mgr.store.close()


async def test_injected_fault_during_compaction_commit_rolls_back(db_path: Path, small_policy: CompactionPolicy) -> None:
    def hook(checkpoint: str) -> None:
        if checkpoint == "compaction.after_prune":
            raise InjectedFault(checkpoint)

    mgr = make_manager(db_path, RuleBasedMemoryLLM(), small_policy, fault_hook=hook)
    try:
        for i in range(20):
            await mgr.append("s1", "u1", "user", f"padding message {i} " * 3)
        await mgr.aclose()
        assert isinstance(mgr.condenser.last_error, InjectedFault)
        assert mgr.store.latest_summary("s1") is None
        assert mgr.store.message_counts("s1")["archived"] == 0
    finally:
        mgr.store.close()


async def test_hierarchical_resummarization_when_summary_overflows(db_path: Path, small_policy: CompactionPolicy) -> None:
    verbose = VerboseSummarizer()
    mgr = make_manager(db_path, verbose, small_policy)
    try:
        i = 0
        while not (await mgr.append("s1", "u1", "user", f"padding message {i} " * 3)).compaction_scheduled:
            i += 1
        await mgr.aclose()
        assert len(mgr.condenser.reports) == 1
        summary = mgr.store.latest_summary("s1")
        assert summary is not None
        assert summary.level == 1 and summary.content == "condensed summary"
        assert verbose.budgets[:2] == [small_policy.max_summary_tokens, small_policy.max_summary_tokens // 2]
    finally:
        mgr.store.close()


async def test_emergency_trim_when_compaction_lags(db_path: Path) -> None:
    policy = CompactionPolicy(context_budget_tokens=100, keep_recent_messages=2)
    gate = GatedSummarizer()  # never released: compaction is stuck
    mgr = make_manager(db_path, gate, policy)
    try:
        for i in range(12):
            await mgr.append("s1", "u1", "user", f"stuck message {i} " * 2)
        window = await mgr.build_context("s1")
        assert window.tokens <= policy.context_budget_tokens
        assert window.emergency_trimmed > 0
        assert len(mgr.store.live_messages("s1")) == 12  # DB untouched; only the view is trimmed
    finally:
        gate.release.set()
        await mgr.aclose()
        mgr.store.close()


async def test_empty_message_rejected(db_path: Path, small_policy: CompactionPolicy) -> None:
    mgr = make_manager(db_path, RuleBasedMemoryLLM(), small_policy)
    try:
        with pytest.raises(ValueError):
            await mgr.append("s1", "u1", "user", "   ")
    finally:
        mgr.store.close()


def test_to_anthropic_messages_shapes_valid_request() -> None:
    msgs = [
        ChatMessage(session_id="s", role="assistant", content="(left over after compaction)", tokens=5),
        ChatMessage(session_id="s", role="user", content="a", tokens=1),
        ChatMessage(session_id="s", role="user", content="b", tokens=1),
        ChatMessage(session_id="s", role="system", content="be brief", tokens=2),
        ChatMessage(session_id="s", role="assistant", content="c", tokens=1),
        ChatMessage(session_id="s", role="user", content="d", tokens=1),
    ]
    window = ContextWindow(summary="- user is Ana", messages=msgs, tokens=11, budget=100)
    system, rendered = to_anthropic_messages(window, "You are helpful.")
    assert "<conversation_summary>" in system and "be brief" in system and "left over" in system
    assert [m["role"] for m in rendered] == ["user", "assistant", "user"]
    assert rendered[0]["content"] == "a\n\nb"
    with pytest.raises(ValueError):
        to_anthropic_messages(ContextWindow(summary=None, messages=[], tokens=0, budget=10), "sys")
