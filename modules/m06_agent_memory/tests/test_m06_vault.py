"""AgentMemoryVault: the assignment's acceptance tests.

Covers multi-session continuity, compaction triggers, entity retrieval
accuracy, concurrent writers, rollback on injected failure, and lookup latency.
"""

from __future__ import annotations

import asyncio
import statistics
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import pytest

from m06_agent_memory import (
    AgentMemoryVault,
    Cardinality,
    CompactionPolicy,
    Fact,
    FactCandidate,
    HashingEmbedder,
    InjectedFault,
    MemoryLLMError,
    RuleBasedMemoryLLM,
    VaultConfig,
)

PROFILE_TURNS = [
    "Hi, my name is Priya Raman.",
    "I live in Austin, Texas.",
    "I work as a data engineer at a fintech startup.",
    "I prefer trains over planes whenever possible.",
    "I'm vegetarian.",
    "I'm allergic to peanuts and shellfish.",
    "My budget is $4,000 for the whole trip.",
    "I hate early morning departures.",
    "I speak English and Hindi.",
    "I'm in the CST timezone.",
    "My favorite city is Kyoto.",
    "I must keep the trip under 14 days.",
]

#: (query, predicate that must be the top hit)
LABELED_QUERIES = [
    ("what name should I call the user", "name"),
    ("where does the user live", "location"),
    ("what is the user's job", "occupation"),
    ("does she have any food allergies", "allergic_to"),
    ("what is the travel budget", "budget"),
    ("which languages does the user speak", "speaks"),
    ("what timezone for scheduling calls", "timezone"),
    ("is the user vegetarian or vegan diet", "diet"),
    ("favorite city to visit", "favorite_city"),
    ("constraints on the trip length", "must"),
    ("does the user prefer trains", "prefers"),
    ("what does the user hate", "dislikes"),
]


def make_vault(db: Path, **kw) -> AgentMemoryVault:
    llm = RuleBasedMemoryLLM()
    policy = kw.pop("policy", CompactionPolicy(context_budget_tokens=400, keep_recent_messages=4))
    return AgentMemoryVault(db, summarizer=llm, extractor=llm, config=VaultConfig(policy=policy), **kw)


async def seed_profile(vault: AgentMemoryVault, user: str = "u1", session: str = "s1") -> None:
    for turn in PROFILE_TURNS:
        await vault.observe(user, session, "user", turn)
        await vault.observe(user, session, "assistant", "Noted.")
    await vault.manager.condenser.drain()


async def test_multi_session_continuity(db_path: Path) -> None:
    first = make_vault(db_path)
    await seed_profile(first)
    await first.aclose()

    second = make_vault(db_path)  # new process, new session
    try:
        profile = second.profile("u1")
        assert profile["name"] == ["Priya Raman"]
        assert sorted(profile["allergic_to"]) == ["peanuts", "shellfish"]
        ctx = await second.build_context("u1", "s2", "any food allergies?")
        assert {sf.fact.object for sf in ctx.facts} >= {"peanuts", "shellfish"}
        assert ctx.window.messages == []  # new session starts with an empty buffer
        assert "<user_facts>" in ctx.render_memory_block()
    finally:
        await second.aclose()


async def test_facts_survive_aggressive_pruning(db_path: Path) -> None:
    policy = CompactionPolicy(context_budget_tokens=200, keep_recent_messages=2, retention="delete")
    vault = make_vault(db_path, policy=policy)
    try:
        await seed_profile(vault)
        counts = vault.store.message_counts("s1")
        assert counts["stored"] < 2 * len(PROFILE_TURNS)  # raw turns physically deleted
        assert len(vault.manager.condenser.reports) >= 1
        assert vault.profile("u1")["name"] == ["Priya Raman"]  # but facts remain
        assert len(vault.facts("u1")) >= 12
    finally:
        await vault.aclose()


async def test_compaction_trigger_through_vault(vault: AgentMemoryVault) -> None:
    trigger = vault.config.policy.trigger_tokens
    scheduled = None
    for i in range(50):
        r = await vault.observe("u1", "s1", "user", f"filler message {i} about nothing in particular")
        if r.append.compaction_scheduled:
            scheduled = r.append.context_tokens
            break
        assert r.append.context_tokens < trigger
    assert scheduled is not None and scheduled >= trigger
    await vault.manager.condenser.drain()
    assert await vault.manager.context_tokens("s1") <= vault.config.policy.target_tokens


async def test_supersession_updates_recall(vault: AgentMemoryVault) -> None:
    await vault.observe("u1", "s1", "user", "I live in Austin.")
    r = await vault.observe("u1", "s1", "user", "Actually I moved to Denver last month.")
    assert len(r.facts_removed) == 1
    hits = vault.recall("u1", "where does the user live")
    assert [h.fact.object for h in hits if h.fact.predicate == "location"] == ["denver"]


async def test_entity_retrieval_accuracy(vault: AgentMemoryVault) -> None:
    await seed_profile(vault)
    correct = 0
    misses: list[str] = []
    for query, predicate in LABELED_QUERIES:
        hits = vault.recall("u1", query, k=1)
        if hits and hits[0].fact.predicate == predicate:
            correct += 1
        else:
            misses.append(f"{query!r} -> {hits[0].fact.predicate if hits else None}")
    accuracy = correct / len(LABELED_QUERIES)
    assert accuracy >= 0.9, f"top-1 accuracy {accuracy:.0%}; misses: {misses}"


async def test_relevance_gate_returns_nothing_for_unrelated_queries(vault: AgentMemoryVault) -> None:
    await seed_profile(vault)
    for query in ["stock market news today", "quantum computing papers", "tell me a joke", "the"]:
        assert vault.recall("u1", query) == [], query


async def test_users_are_isolated(vault: AgentMemoryVault) -> None:
    await vault.observe("alice", "sa", "user", "My name is Alice.")
    await vault.observe("bob", "sb", "user", "My name is Bob.")
    assert [h.fact.object for h in vault.recall("alice", "what is the user's name")] == ["Alice"]
    assert [h.fact.object for h in vault.recall("bob", "what is the user's name")] == ["Bob"]


async def test_concurrent_writers_async_and_threads(db_path: Path) -> None:
    vault = make_vault(db_path, policy=CompactionPolicy(context_budget_tokens=100_000))
    try:
        users = [f"user{i}" for i in range(8)]

        async def converse(user: str) -> None:
            for j in range(15):
                await vault.observe(user, f"sess-{user}", "user", f"I like topic{j} for {user}.")

        errors: list[BaseException] = []

        def thread_writer(n: int) -> None:
            try:
                for j in range(25):
                    vault.remember("shared", [FactCandidate(subject="user", predicate="prefers",
                                                            object=f"t{n}-{j}", cardinality=Cardinality.MANY)])
                    vault.recall("shared", f"t{n}")
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=thread_writer, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        await asyncio.gather(*(converse(u) for u in users))
        for t in threads:
            t.join()

        assert errors == []
        for user in users:
            assert len(vault.store.live_messages(f"sess-{user}")) == 15
            assert len(vault.facts(user)) == 15
            assert vault.index.size(user) == 15
        assert len(vault.facts("shared")) == 100
        vault.index.invalidate("shared")
        assert vault.index.size("shared") == 100  # cache and DB agree after a cold reload
    finally:
        await vault.aclose()


async def test_rollback_on_injected_failure(db_path: Path) -> None:
    armed = {"checkpoint": None}

    def hook(checkpoint: str) -> None:
        if checkpoint == armed["checkpoint"]:
            raise InjectedFault(checkpoint)

    vault = make_vault(db_path, fault_hook=hook)
    try:
        await vault.observe("u1", "s1", "user", "My name is Ana and I live in Porto.")
        snapshot = (vault.store.message_counts("s1"), vault.profile("u1"), vault.index.size("u1"))
        for checkpoint in ["turn.after_message", "facts.after_upsert", "turn.after_facts", "turn.before_commit"]:
            armed["checkpoint"] = checkpoint
            with pytest.raises(InjectedFault):
                await vault.observe("u1", "s1", "user", "Actually I moved to Madrid and I'm allergic to cats.")
            armed["checkpoint"] = None
            assert (vault.store.message_counts("s1"), vault.profile("u1"), vault.index.size("u1")) == snapshot
        # The vault is still healthy after the failures.
        await vault.observe("u1", "s1", "user", "I moved to Madrid.")
        assert vault.profile("u1")["location"] == ["madrid"]
    finally:
        await vault.aclose()


class FlakyExtractor:
    async def extract_facts(self, text: str, known: Sequence[Fact]) -> list[FactCandidate]:
        raise MemoryLLMError("overloaded")


async def test_extraction_failure_degrades_gracefully(db_path: Path) -> None:
    vault = AgentMemoryVault(db_path, extractor=FlakyExtractor())
    try:
        r = await vault.observe("u1", "s1", "user", "My name is Ana.")
        assert r.extraction_error == "overloaded"
        assert r.facts_written == []
        assert len(vault.store.live_messages("s1")) == 1
    finally:
        await vault.aclose()


async def test_embedder_migration_reembeds_on_load(db_path: Path) -> None:
    old = make_vault(db_path, embedder=HashingEmbedder(dim=128))
    await old.observe("u1", "s1", "user", "I'm allergic to peanuts.")
    await old.aclose()
    new = make_vault(db_path, embedder=HashingEmbedder(dim=512))
    try:
        hits = new.recall("u1", "food allergies")
        assert [h.fact.object for h in hits] == ["peanuts"]
        rows = new.store.load_fact_rows("u1")
        assert all(r.embedder_id == "hashing-v1-512" for r in rows)
    finally:
        await new.aclose()


async def test_forget_user(vault: AgentMemoryVault) -> None:
    await seed_profile(vault)
    assert vault.forget_user("u1") > 0
    assert vault.facts("u1") == []
    assert vault.recall("u1", "what is the user's name") == []


async def test_lookup_latency_under_5ms(vault: AgentMemoryVault) -> None:
    topics = ["hiking", "jazz", "python", "sushi", "tennis", "chess", "kyoto", "opera", "ramen", "yoga"]
    batch = [
        FactCandidate(subject="user", predicate=["prefers", "visited", "owns", "plays"][i % 4],
                      object=f"{topics[i % len(topics)]} item {i}", cardinality=Cardinality.MANY)
        for i in range(1000)
    ]
    vault.remember("bench", batch)
    vault.index.warm("bench")
    queries = ["what music does the user like", "favorite food", "sports played", "cities visited"]

    def p95_of_round() -> tuple[float, float]:
        samples = []
        for i in range(400):
            t = time.perf_counter()
            vault.recall("bench", queries[i % len(queries)], k=5, min_score=0.0)
            samples.append((time.perf_counter() - t) * 1000)
        samples.sort()
        return samples[int(0.95 * len(samples))], statistics.median(samples)

    # Best of 3 rounds: shared CI runners get descheduled for whole timer ticks
    # (~4ms), which says nothing about the code. A real regression (e.g. a DB
    # hit or a Python loop over facts per query) fails all three rounds.
    rounds = [p95_of_round() for _ in range(3)]
    best_p95, best_median = min(rounds)
    assert best_p95 < 5.0, f"best p95={best_p95:.3f}ms median={best_median:.3f}ms rounds={rounds}"
