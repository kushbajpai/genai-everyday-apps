"""SQLiteMemoryStore: durability, isolation, concurrency, rollback, execution trees."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import pytest

from m06_agent_memory import (
    Cardinality,
    ConcurrentCompactionError,
    ExecutionNode,
    FactCandidate,
    InjectedFault,
    NodeStatus,
    SQLiteMemoryStore,
    StoreError,
)


def test_rejects_in_memory_database() -> None:
    with pytest.raises(ValueError):
        SQLiteMemoryStore(":memory:")


def test_wal_mode_and_foreign_keys(store: SQLiteMemoryStore) -> None:
    conn = store._connect()
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_append_and_read_live_buffer(store: SQLiteMemoryStore) -> None:
    store.append_message("s1", "u1", "user", "hello", 5)
    store.append_message("s1", "u1", "assistant", "hi!", 5)
    live = store.live_messages("s1")
    assert [m.role for m in live] == ["user", "assistant"]
    assert live[0].id is not None and live[0].id < live[1].id
    assert store.session_owner("s1") == "u1"


def test_session_cannot_be_hijacked_by_other_user(store: SQLiteMemoryStore) -> None:
    store.append_message("s1", "alice", "user", "hello", 5)
    with pytest.raises(StoreError):
        store.append_message("s1", "mallory", "user", "hi", 5)
    assert len(store.live_messages("s1")) == 1


def test_invalid_role_is_rejected_and_rolled_back(store: SQLiteMemoryStore) -> None:
    with pytest.raises(StoreError):
        store.append_message("s1", "u1", "robot", "x", 1)  # type: ignore[arg-type]
    assert store.live_messages("s1") == []
    assert store.session_owner("s1") is None  # the session insert was rolled back too


def test_nested_transaction_is_rejected(store: SQLiteMemoryStore) -> None:
    with pytest.raises(StoreError, match="nested"):
        with store.transaction("outer"):
            with store.transaction("inner"):
                pass


def test_fault_hook_rolls_back_whole_turn(db_path: Path) -> None:
    def hook(checkpoint: str) -> None:
        if checkpoint == "turn.after_facts":
            raise InjectedFault(checkpoint)

    s = SQLiteMemoryStore(db_path, fault_hook=hook)
    try:
        cand = FactCandidate(subject="user", predicate="name", object="Ana", cardinality=Cardinality.ONE)
        with pytest.raises(InjectedFault):
            s.commit_turn("s1", "u1", "user", "my name is Ana", 6, candidates=[cand])
        assert s.live_messages("s1") == []
        assert s.get_facts("u1") == []
    finally:
        s.close()


def test_cardinality_one_supersedes_and_records_history(store: SQLiteMemoryStore) -> None:
    one = lambda obj: FactCandidate(subject="user", predicate="location", object=obj, cardinality=Cardinality.ONE)  # noqa: E731
    store.upsert_facts("u1", [one("Austin")])
    result = store.upsert_facts("u1", [one("Denver")])
    facts = store.get_facts("u1")
    assert [f.object for f in facts] == ["Denver"]
    assert len(result.removed_ids) == 1
    history = store.fact_history("u1")
    assert history[0]["old_object"] == "Austin" and history[0]["new_object"] == "Denver"


def test_cardinality_many_accumulates_and_dedupes_case_insensitively(store: SQLiteMemoryStore) -> None:
    many = lambda obj: FactCandidate(subject="user", predicate="prefers", object=obj, cardinality=Cardinality.MANY)  # noqa: E731
    store.upsert_facts("u1", [many("Trains"), many("hiking")])
    store.upsert_facts("u1", [many("trains")])
    assert sorted(f.object.lower() for f in store.get_facts("u1")) == ["hiking", "trains"]


def test_concurrent_writers_from_many_threads(store: SQLiteMemoryStore) -> None:
    n_threads, per_thread = 8, 50
    errors: list[BaseException] = []
    barrier = threading.Barrier(n_threads)

    def writer(t: int) -> None:
        try:
            barrier.wait()
            for i in range(per_thread):
                store.append_message(f"s{t}", f"u{t}", "user", f"thread {t} message {i}", 6)
                store.upsert_facts(
                    f"u{t}",
                    [FactCandidate(subject="user", predicate="prefers", object=f"item {i}", cardinality=Cardinality.MANY)],
                )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(t,)) for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    for t in range(n_threads):
        assert len(store.live_messages(f"s{t}")) == per_thread
        assert len(store.get_facts(f"u{t}")) == per_thread


def test_second_store_instance_sees_committed_data(db_path: Path) -> None:
    a = SQLiteMemoryStore(db_path)
    b = SQLiteMemoryStore(db_path)
    try:
        a.append_message("s1", "u1", "user", "persist me", 5)
        assert [m.content for m in b.live_messages("s1")] == ["persist me"]
    finally:
        a.close()
        b.close()


def test_compaction_commit_archives_and_optimistic_lock(store: SQLiteMemoryStore) -> None:
    ids = [store.append_message("s1", "u1", "user", f"m{i}", 5).id for i in range(6)]
    summary = store.commit_compaction(
        "s1", expected_summary_id=None, content="sum", tokens=3, level=0, through_message_id=ids[3]
    )
    live = store.live_messages("s1")
    assert [m.id for m in live] == ids[4:]
    assert store.message_counts("s1") == {"stored": 6, "live": 2, "archived": 4, "summaries": 1}
    with pytest.raises(ConcurrentCompactionError):
        store.commit_compaction(
            "s1", expected_summary_id=None, content="stale", tokens=3, level=0, through_message_id=ids[5]
        )
    assert store.latest_summary("s1") == summary


def test_compaction_delete_retention(store: SQLiteMemoryStore) -> None:
    ids = [store.append_message("s1", "u1", "user", f"m{i}", 5).id for i in range(4)]
    store.commit_compaction(
        "s1", expected_summary_id=None, content="sum", tokens=3, level=0,
        through_message_id=ids[1], retention="delete",
    )
    assert store.message_counts("s1")["stored"] == 2


def test_compaction_fault_leaves_buffer_intact(db_path: Path) -> None:
    def hook(checkpoint: str) -> None:
        if checkpoint == "compaction.after_prune":
            raise InjectedFault(checkpoint)

    s = SQLiteMemoryStore(db_path, fault_hook=hook)
    try:
        ids = [s.append_message("s1", "u1", "user", f"m{i}", 5).id for i in range(4)]
        with pytest.raises(InjectedFault):
            s.commit_compaction("s1", expected_summary_id=None, content="x", tokens=1, level=0,
                                through_message_id=ids[2])
        assert s.latest_summary("s1") is None
        assert len(s.live_messages("s1")) == 4
    finally:
        s.close()


def test_execution_tree_roundtrip_and_resume(db_path: Path) -> None:
    w1 = SQLiteMemoryStore(db_path)
    w1.save_node(ExecutionNode(node_id="root", session_id="r", kind="plan", status=NodeStatus.SUCCEEDED))
    w1.save_node(ExecutionNode(node_id="a", session_id="r", parent_id="root", kind="tool_call",
                               status=NodeStatus.SUCCEEDED, payload={"x": 1}))
    w1.save_node(ExecutionNode(node_id="b", session_id="r", parent_id="root", kind="tool_call",
                               status=NodeStatus.RUNNING))
    with pytest.raises(StoreError):
        w1.save_node(ExecutionNode(node_id="orphan", session_id="r", parent_id="missing", kind="x"))
    w1.close()

    w2 = SQLiteMemoryStore(db_path)
    try:
        roots = w2.load_tree("r")
        assert [r.node_id for r in roots] == ["root"]
        assert [c.node_id for c in roots[0].children] == ["a", "b"]
        assert roots[0].children[0].payload == {"x": 1}
        assert [n.node_id for n in w2.resumable_nodes("r")] == ["b"]
        w2.update_node_status("r", "b", NodeStatus.SUCCEEDED, {"done": True})
        assert w2.resumable_nodes("r") == []
    finally:
        w2.close()


def test_forget_user_erases_everything(store: SQLiteMemoryStore) -> None:
    store.append_message("s1", "u1", "user", "hi", 3)
    store.upsert_facts("u1", [FactCandidate(subject="user", predicate="name", object="Ana", cardinality=Cardinality.ONE)])
    store.append_message("s2", "u2", "user", "other user", 3)
    assert store.forget_user("u1") > 0
    assert store.get_facts("u1") == []
    assert store.live_messages("s1") == []
    assert len(store.live_messages("s2")) == 1


def test_refuses_newer_schema(db_path: Path) -> None:
    SQLiteMemoryStore(db_path).close()
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE meta SET value = '999' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()
    with pytest.raises(StoreError, match="newer"):
        SQLiteMemoryStore(db_path)


def test_closed_store_raises(db_path: Path) -> None:
    s = SQLiteMemoryStore(db_path)
    s.close()
    with pytest.raises(StoreError):
        s.append_message("s", "u", "user", "x", 1)
