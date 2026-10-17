"""Lab 6.2 - Lookup latency, transactional rollback and execution-tree resume.

    python labs/lab_reliability.py
    python labs/lab_reliability.py --facts 5000 --queries 2000

Part A seeds a user with N facts and measures warm recall latency.
Part B injects a crash in the middle of a turn's transaction and proves no
partial state (message or facts) survives, in SQLite *or* in the vector index.
Part C persists an agent execution tree, "kills" the worker, and resumes the
in-flight nodes from a fresh process.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m06_agent_memory import (  # noqa: E402
    AgentMemoryVault,
    Cardinality,
    ExecutionNode,
    FactCandidate,
    InjectedFault,
    NodeStatus,
    SQLiteMemoryStore,
)

TOPICS = ["hiking", "jazz", "python", "rust", "sushi", "tennis", "chess", "kyoto", "lisbon", "cycling",
          "sourdough", "photography", "kayaking", "espresso", "climbing", "opera", "gardening", "go", "ramen", "yoga"]
PREDICATES = ["prefers", "dislikes", "visited", "owns", "studies", "follows", "collects", "plays"]
QUERIES = ["what music does the user like", "which programming languages", "food preferences",
           "sports the user plays", "cities visited", "hobbies and collections"]


def seed(vault: AgentMemoryVault, user_id: str, n: int) -> None:
    batch: list[FactCandidate] = []
    for i in range(n):
        topic = TOPICS[i % len(TOPICS)]
        predicate = PREDICATES[(i // len(TOPICS)) % len(PREDICATES)]
        batch.append(FactCandidate(subject="user", predicate=predicate, object=f"{topic} item {i}",
                                   cardinality=Cardinality.MANY))
        if len(batch) == 500:
            vault.remember(user_id, batch)
            batch.clear()
    if batch:
        vault.remember(user_id, batch)


def part_a(db: Path, n_facts: int, n_queries: int) -> None:
    print(f"== Part A: recall latency over {n_facts} facts ==")
    vault = AgentMemoryVault(db)
    try:
        seed(vault, "bench-user", n_facts)
        vault.index.invalidate()  # force a cold load from SQLite, like a fresh process
        t0 = time.perf_counter()
        vault.index.warm("bench-user")
        print(f"cold load (SQLite -> numpy): {(time.perf_counter() - t0) * 1000:.1f} ms")
        samples: list[float] = []
        for i in range(n_queries):
            q = QUERIES[i % len(QUERIES)]
            t = time.perf_counter()
            vault.recall("bench-user", q, k=5, min_score=0.0)
            samples.append((time.perf_counter() - t) * 1000)
        samples.sort()
        p = lambda q: samples[min(len(samples) - 1, int(q * len(samples)))]  # noqa: E731
        print(f"warm recall  p50={p(0.50):.3f} ms  p95={p(0.95):.3f} ms  p99={p(0.99):.3f} ms  "
              f"mean={statistics.fmean(samples):.3f} ms")
        print(f"budget check : p95 < 5 ms -> {'PASS' if p(0.95) < 5 else 'FAIL'}")
    finally:
        asyncio.run(vault.aclose())


async def part_b(db: Path) -> None:
    print("\n== Part B: rollback on injected failure ==")
    armed = {"on": False}

    def fault_hook(checkpoint: str) -> None:
        if armed["on"] and checkpoint == "turn.after_facts":
            raise InjectedFault(f"simulated crash at {checkpoint}")

    vault = AgentMemoryVault(db, fault_hook=fault_hook)
    try:
        await vault.observe("u1", "s1", "user", "My name is Ana and I live in Porto.")
        before = (vault.store.message_counts("s1"), vault.profile("u1"), vault.index.size("u1"))
        print(f"before: messages={before[0]['stored']} facts={before[1]} indexed={before[2]}")
        armed["on"] = True
        try:
            await vault.observe("u1", "s1", "user", "Actually I moved to Madrid and I'm allergic to cats.")
        except InjectedFault as exc:
            print(f"observe raised: {exc}")
        armed["on"] = False
        after = (vault.store.message_counts("s1"), vault.profile("u1"), vault.index.size("u1"))
        print(f"after : messages={after[0]['stored']} facts={after[1]} indexed={after[2]}")
        print(f"state unchanged: {before == after}")
        hits = vault.recall("u1", "where does the user live")
        print(f"recall still says: {[f'{h.fact.predicate}={h.fact.object}' for h in hits]}")
    finally:
        await vault.aclose()


def part_c(db: Path) -> None:
    print("\n== Part C: execution tree survives a worker crash ==")
    worker1 = SQLiteMemoryStore(db)
    sid = "run-7"
    worker1.save_node(ExecutionNode(node_id="plan", session_id=sid, kind="plan", status=NodeStatus.SUCCEEDED,
                                    payload={"goal": "book a ryokan in Kyoto"}))
    worker1.save_node(ExecutionNode(node_id="search", session_id=sid, parent_id="plan", kind="tool_call",
                                    status=NodeStatus.SUCCEEDED, payload={"tool": "search_inns", "hits": 12}))
    worker1.save_node(ExecutionNode(node_id="reserve", session_id=sid, parent_id="plan", kind="tool_call",
                                    status=NodeStatus.RUNNING,
                                    payload={"tool": "reserve", "idempotency_key": "rsv-7-1"}))
    worker1.close()  # the worker dies here, mid tool call
    print("worker-1 crashed with 'reserve' RUNNING")

    worker2 = SQLiteMemoryStore(db)
    try:
        def show(node: ExecutionNode, depth: int = 0) -> None:
            print(f"  {'  ' * depth}{node.node_id:<8} {node.kind:<10} {node.status.value:<10} {node.payload}")
            for child in node.children:
                show(child, depth + 1)

        for root in worker2.load_tree(sid):
            show(root)
        for node in worker2.resumable_nodes(sid):
            key = node.payload.get("idempotency_key")
            print(f"worker-2 resumes '{node.node_id}' with idempotency_key={key}")
            worker2.update_node_status(sid, node.node_id, NodeStatus.SUCCEEDED, {"confirmation": "KY-2291"})
        print(f"resumable after recovery: {[n.node_id for n in worker2.resumable_nodes(sid)]}")
    finally:
        worker2.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--facts", type=int, default=1000)
    parser.add_argument("--queries", type=int, default=1000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.CRITICAL)
    with tempfile.TemporaryDirectory() as tmp:
        part_a(Path(tmp) / "bench.db", args.facts, args.queries)
        asyncio.run(part_b(Path(tmp) / "rollback.db"))
        part_c(Path(tmp) / "tree.db")


if __name__ == "__main__":
    main()
