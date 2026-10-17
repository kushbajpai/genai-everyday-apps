"""Measure HybridSearchEngine query latency over a synthetic 10,000-doc corpus.

Usage: python labs/benchmark_latency.py [--docs 10000] [--rounds 50]
"""

from __future__ import annotations

import argparse
import logging
import statistics
import time

from _bootstrap import SRC  # noqa: F401  (side effect: sys.path)

from m03_vector_search import HashingEmbedder, HybridSearchEngine
from m03_vector_search.dataset import generate_error_logs

QUERIES = [
    "database connection refused",
    "OOMKilled exit code 137",
    "TXN-48213-QZ",
    "certificate expired",
    "kafka leader not available",
    "no space left on device",
    "deadlock detected on ledger_entries",
    "rate limit exceeded for partner client",
]


def percentile(sorted_ms: list[float], p: float) -> float:
    idx = min(len(sorted_ms) - 1, round(p / 100 * (len(sorted_ms) - 1)))
    return sorted_ms[idx]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=int, default=10_000)
    parser.add_argument("--rounds", type=int, default=50)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    docs = [r.to_document() for r in generate_error_logs(args.docs, seed=11)]
    engine = HybridSearchEngine(HashingEmbedder(dim=1024))
    t0 = time.perf_counter()
    engine.index(docs)
    build_s = time.perf_counter() - t0
    print(f"corpus: {len(engine)} docs | build: {build_s:.1f}s (embedding + BM25)")

    for q in QUERIES:  # warm-up: token-feature caches, allocator
        engine.search(q)
    samples: list[float] = []
    for _ in range(args.rounds):
        for q in QUERIES:
            t = time.perf_counter()
            engine.search(q, top_k=10)
            samples.append((time.perf_counter() - t) * 1000)
    samples.sort()
    print(f"queries: {len(samples)}")
    print(
        f"latency ms  p50={percentile(samples, 50):.2f}  p95={percentile(samples, 95):.2f}  "
        f"p99={percentile(samples, 99):.2f}  mean={statistics.fmean(samples):.2f}"
    )
    verdict = "PASS" if percentile(samples, 95) < 10.0 else "FAIL"
    print(f"budget: p95 < 10 ms -> {verdict}")


if __name__ == "__main__":
    main()
