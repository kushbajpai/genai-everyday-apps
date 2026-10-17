"""Compare BM25, dense and hybrid (RRF) retrieval on the error-log corpus.

Usage:
    python labs/compare_search.py                       # all lab queries, top 3
    python labs/compare_search.py --query "ENOSPC" -k 5
    python labs/compare_search.py --embedder sentence-transformers   # needs the package
    python labs/compare_search.py --embedder voyage                  # needs VOYAGE_API_KEY
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from _bootstrap import DATA_DIR

from m03_vector_search import (
    Embedder,
    EmbeddingError,
    HashingEmbedder,
    HybridSearchConfig,
    HybridSearchEngine,
    SearchHit,
    SentenceTransformerEmbedder,
    VoyageEmbedder,
)
from m03_vector_search.dataset import load_documents

LAB_QUERIES: list[tuple[str, str]] = [
    ("exact-id", "TXN-48213-QZ"),
    ("typo", "certficate expired"),
    ("acronym", "OOM"),
    ("paraphrase", "out of memory"),
    ("negation", "connection refused"),
    ("vendor-code", "ORA-00942"),
]


def build_embedder(name: str) -> Embedder:
    if name == "hashing":
        return HashingEmbedder(dim=1024)
    if name == "sentence-transformers":
        return SentenceTransformerEmbedder()
    if name == "voyage":
        return VoyageEmbedder()
    raise ValueError(f"unknown embedder {name!r}")


def show(label: str, hits: list[SearchHit], width: int) -> None:
    print(f"  {label}")
    if not hits:
        print("    (no results)")
    for h in hits:
        extra = ""
        if label.startswith("hybrid"):
            extra = f" [bm25 #{h.sparse_rank or '-'}, dense #{h.dense_rank or '-'}]"
        print(f"    {h.rank}. {h.id} {h.score:7.4f}{extra}  {h.text[:width].rstrip()}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DATA_DIR / "error_logs.jsonl")
    parser.add_argument("--query", help="run a single query instead of the lab set")
    parser.add_argument("-k", type=int, default=3)
    parser.add_argument("--rrf-k", type=float, default=60.0)
    parser.add_argument("--embedder", choices=["hashing", "sentence-transformers", "voyage"], default="hashing")
    parser.add_argument("--width", type=int, default=70, help="truncate log text to this many chars")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if not args.data.exists():
        print(f"dataset not found: {args.data} (run python labs/generate_dataset.py)", file=sys.stderr)
        return 2
    try:
        embedder = build_embedder(args.embedder)
    except EmbeddingError as exc:
        print(f"embedder unavailable: {exc}", file=sys.stderr)
        return 2

    docs = load_documents(args.data)
    engine = HybridSearchEngine(embedder, HybridSearchConfig(rrf_k=args.rrf_k))
    engine.index(docs)
    print(f"indexed {len(engine)} docs with {args.embedder} embedder (dim={embedder.dim}), rrf_k={args.rrf_k:g}")

    queries = [("custom", args.query)] if args.query else LAB_QUERIES
    for tag, q in queries:
        print(f"\n=== [{tag}] {q!r}")
        show("BM25", engine.search_sparse(q, args.k), args.width)
        show("dense", engine.search_dense(q, args.k), args.width)
        show("hybrid (RRF)", engine.search(q, args.k), args.width)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
