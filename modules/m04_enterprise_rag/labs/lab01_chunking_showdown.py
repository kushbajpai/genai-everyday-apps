"""Lab 1 - Prove that naive chunking breaks tables and orphans footnotes.

Ingests the Aldermoor travel policy with four chunkers, shows concrete
failures, and measures retrieval hit-rate@k on 16 probes.

    python labs/lab01_chunking_showdown.py              # in-memory store
    python labs/lab01_chunking_showdown.py --store chroma
"""

from __future__ import annotations

import argparse

from _bootstrap import POLICY_PATH, PROBES_PATH, configure_logging

from m04_enterprise_rag.chunking import (
    Chunker,
    FixedSizeChunker,
    MarkdownStructureChunker,
    RecursiveCharacterChunker,
    SemanticChunker,
)
from m04_enterprise_rag.embeddings import HashingEmbedder
from m04_enterprise_rag.ingestion import load_markdown
from m04_enterprise_rag.models import Chunk
from m04_enterprise_rag.rerank import LexicalCrossScorer
from m04_enterprise_rag.retrieval_eval import (
    load_probes,
    measure_hit_rate,
    oracle_hit_rate,
)
from m04_enterprise_rag.vectorstore import (
    ChromaVectorStore,
    InMemoryVectorStore,
    VectorStore,
)


def show(title: str, chunk: Chunk | None, limit: int = 420) -> None:
    print(f"\n--- {title} ---")
    if chunk is None:
        print("(none)")
        return
    body = chunk.text if len(chunk.text) <= limit else chunk.text[:limit] + " [...]"
    print(f"[{chunk.id}] kind={chunk.kind} section={chunk.section!r}\n{body}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", choices=["memory", "chroma"], default="memory")
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    configure_logging(args.verbose)

    document = load_markdown(POLICY_PATH, doc_id="fin-pol-014")
    probes = load_probes(PROBES_PATH)
    embedder = HashingEmbedder()
    chunkers: list[Chunker] = [
        FixedSizeChunker(chunk_size=args.chunk_size, overlap=0),
        RecursiveCharacterChunker(chunk_size=args.chunk_size, overlap=50),
        SemanticChunker(embedder, breakpoint_percentile=80.0),
        MarkdownStructureChunker(max_chars=1500),
    ]
    print(f"Document: {document.title} ({len(document.text):,} chars), {len(probes)} probes")

    # Step 1: look at the failure modes with your own eyes.
    fixed = chunkers[0].split(document)
    structure = chunkers[3].split(document)
    show(
        "FIXED: chunk holding the 'Electric car' row (where is the header row?)",
        next((c for c in fixed if "<td>Electric car</td>" in c.text), None),
    )
    show(
        "FIXED: chunk holding the 'Above $5,000' lodging approval row",
        next((c for c in fixed if "| Above $5,000 |" in c.text), None),
        260,
    )
    show(
        "FIXED: chunk holding footnote [^2] (what does it qualify?)",
        next((c for c in fixed if "[^2]: The M&I allowance" in c.text), None),
    )
    show("STRUCTURE: per-diem table chunk", next((c for c in structure if "| Tier 1 |" in c.text), None), 1400)
    show("STRUCTURE: mileage table chunk", next((c for c in structure if "Electric car" in c.text), None), 380)

    # Step 2: measure.
    print("\nstrategy    chunks  oracle  hit@1(vec)  hit@1(rerank)  hit@3(rerank)  table  footnote  prose")
    reranker = LexicalCrossScorer()
    for chunker in chunkers:
        store: VectorStore = (
            ChromaVectorStore() if args.store == "chroma" else InMemoryVectorStore(embedder.dimension)
        )
        chunks = chunker.split(document)
        h1_vec = measure_hit_rate(document, chunker, embedder, probes, k=1, reranker=None, store=store)
        h1_rr = measure_hit_rate(document, chunker, embedder, probes, k=1, reranker=reranker, store=store)
        h3 = measure_hit_rate(document, chunker, embedder, probes, k=3, reranker=reranker, store=store)
        cat = h3.by_category
        print(
            f"{chunker.name:<10} {len(chunks):>6}  {oracle_hit_rate(chunks, probes):>6.3f}  "
            f"{h1_vec.hit_rate:>10.3f}  {h1_rr.hit_rate:>13.3f}  {h3.hit_rate:>13.3f}  "
            f"{cat.get('table', 0):>5.2f}  {cat.get('footnote', 0):>8.2f}  {cat.get('prose', 0):>5.2f}"
        )
        if chunker.name == "fixed":
            misses = [o.probe_id for o in h3.outcomes if not o.hit]
            print(f"           fixed misses@3: {', '.join(misses)}")


if __name__ == "__main__":
    main()
