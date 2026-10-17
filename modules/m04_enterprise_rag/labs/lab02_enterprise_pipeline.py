"""Lab 2 - Run the EnterpriseRAGPipeline (HyDE + Chroma + re-rank + verified citations).

    python labs/lab02_enterprise_pipeline.py                    # offline: HeuristicLLM + lexical reranker
    python labs/lab02_enterprise_pipeline.py --live             # Claude claude-opus-5-5 (needs ANTHROPIC_API_KEY)
    python labs/lab02_enterprise_pipeline.py --reranker bge     # real cross-encoder (downloads a model)
    python labs/lab02_enterprise_pipeline.py -q "Your question"
"""

from __future__ import annotations

import argparse

from _bootstrap import POLICY_PATH, configure_logging

from m04_enterprise_rag.enterprise import (
    EnterpriseRAGConfig,
    EnterpriseRAGPipeline,
    EnterpriseRAGResponse,
)
from m04_enterprise_rag.factory import build_components
from m04_enterprise_rag.ingestion import load_markdown
from m04_enterprise_rag.llm import AnthropicLLM

DEFAULT_QUESTIONS = [
    "Who must approve a single lodging booking above $5,000?",
    "What is the maximum per trip I can claim for cycling to a client site on an e-bike?",
    "Does the 15 percent extended stay lodging reduction apply in Tier 1 cities?",
    "What is the parental leave policy?",
]


def print_response(r: EnterpriseRAGResponse) -> None:
    print(f"\nQ: {r.question}")
    t = r.transformation
    if t.hypothetical_documents:
        print(f"   HyDE passage: {t.hypothetical_documents[0][:110]}...")
    elif t.fallback_reason:
        print(f"   query rewrite fell back to identity: {t.fallback_reason}")
    print("   context (rerank order):")
    for c in r.context[:3]:
        print(f"     #{c.rank} (vector #{c.vector_rank}) rerank={c.rerank_score:.3f} {c.chunk.id} [{c.chunk.section}]")
    status = f"REFUSED ({r.refusal_reason.value})" if r.refused and r.refusal_reason else "ANSWERED"
    print(f"   {status}  confidence={r.confidence:.3f}  top_relevance={r.diagnostics.get('top_relevance', 0):.3f}")
    print(f"A: {r.answer}")
    for c in r.citations:
        print(f"   [{c.marker}] {c.chunk_id} ({c.section})")
    for d in r.dropped_claims:
        print(f"   dropped unsupported claim: {d.text[:90]!r} ({d.reason})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="use Claude instead of the offline HeuristicLLM")
    parser.add_argument("--reranker", choices=["lexical", "bge", "cohere"], default="lexical")
    parser.add_argument("--store", choices=["chroma", "memory"], default="chroma")
    parser.add_argument("--persist", default=None, help="directory for a persistent Chroma index")
    parser.add_argument("--min-relevance", type=float, default=0.45)
    parser.add_argument("-q", "--question", action="append", help="ask your own question (repeatable)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    configure_logging(args.verbose)

    parts = build_components(live=args.live, store=args.store, reranker=args.reranker, persist_directory=args.persist)
    pipeline = EnterpriseRAGPipeline(
        embedder=parts.embedder,
        store=parts.store,
        reranker=parts.reranker,
        llm=parts.llm,
        config=EnterpriseRAGConfig(min_relevance=args.min_relevance),
    )
    report = pipeline.ingest([load_markdown(POLICY_PATH, doc_id="fin-pol-014")])
    print(f"mode={parts.mode} store={args.store} reranker={args.reranker}")
    print(f"ingested {report.chunks_written} chunks {report.chunks_by_kind}")

    for question in args.question or DEFAULT_QUESTIONS:
        print_response(pipeline.answer(question))

    if isinstance(parts.llm, AnthropicLLM):
        u = parts.llm.usage
        print(f"\nClaude usage: {u.calls} calls, {u.input_tokens} in / {u.output_tokens} out tokens, ~${u.cost_usd:.4f}")


if __name__ == "__main__":
    main()
