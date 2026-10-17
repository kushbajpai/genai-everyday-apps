"""Lab 3 - Synthetic test set + RAG-triad (Ragas-style) evaluation, fixed vs structure chunking.

    python labs/lab03_ragas_triangulation.py            # offline heuristic judges
    python labs/lab03_ragas_triangulation.py --live     # Claude generates the test set and judges
"""

from __future__ import annotations

import argparse

from _bootstrap import POLICY_PATH, configure_logging

from m04_enterprise_rag.chunking import (
    Chunker,
    FixedSizeChunker,
    MarkdownStructureChunker,
)
from m04_enterprise_rag.enterprise import EnterpriseRAGConfig, EnterpriseRAGPipeline
from m04_enterprise_rag.evaluation import (
    EvalReport,
    EvalSample,
    RagasEvaluator,
    SyntheticTestsetGenerator,
)
from m04_enterprise_rag.factory import build_components
from m04_enterprise_rag.ingestion import load_markdown
from m04_enterprise_rag.judges import LexicalEntailmentJudge
from m04_enterprise_rag.llm import AnthropicLLM


def fmt(value: float | None) -> str:
    return "  n/a" if value is None else f"{value:5.3f}"


def run(chunker: Chunker, live: bool, n_cases: int, seed: int) -> EvalReport:
    parts = build_components(live=live, store="memory")
    document = load_markdown(POLICY_PATH, doc_id="fin-pol-014")
    # The test set is ALWAYS generated from structure-aware chunks so both pipelines face the same exam.
    gold_chunks = MarkdownStructureChunker().split(document)
    cases = SyntheticTestsetGenerator(parts.llm).generate(gold_chunks, n=n_cases, seed=seed)

    pipeline = EnterpriseRAGPipeline(
        embedder=parts.embedder,
        store=parts.store,
        reranker=parts.reranker,
        llm=parts.llm,
        chunker=chunker,
        config=EnterpriseRAGConfig(top_n=3),
    )
    pipeline.ingest([document])
    judge = LexicalEntailmentJudge()
    samples: list[EvalSample] = []
    for case in cases:
        response = pipeline.answer(case.question)
        # Chunk ids differ between chunkers, so a retrieval "hit" means: some retrieved chunk
        # lexically entails the ground-truth answer (it carries the evidence, whatever its id).
        hit = any(judge.judge_one(case.ground_truth, c.chunk.text).supported for c in response.context)
        samples.append(
            EvalSample(
                question=case.question,
                answer=response.answer,
                contexts=[c.chunk.text for c in response.context],
                refused=response.refused,
                ground_truth=case.ground_truth,
                expected_chunk_id=case.source_chunk_id,
                retrieved_chunk_ids=[case.source_chunk_id] if hit else [],
            )
        )
    report = RagasEvaluator(parts.llm, parts.embedder).evaluate_dataset(samples)
    if isinstance(parts.llm, AnthropicLLM):
        print(f"   [{chunker.name}] Claude cost so far: ~${parts.llm.usage.cost_usd:.4f}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--cases", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--show", type=int, default=3, help="per-sample rows to print per strategy")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    configure_logging(args.verbose)

    print(f"{'strategy':<10} {'hit':>5} {'refuse':>6} {'faith':>5} {'ans_rel':>7} {'ctx_rel':>7}  diagnosis")
    reports = {}
    for chunker in (FixedSizeChunker(chunk_size=500), MarkdownStructureChunker()):
        report = run(chunker, args.live, args.cases, args.seed)
        reports[chunker.name] = report
        print(
            f"{chunker.name:<10} {fmt(report.retrieval_hit_rate)} {report.refusal_rate:6.2f} "
            f"{fmt(report.mean_faithfulness)} {fmt(report.mean_answer_relevance):>7} "
            f"{fmt(report.mean_context_relevance):>7}  {report.diagnosis_counts}"
        )
    for name, report in reports.items():
        print(f"\n== {name}: first {args.show} samples ==")
        for s in report.samples[: args.show]:
            print(f"Q: {s.question}")
            print(
                f"   faith={fmt(s.faithfulness)} ans_rel={fmt(s.answer_relevance)} "
                f"ctx_rel={fmt(s.context_relevance)} hit={s.retrieval_hit} -> {s.diagnosis[0]}"
            )


if __name__ == "__main__":
    main()
