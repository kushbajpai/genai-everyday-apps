"""Ragas-style metrics: faithfulness, answer relevance, context relevance, triangulation."""

from __future__ import annotations

import pytest

from m04_enterprise_rag.chunking import MarkdownStructureChunker
from m04_enterprise_rag.embeddings import HashingEmbedder
from m04_enterprise_rag.errors import LLMError
from m04_enterprise_rag.evaluation import (
    EvalSample,
    RagasEvaluator,
    SyntheticTestsetGenerator,
    triangulate,
)
from m04_enterprise_rag.heuristic_llm import HeuristicLLM
from m04_enterprise_rag.judges import LexicalEntailmentJudge, LLMEntailmentJudge
from m04_enterprise_rag.llm import ScriptedLLM
from m04_enterprise_rag.models import Document
from m04_enterprise_rag.schemas import (
    ClaimVerdict,
    ClaimVerdicts,
    ContextVerdict,
    ContextVerdicts,
    ExtractedClaims,
    GeneratedQuestions,
)

CONTEXT = "Cash withdrawals are limited to $300 per trip. Receipts are required above $25."


def test_faithfulness_is_supported_over_total_with_scripted_judge() -> None:
    llm = ScriptedLLM(
        [
            ExtractedClaims(claims=["Cash withdrawals are limited to $300 per trip.", "Withdrawals need VP approval."]),
            ClaimVerdicts(
                verdicts=[
                    ClaimVerdict(index=0, verdict="supported", reason="stated"),
                    ClaimVerdict(index=1, verdict="not_supported", reason="not in context"),
                ]
            ),
        ]
    )
    ev = RagasEvaluator(llm, HashingEmbedder())
    score, claims = ev.faithfulness("limit?", "Limited to $300 [1]. VP approval needed.", [CONTEXT])
    assert score == 0.5
    assert [c.supported for c in claims] == [True, False]
    assert "<claim index=\"1\">Withdrawals need VP approval.</claim>" in llm.calls[1].prompt


def test_llm_judge_treats_missing_verdicts_as_unsupported() -> None:
    llm = ScriptedLLM([ClaimVerdicts(verdicts=[ClaimVerdict(index=0, verdict="supported", reason="ok"), ClaimVerdict(index=7, verdict="supported", reason="bogus")])])
    out = LLMEntailmentJudge(llm).verify(["a claim", "another claim"], CONTEXT)
    assert [o.supported for o in out] == [True, False]
    assert out[1].reason == "judge omitted this claim"


def test_llm_judge_failure_is_conservative() -> None:
    out = LLMEntailmentJudge(ScriptedLLM([LLMError("down")])).verify(["x"], CONTEXT)
    assert out[0].supported is False


def test_lexical_judge_numeric_rule() -> None:
    judge = LexicalEntailmentJudge()
    assert judge.judge_one("Cash withdrawals are limited to $300 per trip", CONTEXT).supported
    wrong = judge.judge_one("Cash withdrawals are limited to $500 per trip", CONTEXT)
    assert not wrong.supported and "500" in wrong.reason


def test_answer_relevance_noncommittal_is_zero() -> None:
    llm = ScriptedLLM([GeneratedQuestions(questions=["What is the limit?"], noncommittal=True)])
    score, _ = RagasEvaluator(llm, HashingEmbedder()).answer_relevance("What is the limit?", "I don't know.")
    assert score == 0.0


def test_answer_relevance_uses_embedding_similarity() -> None:
    emb = HashingEmbedder()
    on_topic = ScriptedLLM([GeneratedQuestions(questions=["What is the cash withdrawal limit per trip?"] * 3, noncommittal=False)])
    off_topic = ScriptedLLM([GeneratedQuestions(questions=["Who approves conference registration?"] * 3, noncommittal=False)])
    q = "What is the cash withdrawal limit per trip?"
    high, _ = RagasEvaluator(on_topic, emb).answer_relevance(q, "Limited to $300 per trip.")
    low, _ = RagasEvaluator(off_topic, emb).answer_relevance(q, "Department head approves.")
    assert high == pytest.approx(1.0, abs=1e-4) and low < 0.3


def test_context_relevance_fraction() -> None:
    llm = ScriptedLLM([ContextVerdicts(verdicts=[ContextVerdict(source_id="ctx-0", relevant=True), ContextVerdict(source_id="ctx-1", relevant=False)])])
    assert RagasEvaluator(llm, HashingEmbedder()).context_relevance("q", ["a", "b"]) == 0.5


def test_refused_sample_has_undefined_generation_metrics() -> None:
    ev = RagasEvaluator(HeuristicLLM(), HashingEmbedder())
    s = ev.evaluate(EvalSample(question="parental leave?", answer="I can't answer.", contexts=[CONTEXT], refused=True))
    assert s.refused and s.faithfulness is None and s.answer_relevance is None and s.diagnosis == ["refused"]


def test_heuristic_end_to_end_scores_hallucination_lower() -> None:
    ev = RagasEvaluator(HeuristicLLM(), HashingEmbedder())
    q = "What is the cash withdrawal limit per trip?"
    grounded = ev.evaluate(EvalSample(question=q, answer="Cash withdrawals are limited to $300 per trip. [1]", contexts=[CONTEXT]))
    hallucinated = ev.evaluate(
        EvalSample(question=q, answer="Cash withdrawals are limited to $900 per trip. Lounge access is free.", contexts=[CONTEXT])
    )
    assert grounded.faithfulness == 1.0
    assert hallucinated.faithfulness is not None and hallucinated.faithfulness < 0.5
    assert any(d.startswith("generation") for d in hallucinated.diagnosis)


@pytest.mark.parametrize(
    ("faith", "ans", "ctx", "expected"),
    [
        (1.0, 0.9, 0.9, "healthy"),
        (0.4, 0.9, 0.9, "generation"),
        (0.4, 0.9, 0.2, "retrieval"),
        (1.0, 0.1, 0.9, "answering"),
    ],
)
def test_triangulate(faith: float, ans: float, ctx: float, expected: str) -> None:
    assert triangulate(faith, ans, ctx)[0].startswith(expected)


def test_dataset_report_aggregates() -> None:
    ev = RagasEvaluator(HeuristicLLM(), HashingEmbedder())
    samples = [
        EvalSample(question="cash withdrawal limit?", answer="Cash withdrawals are limited to $300 per trip.", contexts=[CONTEXT],
                   expected_chunk_id="a", retrieved_chunk_ids=["a"]),
        EvalSample(question="parental leave?", answer="no", contexts=[CONTEXT], refused=True,
                   expected_chunk_id="b", retrieved_chunk_ids=[]),
    ]
    report = ev.evaluate_dataset(samples)
    assert report.retrieval_hit_rate == 0.5 and report.refusal_rate == 0.5
    assert report.mean_faithfulness == 1.0
    assert report.diagnosis_counts["refused"] == 1


def test_synthetic_testset_is_grounded_and_deterministic(policy_doc: Document) -> None:
    chunks = MarkdownStructureChunker().split(policy_doc)
    gen = SyntheticTestsetGenerator(HeuristicLLM())
    a, b = gen.generate(chunks, n=6, seed=3), gen.generate(chunks, n=6, seed=3)
    assert [c.question for c in a] == [c.question for c in b] and len(a) == 6
    by_id = {c.id: c for c in chunks}
    judge = LexicalEntailmentJudge()
    for case in a:
        assert judge.judge_one(case.ground_truth, by_id[case.source_chunk_id].text).supported
