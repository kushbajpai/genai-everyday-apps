"""Benchmark harness for the assignment: citation accuracy, refusal/fallback, re-ranking order."""

from __future__ import annotations

import pytest

from m04_enterprise_rag.embeddings import HashingEmbedder
from m04_enterprise_rag.enterprise import (
    EnterpriseRAGConfig,
    EnterpriseRAGPipeline,
    EnterpriseRAGResponse,
)
from m04_enterprise_rag.errors import LLMError
from m04_enterprise_rag.heuristic_llm import HeuristicLLM
from m04_enterprise_rag.judges import LexicalEntailmentJudge
from m04_enterprise_rag.llm import ScriptedLLM
from m04_enterprise_rag.models import Document, RefusalReason
from m04_enterprise_rag.rerank import LexicalCrossScorer
from m04_enterprise_rag.schemas import CitedAnswer, CitedClaim, HypotheticalDocuments
from m04_enterprise_rag.vectorstore import InMemoryVectorStore

PER_DIEM = "fin-pol-014#structure-007"
MILEAGE = "fin-pol-014#structure-005"
APPROVALS = "fin-pol-014#structure-010"


def build(llm, doc: Document, config: EnterpriseRAGConfig | None = None) -> EnterpriseRAGPipeline:
    emb = HashingEmbedder()
    pipeline = EnterpriseRAGPipeline(
        embedder=emb,
        store=InMemoryVectorStore(emb.dimension),
        reranker=LexicalCrossScorer(),
        llm=llm,
        config=config,
    )
    pipeline.ingest([doc])
    return pipeline


def hyde(text: str = "The lodging cap per night for Tier 1 cities is set by grade band.") -> HypotheticalDocuments:
    return HypotheticalDocuments(passages=[text])


def assert_citations_valid(response: EnterpriseRAGResponse, pipeline: EnterpriseRAGPipeline) -> None:
    """Every cited chunk exists in the store, was in the context, and supports its claim."""
    judge = LexicalEntailmentJudge()
    context_ids = {c.chunk.id for c in response.context}
    for claim in response.claims:
        assert claim.chunk_ids, "claim without citation"
        stored = pipeline.store.get(claim.chunk_ids)
        assert [c.id for c in stored] == claim.chunk_ids, "cited chunk missing from the store"
        assert set(claim.chunk_ids) <= context_ids
        evidence = "\n".join(c.text for c in stored)
        assert judge.judge_one(claim.text, evidence).supported, f"citation does not support: {claim.text}"
    markers = {c.marker: c.chunk_id for c in response.citations}
    for claim in response.claims:
        assert [markers[m] for m in claim.markers] == claim.chunk_ids
        for m in claim.markers:
            assert f"[{m}]" in response.answer


# ---- citation accuracy ------------------------------------------------------------------


def test_scripted_answer_with_valid_citation(policy_doc: Document) -> None:
    llm = ScriptedLLM(
        [
            hyde(),
            CitedAnswer(
                answerable=True,
                claims=[CitedClaim(text="In Tier 1 cities the Lodging cap G7-G9 is $325 per night.", chunk_ids=[PER_DIEM])],
                insufficient_context_reason="",
            ),
        ]
    )
    pipeline = build(llm, policy_doc)
    r = pipeline.answer("What is the nightly lodging cap for a G7-G9 employee in a Tier 1 city such as London?")
    assert not r.refused and r.refusal_reason is None
    assert r.answer == "In Tier 1 cities the Lodging cap G7-G9 is $325 per night. [1]"
    assert r.citations[0].chunk_id == PER_DIEM and r.citations[0].marker == 1
    assert_citations_valid(r, pipeline)
    assert 0.5 <= r.confidence <= 1.0
    # the answer prompt shows real chunk ids so citations are resolvable
    assert f'<source id="{PER_DIEM}"' in llm.calls[1].prompt
    assert llm.calls[0].schema == "HypotheticalDocuments" and llm.calls[1].schema == "CitedAnswer"


def test_hallucinated_chunk_id_is_stripped(policy_doc: Document) -> None:
    llm = ScriptedLLM(
        [
            hyde(),
            CitedAnswer(
                answerable=True,
                claims=[
                    CitedClaim(
                        text="In Tier 1 cities the Lodging cap G7-G9 is $325.",
                        chunk_ids=["fin-pol-014#structure-999", PER_DIEM],
                    )
                ],
                insufficient_context_reason="",
            ),
        ]
    )
    pipeline = build(llm, policy_doc)
    r = pipeline.answer("What is the nightly lodging cap for a G7-G9 employee in a Tier 1 city such as London?")
    assert not r.refused
    assert r.claims[0].chunk_ids == [PER_DIEM]
    assert r.claims[0].rejected_chunk_ids == ["fin-pol-014#structure-999"]
    assert_citations_valid(r, pipeline)


def test_unsupported_claim_is_dropped_and_lowers_confidence(policy_doc: Document) -> None:
    good = CitedClaim(text="In Tier 1 cities the Lodging cap G7-G9 is $325.", chunk_ids=[PER_DIEM])
    wrong_number = CitedClaim(text="In Tier 1 cities the Lodging cap G7-G9 is $375.", chunk_ids=[PER_DIEM])
    q = "What is the nightly lodging cap for a G7-G9 employee in a Tier 1 city such as London?"
    clean = build(ScriptedLLM([hyde(), CitedAnswer(answerable=True, claims=[good], insufficient_context_reason="")]), policy_doc)
    mixed_llm = ScriptedLLM([hyde(), CitedAnswer(answerable=True, claims=[good, wrong_number], insufficient_context_reason="")])
    mixed = build(mixed_llm, policy_doc)
    r_clean, r_mixed = clean.answer(q), mixed.answer(q)
    assert not r_mixed.refused
    assert [c.text for c in r_mixed.claims] == [good.text]
    assert [c.text for c in r_mixed.dropped_claims] == [wrong_number.text]
    assert "375" in r_mixed.dropped_claims[0].reason
    assert "$375" not in r_mixed.answer
    assert r_mixed.confidence < r_clean.confidence
    assert r_mixed.diagnostics["support_ratio"] == 0.5


def test_citation_to_wrong_chunk_is_rejected(policy_doc: Document) -> None:
    # The claim is true, but it cites the mileage table, which does not state it.
    claim = CitedClaim(text="In Tier 1 cities the Lodging cap G7-G9 is $325.", chunk_ids=[MILEAGE])
    llm = ScriptedLLM([hyde(), CitedAnswer(answerable=True, claims=[claim], insufficient_context_reason="")])
    pipeline = build(llm, policy_doc, EnterpriseRAGConfig(min_chunk_relevance=0.0, relative_chunk_cutoff=0.0, top_n=20))
    r = pipeline.answer("What is the nightly lodging cap for a G7-G9 employee in a Tier 1 city such as London?")
    assert r.refused and r.refusal_reason is RefusalReason.UNSUPPORTED_ANSWER
    assert r.claims == [] and r.dropped_claims[0].chunk_ids == [MILEAGE]


@pytest.mark.parametrize(
    "question",
    [
        "What is the mileage rate per km for an electric car?",
        "Who must approve a single lodging booking above $5,000?",
        "Does the 15 percent extended stay lodging reduction apply in Tier 1 cities?",
        "What is the cash withdrawal limit on the corporate card per trip?",
        "How much of a client entertainment bill can be alcohol?",
    ],
)
def test_offline_end_to_end_citations_are_accurate(policy_doc: Document, question: str) -> None:
    pipeline = build(HeuristicLLM(), policy_doc)
    r = pipeline.answer(question)
    assert not r.refused, r.answer
    assert r.claims
    assert_citations_valid(r, pipeline)


# ---- refusal / fallback -----------------------------------------------------------------


@pytest.mark.parametrize(
    "question",
    ["What is the parental leave policy?", "What's the weather in Tokyo tomorrow?", "Can I expense a gym membership while travelling?"],
)
def test_refuses_low_relevance_without_calling_generator(policy_doc: Document, question: str) -> None:
    llm = ScriptedLLM([hyde("Unrelated passage.")])  # only the HyDE call is scripted
    r = build(llm, policy_doc).answer(question)
    assert r.refused and r.refusal_reason is RefusalReason.LOW_RELEVANCE
    assert r.confidence == 0.0 and r.claims == [] and r.citations == []
    assert r.diagnostics["top_relevance"] < 0.45
    assert [c.schema for c in llm.calls] == ["HypotheticalDocuments"]  # generation never ran


def test_threshold_is_configurable(policy_doc: Document) -> None:
    q = "What is the cash withdrawal limit on the corporate card per trip?"
    strict = build(HeuristicLLM(), policy_doc, EnterpriseRAGConfig(min_relevance=0.99, min_chunk_relevance=0.25))
    assert strict.answer(q).refusal_reason is RefusalReason.LOW_RELEVANCE
    assert not build(HeuristicLLM(), policy_doc).answer(q).refused


def test_model_declined_is_a_refusal(policy_doc: Document) -> None:
    llm = ScriptedLLM(
        [hyde(), CitedAnswer(answerable=False, claims=[], insufficient_context_reason="The sources omit Grade 11.")]
    )
    r = build(llm, policy_doc).answer("What is the nightly lodging cap for a G7-G9 employee in a Tier 1 city such as London?")
    assert r.refused and r.refusal_reason is RefusalReason.MODEL_DECLINED
    assert "Grade 11" in r.answer


def test_generation_error_degrades_to_refusal(policy_doc: Document) -> None:
    llm = ScriptedLLM([hyde(), LLMError("overloaded")])
    r = build(llm, policy_doc).answer("What is the mileage rate per km for an electric car?")
    assert r.refused and r.refusal_reason is RefusalReason.GENERATION_ERROR


def test_hyde_failure_falls_back_to_identity(policy_doc: Document) -> None:
    claim = CitedClaim(text="The Electric car Rate per km is $0.42.", chunk_ids=[MILEAGE])
    llm = ScriptedLLM([LLMError("timeout"), CitedAnswer(answerable=True, claims=[claim], insufficient_context_reason="")])
    r = build(llm, policy_doc).answer("What is the mileage rate per km for an electric car?")
    assert not r.refused
    assert r.transformation.strategy == "identity" and "hyde_failed" in (r.transformation.fallback_reason or "")


def test_low_confidence_refusal(policy_doc: Document) -> None:
    claim = CitedClaim(text="The Electric car Rate per km is $0.42.", chunk_ids=[MILEAGE])
    llm = ScriptedLLM([hyde(), CitedAnswer(answerable=True, claims=[claim], insufficient_context_reason="")])
    r = build(llm, policy_doc, EnterpriseRAGConfig(min_confidence=0.99)).answer(
        "What is the mileage rate per km for an electric car?"
    )
    assert r.refused and r.refusal_reason is RefusalReason.LOW_CONFIDENCE
    assert 0.0 < r.confidence < 0.99


def test_empty_question_rejected(policy_doc: Document) -> None:
    with pytest.raises(ValueError):
        build(HeuristicLLM(), policy_doc).answer("   ")


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        EnterpriseRAGConfig(top_n=30, first_stage_k=10)
    with pytest.raises(ValueError):
        EnterpriseRAGConfig(min_relevance=0.2, min_chunk_relevance=0.3)


# ---- re-ranking order -------------------------------------------------------------------


def test_context_is_in_rerank_order_and_filtered(policy_doc: Document) -> None:
    pipeline = build(HeuristicLLM(), policy_doc, EnterpriseRAGConfig(relative_chunk_cutoff=0.0))
    r = pipeline.answer("Who must approve a single lodging booking above $5,000?")
    scores = [c.rerank_score for c in r.context]
    assert scores == sorted(scores, reverse=True)
    assert [c.rank for c in r.context] == list(range(1, len(r.context) + 1))
    assert r.context[0].chunk.id == APPROVALS
    assert all(s is not None and s >= 0.25 for s in scores)


def test_relative_cutoff_trims_noise(policy_doc: Document) -> None:
    q = "Who must approve a single lodging booking above $5,000?"
    loose = build(HeuristicLLM(), policy_doc, EnterpriseRAGConfig(relative_chunk_cutoff=0.0)).answer(q)
    tight = build(HeuristicLLM(), policy_doc).answer(q)
    assert len(tight.context) < len(loose.context)
    assert tight.context[0].chunk.id == loose.context[0].chunk.id


def test_confidence_formula() -> None:
    from m04_enterprise_rag.models import Chunk, RetrievedChunk, VerifiedClaim

    emb = HashingEmbedder()
    pipeline = EnterpriseRAGPipeline(
        embedder=emb, store=InMemoryVectorStore(emb.dimension), reranker=LexicalCrossScorer(), llm=HeuristicLLM()
    )
    chunk = Chunk(id="d#a", doc_id="d", text="t", position=0, strategy="s")
    ctx = {"d#a": RetrievedChunk(chunk=chunk, vector_score=0.3, vector_rank=1, rerank_score=0.8, rank=1)}
    kept = [VerifiedClaim(text="x", chunk_ids=["d#a"], supported=True, support_score=1.0)]
    # 0.5 * 0.8 + 0.5 * (1/2 * 1.0) = 0.65
    assert pipeline.compute_confidence(kept, total_claims=2, context=ctx) == pytest.approx(0.65)
    assert pipeline.compute_confidence([], total_claims=2, context=ctx) == 0.0


def test_empty_store_refuses_with_no_context() -> None:
    emb = HashingEmbedder()
    pipeline = EnterpriseRAGPipeline(
        embedder=emb,
        store=InMemoryVectorStore(emb.dimension),
        reranker=LexicalCrossScorer(),
        llm=ScriptedLLM([hyde()]),
    )
    r = pipeline.answer("What is the mileage rate?")
    assert r.refused and r.refusal_reason is RefusalReason.NO_CONTEXT


def test_shared_citation_reuses_marker(policy_doc: Document) -> None:
    claims = [
        CitedClaim(text="In Tier 1 cities the Lodging cap G7-G9 is $325.", chunk_ids=[PER_DIEM]),
        CitedClaim(text="In Tier 1 cities the Lodging cap G10+ is $410.", chunk_ids=[PER_DIEM]),
    ]
    llm = ScriptedLLM([hyde(), CitedAnswer(answerable=True, claims=claims, insufficient_context_reason="")])
    pipeline = build(llm, policy_doc)
    r = pipeline.answer("What is the nightly lodging cap for a G7-G9 employee in a Tier 1 city such as London?")
    assert len(r.citations) == 1
    assert [c.markers for c in r.claims] == [[1], [1]]
    assert r.answer.count("[1]") == 2
    assert_citations_valid(r, pipeline)
