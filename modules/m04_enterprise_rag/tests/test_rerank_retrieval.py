"""Re-ranking order, RRF fusion and two-stage retrieval behaviour."""

from __future__ import annotations

import httpx
import pytest

from m04_enterprise_rag.chunking import FixedSizeChunker, MarkdownStructureChunker
from m04_enterprise_rag.embeddings import HashingEmbedder
from m04_enterprise_rag.errors import RerankError
from m04_enterprise_rag.ingestion import IngestionPipeline
from m04_enterprise_rag.models import (
    Chunk,
    Document,
    QueryTransformation,
    RetrievedChunk,
    ScoredChunk,
)
from m04_enterprise_rag.rerank import (
    CohereReranker,
    LexicalCrossScorer,
    Reranker,
    rerank,
)
from m04_enterprise_rag.retrieval import TwoStageRetriever, reciprocal_rank_fusion
from m04_enterprise_rag.retrieval_eval import measure_hit_rate
from m04_enterprise_rag.vectorstore import InMemoryVectorStore


def _rc(cid: str, text: str, rank: int) -> RetrievedChunk:
    chunk = Chunk(id=cid, doc_id="d", text=text, position=rank, strategy="t")
    return RetrievedChunk(chunk=chunk, vector_score=1.0 - rank / 10, vector_rank=rank, rank=rank)


class FixedScores:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores

    def score(self, query: str, passages: list[str]) -> list[float]:
        return self.scores[: len(passages)]


def test_lexical_scorer_prefers_covering_passage() -> None:
    scorer = LexicalCrossScorer()
    assert isinstance(scorer, Reranker)
    q = "lodging cap tier 1 London"
    good = "Tier 1 cities such as London have a lodging cap of $325"
    bad = "Cash withdrawals are limited to $300 per trip"
    assert scorer.pair_score(q, good) > 0.6 > scorer.pair_score(q, bad)
    assert 0.0 <= scorer.pair_score(q, bad) <= 1.0
    assert scorer.pair_score("the of and", good) == 0.0


def test_lexical_scorer_rewards_word_order() -> None:
    scorer = LexicalCrossScorer()
    q = "corporate card cash withdrawal"
    assert scorer.pair_score(q, "corporate card cash withdrawal limit") > scorer.pair_score(
        q, "withdrawal of cash from a card that is corporate"
    )


def test_rerank_reorders_descending_and_records_provenance() -> None:
    cands = [_rc("a", "x", 1), _rc("b", "y", 2), _rc("c", "z", 3)]
    out = rerank(FixedScores([0.1, 0.9, 0.5]), "q", cands)
    assert [r.chunk.id for r in out] == ["b", "c", "a"]
    assert [r.rank for r in out] == [1, 2, 3]
    assert [r.vector_rank for r in out] == [2, 3, 1]
    assert [r.rerank_score for r in out] == [0.9, 0.5, 0.1]


def test_rerank_ties_broken_by_vector_rank_and_top_n() -> None:
    cands = [_rc("a", "x", 1), _rc("b", "y", 2), _rc("c", "z", 3)]
    out = rerank(FixedScores([0.5, 0.5, 0.7]), "q", cands, top_n=2)
    assert [r.chunk.id for r in out] == ["c", "a"]


def test_rerank_rejects_wrong_score_count() -> None:
    with pytest.raises(RerankError):
        rerank(FixedScores([0.5]), "q", [_rc("a", "x", 1), _rc("b", "y", 2)])


def test_rrf_fuses_and_keeps_best_cosine() -> None:
    c = {k: Chunk(id=k, doc_id="d", text=k, position=0, strategy="t") for k in "abc"}
    list1 = [ScoredChunk(chunk=c["a"], score=0.9), ScoredChunk(chunk=c["b"], score=0.8)]
    list2 = [ScoredChunk(chunk=c["b"], score=0.95), ScoredChunk(chunk=c["c"], score=0.7)]
    fused = reciprocal_rank_fusion([list1, list2])
    assert fused[0].chunk.id == "b"  # appears in both lists
    assert fused[0].vector_score == 0.95
    assert [f.vector_rank for f in fused] == [1, 2, 3]


def test_two_stage_rerank_order_on_policy(policy_doc: Document, embedder: HashingEmbedder) -> None:
    store = InMemoryVectorStore(embedder.dimension)
    IngestionPipeline(MarkdownStructureChunker(), embedder, store).ingest([policy_doc])
    retriever = TwoStageRetriever(embedder, store, LexicalCrossScorer(), first_stage_k=10, top_n=4)
    result = retriever.retrieve("How many days after a trip do I have to submit my expense report in ExpenseHub?")
    assert len(result.candidates) == 10 and len(result.reranked) == 4
    scores = [r.rerank_score for r in result.reranked]
    assert scores == sorted(scores, reverse=True)
    top = result.reranked[0]
    assert "within 30 days of the end of the trip" in top.chunk.text
    assert top.vector_rank > 1  # the re-ranker promoted it past the bi-encoder's first choice
    assert {r.chunk.id for r in result.reranked} <= {c.chunk.id for c in result.candidates}


def test_hyde_vector_is_used_but_rerank_uses_original_question(embedder: HashingEmbedder) -> None:
    store = InMemoryVectorStore(embedder.dimension)
    seen: list[str] = []

    class SpyReranker:
        def score(self, query: str, passages: list[str]) -> list[float]:
            seen.append(query)
            return [0.5] * len(passages)

    chunks = [Chunk(id="d#a", doc_id="d", text="lodging cap tier", position=0, strategy="t")]
    store.upsert(chunks, embedder.embed_documents([chunks[0].text]))
    t = QueryTransformation(original="orig?", strategy="hyde", search_queries=["orig?"], hypothetical_documents=["fake doc"])
    TwoStageRetriever(embedder, store, SpyReranker(), first_stage_k=5, top_n=1).retrieve("orig?", t)
    assert seen == ["orig?"]


def test_retriever_validates_k() -> None:
    emb = HashingEmbedder()
    with pytest.raises(ValueError):
        TwoStageRetriever(emb, InMemoryVectorStore(emb.dimension), None, first_stage_k=3, top_n=5)


def test_structure_beats_fixed_hit_rate(policy_doc: Document, probes: list, embedder: HashingEmbedder) -> None:
    fixed = measure_hit_rate(policy_doc, FixedSizeChunker(500), embedder, probes, k=3, reranker=LexicalCrossScorer())
    structure = measure_hit_rate(policy_doc, MarkdownStructureChunker(), embedder, probes, k=3, reranker=LexicalCrossScorer())
    assert structure.hit_rate == 1.0
    assert fixed.hit_rate <= 0.4
    assert fixed.by_category["footnote"] == 0.0


def test_cohere_reranker_parses_response_offline() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-key"
        return httpx.Response(200, json={"results": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    reranker = CohereReranker(api_key="test-key", client=client)
    assert reranker.score("q", ["a", "b"]) == [0.2, 0.9]


def test_cohere_reranker_maps_http_errors() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(429, text="rate limited")))
    with pytest.raises(RerankError, match="429"):
        CohereReranker(api_key="k", client=client).score("q", ["a"])
    partial = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"results": []})))
    with pytest.raises(RerankError):
        CohereReranker(api_key="k", client=partial).score("q", ["a"])
