"""Query transformation: HyDE, multi-query, step-back, and graceful fallback."""

from __future__ import annotations

from m04_enterprise_rag.errors import LLMError
from m04_enterprise_rag.heuristic_llm import HeuristicLLM
from m04_enterprise_rag.llm import ScriptedLLM
from m04_enterprise_rag.query_transform import (
    HyDETransformer,
    IdentityTransformer,
    MultiQueryTransformer,
    QueryTransformer,
    StepBackTransformer,
)
from m04_enterprise_rag.schemas import (
    HypotheticalDocuments,
    QueryVariants,
    StepBackQuestion,
)


def test_identity() -> None:
    t = IdentityTransformer().transform("q?")
    assert isinstance(IdentityTransformer(), QueryTransformer)
    assert t.strategy == "identity" and t.search_queries == ["q?"] and t.hypothetical_documents == []


def test_hyde_returns_passages_and_prompt_contains_question() -> None:
    llm = ScriptedLLM([HypotheticalDocuments(passages=["  Doc one.  ", "", "Doc two.", "Doc three."])])
    t = HyDETransformer(llm, n_documents=2).transform("What is the cap?")
    assert t.strategy == "hyde"
    assert t.hypothetical_documents == ["Doc one.", "Doc two."]  # stripped, empties removed, capped at n
    assert "<question>What is the cap?</question>" in llm.calls[0].prompt
    assert "<num_passages>2</num_passages>" in llm.calls[0].prompt


def test_hyde_empty_output_falls_back() -> None:
    t = HyDETransformer(ScriptedLLM([HypotheticalDocuments(passages=[" "])])).transform("q")
    assert t.strategy == "identity" and t.fallback_reason == "hyde_returned_no_passages"


def test_hyde_llm_error_falls_back() -> None:
    t = HyDETransformer(ScriptedLLM([LLMError("boom")])).transform("q")
    assert t.strategy == "identity" and "boom" in (t.fallback_reason or "")


def test_multi_query_includes_original_and_dedupes() -> None:
    llm = ScriptedLLM([QueryVariants(queries=["Lodging LIMIT tier 1", "what is the cap?", "lodging limit tier 1"])])
    t = MultiQueryTransformer(llm, n_variants=3).transform("What is the cap?")
    assert t.search_queries == ["What is the cap?", "Lodging LIMIT tier 1"]


def test_step_back_adds_general_question() -> None:
    llm = ScriptedLLM([StepBackQuestion(step_back_question="What are the lodging rules?")])
    t = StepBackTransformer(llm).transform("Cap for G8 in London?")
    assert t.strategy == "step_back" and t.search_queries == ["Cap for G8 in London?", "What are the lodging rules?"]


def test_heuristic_llm_supports_all_transformers() -> None:
    llm = HeuristicLLM()
    q = "What is the lodging cap in Tier 1?"
    assert HyDETransformer(llm, 2).transform(q).hypothetical_documents
    assert len(MultiQueryTransformer(llm).transform(q).search_queries) >= 2
    assert "lodging" in StepBackTransformer(llm).transform(q).search_queries[1]
