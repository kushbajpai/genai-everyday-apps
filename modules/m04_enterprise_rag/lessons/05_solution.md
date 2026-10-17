# Benchmark Solution: EnterpriseRAGPipeline and Its Test Harness

This lesson walks through the reference solution in `src/m04_enterprise_rag/enterprise.py` and the pytest harness in `tests/test_enterprise_pipeline.py`. Compare it with your implementation. The interesting differences are rarely in the happy path. They're in which failures fail closed, and which ones your tests would have caught.

## Solution Architecture

```text
answer(question)
  |
  |-- transformer.transform(question)          HyDE; identity on failure (fallback_reason recorded)
  |-- retriever.retrieve(question, t, where)   ANN top-20 -> RRF -> rerank vs original question -> top-5
  |
  |-- no hits?                    -> refuse NO_CONTEXT
  |-- top relevance < min?        -> refuse LOW_RELEVANCE        (generator never called)
  |-- filter context: >= max(floor, cutoff * top)
  |-- generator.generate()        -> LLMError? refuse GENERATION_ERROR
  |-- answerable == false?        -> refuse MODEL_DECLINED (+ model's reason)
  |-- _verify_claims()            strip unknown ids, NLI each claim vs its cited chunks
  |-- no supported claims?        -> refuse UNSUPPORTED_ANSWER   (dropped_claims reported)
  |-- compute_confidence()        -> < min_confidence? refuse LOW_CONFIDENCE (score still reported)
  |-- render_answer()             [n] markers by first use, Citation list
  v
EnterpriseRAGResponse
```

The pipeline is mostly composition. Ingestion, retrieval, transformation and generation are the lesson-2 components. The new code is the decision logic between them. That's deliberate: the decision logic is what Legal signs off on, so it should be short, linear and readable top to bottom.

## Configuration and Response Contract

```python
class EnterpriseRAGConfig(BaseModel):
    """Tunable thresholds. Calibrate ``min_relevance`` per re-ranker on a labelled set."""

    first_stage_k: int = Field(default=20, ge=1)
    top_n: int = Field(default=5, ge=1)
    min_relevance: float = Field(default=0.45, ge=0.0, le=1.0)
    min_chunk_relevance: float = Field(default=0.25, ge=0.0, le=1.0)
    relative_chunk_cutoff: float = Field(default=0.5, ge=0.0, le=1.0)
    min_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    relevance_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    drop_unsupported_claims: bool = True
    hyde_documents: int = Field(default=1, ge=1)
    max_answer_tokens: int = Field(default=2048, ge=256)

    @model_validator(mode="after")
    def _check(self) -> EnterpriseRAGConfig:
        if self.top_n > self.first_stage_k:
            raise ValueError("top_n must be <= first_stage_k")
        if self.min_chunk_relevance > self.min_relevance:
            raise ValueError("min_chunk_relevance must be <= min_relevance")
        return self
```

Thresholds are data, not constants. You'll tune them per re-ranker and per corpus, and they belong in config management with change history. The `model_validator` rejects nonsensical combinations at startup. A config where `min_chunk_relevance > min_relevance` would accept the top chunk and then filter it out of its own context, and that should fail at deploy time, not in production traffic. `relative_chunk_cutoff` is the "noise trimmer": a chunk scoring under half of the best one rarely helps and often attracts a spurious citation.

```python
class EnterpriseRAGResponse(BaseModel):
    """Everything a caller (UI, audit log, evaluator) needs about one answer."""

    question: str
    answer: str
    refused: bool
    refusal_reason: RefusalReason | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    claims: list[VerifiedClaim] = Field(default_factory=list, description="Claims kept in the answer.")
    dropped_claims: list[VerifiedClaim] = Field(default_factory=list, description="Claims removed as unsupported.")
    citations: list[Citation] = Field(default_factory=list)
    context: list[RetrievedChunk] = Field(default_factory=list, description="Re-ranked chunks shown to the LLM.")
    transformation: QueryTransformation
    diagnostics: dict[str, float] = Field(default_factory=dict)

    @property
    def cited_chunk_ids(self) -> set[str]:
        return {cid for claim in self.claims for cid in claim.chunk_ids}
```

The response carries everything a downstream consumer needs. The UI renders `answer` and `citations`. The audit log stores `claims` with chunk ids. The evaluation harness reads `context` and `refused`. Observability graphs `diagnostics` and `refusal_reason`. `dropped_claims` is kept even on success: a rising rate of dropped claims is your early warning that a prompt or model change made the generator less grounded.

## The Relevance Gate and Refusal Paths

```python
def answer(self, question: str, where: Where | None = None) -> EnterpriseRAGResponse:
    if not question.strip():
        raise ValueError("question must not be empty")
    started = time.perf_counter()
    cfg = self.config
    transformation = self.transformer.transform(question)
    retrieval = self.retriever.retrieve(question, transformation, where)
    diagnostics: dict[str, float] = {
        "candidates": float(len(retrieval.candidates)),
        "retrieval_ms": round((time.perf_counter() - started) * 1000, 2),
    }
    if not retrieval.reranked:
        return self._refuse(question, RefusalReason.NO_CONTEXT, transformation, [], diagnostics)

    top_relevance = retrieval.reranked[0].relevance
    diagnostics["top_relevance"] = round(top_relevance, 4)
    if top_relevance < cfg.min_relevance:
        # Gate BEFORE generation: cheaper, and the model never sees irrelevant context.
        return self._refuse(question, RefusalReason.LOW_RELEVANCE, transformation, retrieval.reranked, diagnostics)

    # Absolute floor AND relative cutoff: a chunk scoring under half the best one is usually noise
    # that dilutes the prompt (and invites the model to cite it).
    floor = max(cfg.min_chunk_relevance, cfg.relative_chunk_cutoff * top_relevance)
    context_list = [r for r in retrieval.reranked if r.relevance >= floor]
    context = {r.chunk.id: r for r in context_list}
    diagnostics["context_chunks"] = float(len(context_list))

    try:
        raw = self.generator.generate(question, context_list)
    except LLMError as exc:
        logger.error("generation failed: %s", exc)
        return self._refuse(question, RefusalReason.GENERATION_ERROR, transformation, context_list, diagnostics)
    if not raw.answerable or not raw.claims:
        return self._refuse(
            question,
            RefusalReason.MODEL_DECLINED,
            transformation,
            context_list,
            diagnostics,
            detail=raw.insufficient_context_reason,
        )

    verified = self._verify_claims([(c.text, c.chunk_ids) for c in raw.claims], context)
    kept = [c for c in verified if c.supported] if cfg.drop_unsupported_claims else verified
    dropped = [c for c in verified if not c.supported] if cfg.drop_unsupported_claims else []
    diagnostics["claims_total"] = float(len(verified))
    diagnostics["claims_supported"] = float(sum(c.supported for c in verified))
    diagnostics["support_ratio"] = round(diagnostics["claims_supported"] / len(verified), 4)
    if not any(c.supported for c in kept):
        return self._refuse(
            question, RefusalReason.UNSUPPORTED_ANSWER, transformation, context_list, diagnostics, dropped
        )

    confidence = self.compute_confidence([c for c in kept if c.supported], len(verified), context)
    diagnostics["total_ms"] = round((time.perf_counter() - started) * 1000, 2)
    if confidence < cfg.min_confidence:
        refusal = self._refuse(
            question, RefusalReason.LOW_CONFIDENCE, transformation, context_list, diagnostics, dropped
        )
        return refusal.model_copy(update={"confidence": confidence})

    text, citations, markers = render_answer([(c.text, c.chunk_ids) for c in kept], context)
    kept = [c.model_copy(update={"markers": m}) for c, m in zip(kept, markers, strict=True)]
    return EnterpriseRAGResponse(
        question=question,
        answer=text,
        refused=False,
        confidence=confidence,
        claims=kept,
        dropped_claims=dropped,
        citations=citations,
        context=context_list,
        transformation=transformation,
        diagnostics=diagnostics,
    )
```

Walking through the decisions:

- **Validate before I/O.** An empty question raises `ValueError` immediately. It's a caller bug, not a refusal.
- **The gate comes before generation.** For a `low_relevance` refusal the LLM is called once (HyDE) instead of twice. More importantly, the generator never sees irrelevant context, so it can't rationalise it into an answer. The test proves this by asserting the scripted LLM's call log is exactly `["HypotheticalDocuments"]`.
- **`LLMError` becomes a refusal.** For a policy assistant, "temporarily unable to answer" is a correct response to a provider outage. An HTTP 500 is not.
- **The model's own "not answerable" is respected** and its reason is surfaced, so users learn *what* is missing ("The sources omit Grade 11").
- **`LOW_CONFIDENCE` refusals still report the computed confidence** (`model_copy(update=...)`), so you can see *how close* the system came when you calibrate.

All refusals go through one helper, so their shape is uniform and nothing unverified leaks into the answer text:

```python
def _refuse(
    self,
    question: str,
    reason: RefusalReason,
    transformation: QueryTransformation,
    context: Sequence[RetrievedChunk],
    diagnostics: dict[str, float],
    dropped: Sequence[VerifiedClaim] = (),
    detail: str = "",
) -> EnterpriseRAGResponse:
    logger.info("refusing q=%r reason=%s %s", question, reason.value, detail)
    message = REFUSAL_TEMPLATE.format(reason=reason.value.replace("_", " "))
    if detail:
        message = f"{message} {detail}"
    return EnterpriseRAGResponse(
        question=question,
        answer=message,
        refused=True,
        refusal_reason=reason,
        confidence=0.0,
        dropped_claims=list(dropped),
        context=list(context),
        transformation=transformation,
        diagnostics=diagnostics,
    )
```

## Citation Validation and Claim Verification

```python
def _verify_claims(
    self, raw_claims: Sequence[tuple[str, Sequence[str]]], context: dict[str, RetrievedChunk]
) -> list[VerifiedClaim]:
    verified: list[VerifiedClaim] = []
    for text, chunk_ids in raw_claims:
        ids = list(dict.fromkeys(chunk_ids))
        valid = [cid for cid in ids if cid in context]
        rejected = [cid for cid in ids if cid not in context]
        if rejected:
            logger.warning("model cited ids not in context: %s", rejected)
        if not valid:
            verified.append(
                VerifiedClaim(
                    text=text,
                    chunk_ids=[],
                    supported=False,
                    support_score=0.0,
                    rejected_chunk_ids=rejected,
                    reason="no valid citation",
                )
            )
            continue
        evidence = "\n\n".join(context[cid].chunk.text for cid in valid)
        (judged,) = self.judge.verify([text], evidence)
        verified.append(
            VerifiedClaim(
                text=text,
                chunk_ids=valid,
                supported=judged.supported,
                support_score=judged.score,
                rejected_chunk_ids=rejected,
                reason=judged.reason,
            )
        )
    return verified
```

Three properties matter:

1. **Set membership before entailment.** An id the model invented (`#structure-999`) is removed and recorded, and it's never looked up in the store. That defends against the model "citing" a chunk that exists in the corpus but that it never saw, which would make an unverifiable claim look verified.
2. **Each claim is checked against its own citations**, not against the whole context. A true claim with a wrong citation fails. That's the point: the citation itself is part of the output being verified (`test_citation_to_wrong_chunk_is_rejected`).
3. **The judge is a protocol.** The default `LexicalEntailmentJudge` is deterministic and free. It enforces term coverage plus a strict rule that every number in the claim appears in the evidence, which catches the most dangerous policy hallucination: the wrong amount. In production, inject `LLMEntailmentJudge(AnthropicLLM())` for paraphrase-robust NLI, or run the lexical judge first and send only borderline claims to Claude.

Rendering numbers the citations by first use and reuses a marker when two claims cite the same chunk:

```python
def render_answer(
    claims: Sequence[tuple[str, Sequence[str]]], context: dict[str, RetrievedChunk]
) -> tuple[str, list[Citation], list[list[int]]]:
    """Number citations in order of first use and append ``[n]`` markers to each claim."""
    markers: dict[str, int] = {}
    citations: list[Citation] = []
    per_claim: list[list[int]] = []
    sentences: list[str] = []
    for text, chunk_ids in claims:
        claim_markers: list[int] = []
        for cid in chunk_ids:
            if cid not in markers:
                markers[cid] = len(markers) + 1
                hit = context[cid]
                citations.append(
                    Citation(
                        marker=markers[cid],
                        chunk_id=cid,
                        doc_id=hit.chunk.doc_id,
                        section=hit.chunk.section,
                        snippet=snippet(hit.chunk.text),
                        rerank_score=round(hit.relevance, 4),
                    )
                )
            claim_markers.append(markers[cid])
        per_claim.append(claim_markers)
        tag = "".join(f"[{m}]" for m in claim_markers)
        sentences.append(f"{text.rstrip()} {tag}".strip())
    return " ".join(sentences), citations, per_claim
```

## Confidence Scoring

```python
def compute_confidence(self, kept: Sequence[VerifiedClaim], total_claims: int, context: dict[str, RetrievedChunk]) -> float:
    """Blend retrieval relevance of the evidence with how well claims are supported."""
    if not kept or total_claims == 0:
        return 0.0
    cited = {cid for c in kept for cid in c.chunk_ids}
    relevance = sum(context[cid].relevance for cid in cited) / len(cited)
    support_ratio = len(kept) / total_claims
    mean_support = sum(c.support_score for c in kept) / len(kept)
    w = self.config.relevance_weight
    return round(min(1.0, max(0.0, w * relevance + (1.0 - w) * support_ratio * mean_support)), 4)
```

`confidence = w · R + (1 − w) · (supported/total) · mean_support`, where

- **R** is the mean re-rank relevance of the chunks the *kept* claims actually cite. It answers "was the evidence relevant to the question?". It uses cited chunks, not all context, because uncited context didn't contribute to the answer.
- **supported/total** penalises answers where the generator had to be corrected. If half the claims were dropped, the surviving half deserves less trust.
- **mean_support** is the judge's graded score (coverage for the lexical judge, 0/1 for the LLM judge).

With `w = 0.5`, a single fully supported claim citing a chunk with re-rank score 0.8 scores `0.5·0.8 + 0.5·1·1 = 0.9`. Drop one of two claims and it falls to `0.5·0.8 + 0.5·0.5·1 = 0.65`, which is exactly the unit test.

**Calibration.** The number is a *score*, not a probability, until you calibrate it. Collect a few hundred labelled answers (correct / incorrect / should-have-refused), then fit isotonic or Platt scaling from confidence to P(correct). Choose `min_confidence` at the precision your stakeholders require, and re-do it whenever you change the re-ranker or the judge.

## The Pytest Harness

The harness is organised around the three properties the assignment names. First, a reusable assertion that defines **citation accuracy** precisely:

```python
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
```

Every cited chunk must exist in the store (resolved through `store.get`, not just the context dict), must have been in the context, and must support its claim, and every marker in the citation list must appear in the answer text. This assertion runs both on scripted answers and on offline end-to-end runs over five real policy questions.

Adversarial citation cases use `ScriptedLLM` to play a misbehaving model:

```python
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
```

```python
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
```

**Refusal behaviour.** Parametrized over three off-topic questions, the test proves the gate fires before generation:

```python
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
```

**Re-ranking order** is checked at two levels. Inside the pipeline, the context must be sorted by rerank score with contiguous ranks. In the retriever test (`tests/test_rerank_retrieval.py`), the re-ranker must *promote* a chunk past the bi-encoder's first choice:

```python
def test_context_is_in_rerank_order_and_filtered(policy_doc: Document) -> None:
    pipeline = build(HeuristicLLM(), policy_doc, EnterpriseRAGConfig(relative_chunk_cutoff=0.0))
    r = pipeline.answer("Who must approve a single lodging booking above $5,000?")
    scores = [c.rerank_score for c in r.context]
    assert scores == sorted(scores, reverse=True)
    assert [c.rank for c in r.context] == list(range(1, len(r.context) + 1))
    assert r.context[0].chunk.id == APPROVALS
    assert all(s is not None and s >= 0.25 for s in scores)
```

```python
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
```

Other suites in `tests/` cover the components the pipeline relies on. They test the chunkers (header repetition, footnote attachment, HTML tables), Chroma vs in-memory parity, the Anthropic adapter against a fake SDK client (request shape, no sampling parameters, every `stop_reason` path), the Cohere re-ranker through `httpx.MockTransport`, the Ragas metrics with scripted judges, and the three lab scripts run as subprocesses with their printed numbers asserted.

## Running and Extending the Benchmark

```bash
cd /path/to/repo
python -m pytest modules/m04_enterprise_rag/tests            # 93 passed, offline, about 5 s
python -m pytest modules/m04_enterprise_rag/tests -k enterprise -v
```

To benchmark *your* implementation against the reference, point the tests at your class (same constructor and response contract) and run the suite. Then go beyond the offline harness:

1. **Live smoke test.** `python labs/lab02_enterprise_pipeline.py --live` with Claude, then `--reranker bge` once you can download models. Re-calibrate `--min-relevance`: BGE's sigmoid scores are not on the lexical scorer's scale.
2. **Live triad.** `python labs/lab03_ragas_triangulation.py --live --cases 20`. Faithfulness is the metric that becomes informative with a generative (non-extractive) model.
3. **Swap the judge.** Pass `judge=LLMEntailmentJudge(AnthropicLLM())` to the pipeline and add a test where a claim quotes the *wrong column's* number ($410 for G7–G9). The lexical judge accepts it. The LLM judge should reject it. That's the known gap in the reference solution, and closing it is the natural next step.
4. **Access control.** Add `acl_groups` to chunk metadata and require every `answer()` call to pass a `where` filter derived from the caller's identity. Write the test that proves a chunk the caller can't read is never cited.

Module 5 turns this pipeline into a *tool*: an agent that decides when to call `answer()`, reformulates when it gets `low_relevance`, and combines policy answers with other tools in a ReAct loop.
