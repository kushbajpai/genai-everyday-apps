# Assignment: Build the EnterpriseRAGPipeline

Your company's Finance team wants a policy assistant for the travel and expense policy (and, next quarter, 300 more policies). Legal has one non-negotiable requirement: **every statement must be traceable to an exact source passage, and the assistant must say "I don't know" rather than guess.** You'll build the pipeline that makes that possible.

## Problem Statement

Implement `EnterpriseRAGPipeline`, a question-answering service over an indexed policy corpus that combines:

1. **Query rewriting with HyDE.** Generate a hypothetical answer passage and use its embedding, together with the question's, for first-stage retrieval.
2. **Vector search** in a `VectorStore` (ChromaDB in production, the in-memory store in tests).
3. **Cross-encoder re-ranking** of the first-stage candidates against the user's original question.
4. **Citation generation.** The answer is a list of atomic claims, each attributed to the exact chunk id(s) that support it, rendered as text with `[n]` markers plus a citation list.

It must also return an **explicit confidence score** and **refuse to answer** when the retrieved context fails a minimum relevance threshold.

You may reuse everything from lessons 1–3 (`chunking`, `embeddings`, `vectorstore`, `rerank`, `retrieval`, `query_transform`, `llm`, `judges`, `schemas`, `prompts`). The deliverable is the orchestration, the verification logic and the response contract.

## Functional Requirements

**FR1: Construction and ingestion**

- The constructor takes, by keyword: `embedder: Embedder`, `store: VectorStore`, `reranker: Reranker`, `llm: LLMClient`, plus optional `chunker`, `judge: SupportJudge`, `transformer: QueryTransformer` and `config`.
- The default chunker is structure-aware and the default transformer is HyDE.
- `ingest(documents) -> IngestionReport` chunks, embeds and upserts idempotently: re-ingesting the same document must not create duplicates.

**FR2: Retrieval**

- `answer(question, where=None)` transforms the question (HyDE) and retrieves `first_stage_k` candidates.
- It re-ranks them against the **original** question and keeps `top_n`.
- `where` is passed through as a metadata filter, for example `{"doc_id": "fin-pol-014"}`.

**FR3: Relevance gate**

- If the top re-rank score is below `min_relevance`, return a refusal with reason `low_relevance` **without calling the answer generator**.
- If nothing was retrieved at all, refuse with `no_context`.

**FR4: Context filtering**

- Only chunks with relevance ≥ `max(min_chunk_relevance, relative_chunk_cutoff × top_score)` are passed to the generator.

**FR5: Structured, cited generation**

- Ask the LLM for a `CitedAnswer` (`answerable`, `claims[{text, chunk_ids}]`, `insufficient_context_reason`) using structured outputs.
- Sources must be presented with their real chunk ids.
- If `answerable` is false or there are no claims, refuse with `model_declined` and surface the model's reason.

**FR6: Citation validation**

- For every claim, remove cited ids that weren't in the context and record them as `rejected_chunk_ids`.
- Verify the claim against the concatenated text of its remaining cited chunks with a `SupportJudge`.
- A claim with no valid citation is unsupported.

**FR7: Unsupported claims**

- Unsupported claims are removed from the answer and returned in `dropped_claims`.
- If no supported claim remains, refuse with `unsupported_answer`.

**FR8: Confidence**

- Compute `confidence ∈ [0, 1]` from measured signals: the relevance of the cited evidence and the support of the claims. Don't use the model's self-assessment.
- Document your formula.
- Refuse with `low_confidence` if the score is below `min_confidence`, and still report the computed confidence.

**FR9: Response contract**

- Return an `EnterpriseRAGResponse` with these fields: `question`, `answer` (text with `[n]` markers), `refused`, `refusal_reason`, `confidence`, `claims` (each with `chunk_ids`, `markers`, `support_score`), `dropped_claims`, `citations` (marker → chunk id, doc id, section, snippet, rerank score), `context`, `transformation` and `diagnostics` (at least `top_relevance`, `support_ratio` when generation ran, and timings).

**FR10: Graceful degradation**

- A HyDE failure falls back to the raw question and is recorded in `transformation.fallback_reason`.
- A generation failure (`LLMError`) becomes a refusal with `generation_error`. It's never an unhandled exception.

## Constraints

- **Explicit confidence and threshold refusal are mandatory** (FR3, FR8). The thresholds live in a validated config object (`EnterpriseRAGConfig`, Pydantic v2) with sane defaults. Reject invalid combinations such as `top_n > first_stage_k` or `min_chunk_relevance > min_relevance`.
- **Claude conventions.** The production LLM is `claude-opus-5-5` through the `anthropic` SDK behind the `LLMClient` protocol, using `messages.parse(output_format=...)`. Don't send `temperature`, `top_p` or `top_k` (the model rejects them). Use no assistant prefill and no forced `tool_choice`. Check `stop_reason` before you use the output.
- **Offline tests.** The test suite must pass with no network, no API key and no model downloads. Inject a scripted LLM, the hashing embedder, the in-memory store and the lexical cross-scorer.
- **Typed throughout.** Use type hints on every public function, Pydantic v2 models for every boundary object, and `logging` instead of `print` in library code.
- **Determinism.** The same inputs and the same scripted LLM must produce identical responses: stable tie-breaking in re-ranking and stable citation numbering (order of first use).
- **Latency budget (production target, not tested):** p95 under 4 s with live Claude for a 20-candidate re-rank. State in your write-up where the time goes.

## Edge Cases You Must Handle

| Case | Expected behaviour |
|---|---|
| Empty or whitespace question | `ValueError` before any I/O |
| Off-topic question ("parental leave policy?") | `low_relevance` refusal, generator never called |
| Model cites `fin-pol-014#structure-999` (not in context) | id stripped into `rejected_chunk_ids`; claim kept only if its other citations support it |
| Model cites a real chunk that doesn't state the claim | claim unsupported → dropped (`unsupported_answer` if it was the only one) |
| Claim with a wrong number ($375 vs $325 in the source) | unsupported; the reason names the missing number |
| Mixed answer: one supported claim, one unsupported | answer keeps only the supported claim, confidence drops, `support_ratio = 0.5` |
| Model says `answerable=false` | `model_declined` refusal including the model's reason |
| HyDE call fails or returns no passages | identity fallback; answering continues |
| Answer generation raises `LLMError` | `generation_error` refusal |
| Same chunk cited by two claims | one citation entry, the same `[n]` marker reused |
| Store is empty | `no_context` refusal |

## Deliverables

1. `src/m04_enterprise_rag/enterprise.py` with `EnterpriseRAGConfig`, `EnterpriseRAGResponse` and `EnterpriseRAGPipeline`.
2. A pytest suite (`tests/test_enterprise_pipeline.py`) that covers at least:
   - **citation accuracy**: every cited chunk id exists in the store, was in the context, and supports its claim;
   - **refusal and fallback** on low relevance (and the other refusal reasons);
   - **re-ranking order**: context sorted by rerank score, ranks contiguous, and a case where the re-ranker promotes a chunk past vector rank 1.
3. A short write-up (in your PR description) covering your confidence formula, how you would calibrate `min_relevance` for a new re-ranker, and one failure mode your verification can't catch.

## Grading Rubric

| Criterion | Pass | Good | Production-Ready |
|---|---|---|---|
| Retrieval | Vector search + re-rank; returns top-n | HyDE with identity fallback; re-rank uses the original question; metadata filter passes through | `first_stage_k`/`top_n` validated; RRF for multi-vector queries; deterministic tie-breaks; timings in diagnostics |
| Relevance gate and refusal | Refuses below a threshold | Gate runs before generation (no LLM call); typed `RefusalReason` | All six refusal reasons distinct and tested; thresholds configurable and validated; refusal text never leaks unverified content |
| Citations | Answer includes chunk ids | Unknown ids stripped; `[n]` markers numbered by first use; citation list with section and snippet | Every claim NLI-verified against its own cited chunks; unsupported claims dropped and reported; ids resolvable in the store (tested) |
| Confidence | A number in [0, 1] is returned | Derived from re-rank scores and claim support, not from model self-report | Formula documented and unit-tested; `low_confidence` refusal; calibration plan described |
| Structured outputs and LLM hygiene | Parses JSON from the model | `messages.parse(output_format=CitedAnswer)` behind a protocol | `stop_reason` handled; no sampling params; usage and cost tracked; prompt-injection hygiene (tags, escaping) |
| Error handling | No crash on the happy path | `LLMError` → refusal; HyDE failure → fallback | Every external call wrapped in a typed error; logs at the right level; no bare `except` that hides bugs |
| Tests | Happy-path test passes offline | Citation accuracy, low-relevance refusal and re-rank order tested | Every edge case in the table tested with scripted LLMs; parametrized offline end-to-end runs; suite under 10 s |
| Code quality | Runs | Type hints, Pydantic models, logging | Protocol-based DI throughout; frozen value objects; no placeholders; readable by a new teammate in 15 minutes |

## Hints

- Write the response model first. Once `EnterpriseRAGResponse` is fixed, each refusal path is a small function that fills it in.
- `ScriptedLLM([HypotheticalDocuments(...), CitedAnswer(...)])` lets you script the exact two calls one `answer()` makes. Asserting on `llm.calls` proves the gate skipped generation.
- For the "re-ranker promotes" test, find a probe in `labs/data/policy_probes.json` whose correct chunk sits at vector rank 2 with the identity transformation, and assert that `reranked[0].vector_rank > 1`.
- The `LexicalEntailmentJudge` numeric rule is your friend for the "$375 vs $325" test. Remember (lesson 1, pitfalls) that it can't detect a correct number from the *wrong column*. Say so in your write-up.
