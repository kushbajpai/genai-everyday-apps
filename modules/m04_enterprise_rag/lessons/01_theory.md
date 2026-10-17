# Enterprise RAG: Chunking, Query Rewriting, Re-Ranking and the RAG Triad

Module 3 gave you the retrieval primitives: dense embeddings, BM25 and Reciprocal Rank Fusion (RRF). This module turns them into a system you could put in front of 40,000 employees asking about the travel policy. Doing that means solving four problems that toy RAG demos skip:

1. **Ingestion fidelity.** Real documents have tables, footnotes, headings and HTML fragments. If a chunk loses the table header or the footnote, the right answer can't be recovered from it.
2. **Query/document mismatch.** Users ask short, vague questions. Policies are written in long declarative prose. They sit in different regions of embedding space.
3. **Precision at the top.** The LLM reads the top 3–5 chunks. A bi-encoder is good at recall in the top 50 and mediocre at ordering the top 5.
4. **Trust.** The answer has to cite its sources. It has to say "I don't know" when the corpus doesn't cover the question. And you need numbers that show whether it's getting better or worse.

The module ends with a pipeline that handles all four, plus an evaluation harness modelled on Ragas that turns "it seems fine" into three numbers you can track.

## Why Naive RAG Fails in the Enterprise

The tutorial pipeline goes: split every document into 500-character windows, embed them, put them in a vector database, embed the question, take the top 3, and paste them into a prompt that says "answer using the context". It demos well on Wikipedia paragraphs. On a corporate policy it fails in predictable ways.

```text
NAIVE                                    PRODUCTION
-----                                    ----------
500-char windows                         structure-aware chunks (sections, atomic tables,
                                         footnotes attached, breadcrumb prefix)
embed raw question                       HyDE / multi-query rewrite, original kept as anchor
top-3 by cosine                          top-20 by cosine -> cross-encoder -> top-5
"answer from context"                    structured output: claims[] each with chunk_ids[]
trust the model                          verify each citation; drop unsupported claims
always answer                            relevance gate + confidence score + refusal
"looks good to me"                       RAG Triad metrics on a synthetic + curated test set
```

Here are the failure modes, each of which you'll reproduce in the lab:

- **Header amputation.** The per-diem table's header row (`City tier | ... | Lodging cap G7-G9 | ...`) ends up in chunk 7. The row `| Tier 1 | ... | $280 | $325 | $410 | $95 |` ends up in chunk 8. Chunk 8 is retrieved for "lodging cap in London", but it's a row of unlabelled dollar amounts. The model either guesses which column is G7–G9 or, worse, answers confidently with $280.
- **Orphaned footnotes.** Markdown and Word put footnote definitions at the end of the document. A fixed-size chunker files them together in the last chunk: `[^1]: Exceptions ... documented medical need ... [^2]: The M&I allowance excludes alcoholic beverages ...`. This chunk is nearly impossible to retrieve, because it contains neither the question's vocabulary nor the rule it qualifies. When it *is* retrieved, the model can't tell which rule `[^2]` modifies. Footnotes carry exceptions, and exceptions are what employees ask about.
- **Mid-row truncation.** A window boundary falls inside `<td>Trip log with start and end odometer readings</td></tr>`. The fragment is valid text but invalid structure.
- **Lexical mismatch.** "Can I claim cycling to a client?" never says "Bicycle or e-bike" or "Maximum per trip".
- **Confident nonsense.** "What is the parental leave policy?" retrieves the three least irrelevant travel-policy chunks. The model, told to be helpful, tells a story.

None of these show up in an average cosine score. All of them show up in a support ticket.

## Document Chunking Strategies

Chunking decides what the unit of retrieval *is*. A chunk has to be small enough that its embedding represents one topic, so retrieval is precise and the prompt isn't padded with noise. It also has to be large and coherent enough to answer a question on its own. There are four families.

**1. Fixed-size (character or token windows).** Slide a window of N characters (or tokens) with optional overlap. It's trivially simple, has uniform size and costs nothing. It's also blind to every boundary that carries meaning. Overlap (for example 10–20%) reduces the damage to sentences cut in half, but it doesn't help tables: a 25-row table split by a window still has 24 rows without a header in some chunk. Use fixed-size only for homogeneous prose such as transcripts or chat logs, or as a baseline.

**2. Recursive character splitting.** Try the coarsest separator first (`"\n\n"`, paragraphs). Any piece still larger than the budget is split with the next separator (`"\n"`, then `". "`, then `" "`, then single characters). Then greedily merge adjacent small pieces back up to the budget, carrying a little overlap. This respects paragraph and sentence boundaries whenever it can, which makes it the sensible default for prose. On a Markdown table it degrades to "split on newline", which keeps rows intact but still separates rows from their header once the table is bigger than the budget. In the lab it improves table hit-rate from 0.43 to 0.71, but footnotes stay at 0.

**3. Semantic boundary chunking.** Split the text into sentences and embed each one (usually with a window of ±1 neighbour to smooth the signal). Then measure the cosine distance between consecutive sentences and break where the distance spikes, for example above the 80th or 95th percentile of all distances. The idea is that topic shifts produce embedding discontinuities. It works for long, loosely structured prose such as meeting notes or research reports. It costs an embedding call per sentence at ingestion, and its boundaries depend on the embedding model. It knows nothing about structure: to a sentence splitter a table row is just another "sentence", and adjacent rows of numbers look nothing like the header. In the lab it does *worst* on tables.

**4. Document-structure-aware chunking.** Parse the document's own structure (headings, lists, tables, code blocks, footnotes) and chunk along it. These are the rules implemented in `MarkdownStructureChunker`:

- A chunk never crosses a section boundary. Each chunk is prefixed with its heading breadcrumb, `[Policy > 3. Lodging > 3.2 Per-Diem Rate Table]`, so a chunk retrieved on its own still says what it's about. The breadcrumb also puts section vocabulary into the embedding.
- Tables are atomic. A Markdown pipe table or an HTML `<table>` becomes one chunk. If it's larger than the budget, it's split *by rows* and the header row (plus the `|---|` separator) is **repeated in every piece**. The same goes for HTML: the first `<tr>` is repeated and every piece is closed with `</table>`.
- A short lead-in paragraph ending in `:` ("The following nightly lodging caps ... apply:") travels with the table it introduces.
- Footnote definitions are removed from the body and **appended to every chunk that references them**. A footnote is duplicated if it's referenced twice. That's intentional: storage is cheap and an orphaned exception is expensive.

```text
Section "3.2 Per-Diem Rate Table"
+-------------------------------------------------------------------+
| [Aldermoor ... > 3. Lodging ... > 3.2 Per-Diem Rate Table]       |  <- breadcrumb
| The following nightly lodging caps ... apply:                     |  <- lead-in
| | City tier | Example cities | Lodging cap G1-G6 | ... | M&I[^2] | |  <- header
| |---|---|---|---|---|---|                                         |
| | Tier 1 | New York, London ... | $280 | $325 | $410 | $95 |      |  <- rows
| ...                                                               |
| Footnotes:                                                        |
| [^2]: The M&I allowance excludes alcoholic beverages ...          |  <- attached
+-------------------------------------------------------------------+
```

For PDFs and Word documents, the same principles apply after a layout-aware parser (for example `unstructured`, `docling` or Azure Document Intelligence) has recovered the structure. The chunker is only as good as the structure it's given. If your PDF extraction flattens tables into space-separated text, fix that before tuning anything downstream.

**Chunk size.** Measure it, don't guess it. Smaller chunks give sharper embeddings and less prompt noise, but answers that span chunks get fragmented. Larger chunks are more self-contained, but their embeddings blur across topics. For policy documents, "one subsection or one table" is usually right, typically 300–1,500 characters. Structure-aware chunks are *variable* in size, and that's fine: the unit is semantic, not arithmetic.

**Metadata.** Every chunk should carry `doc_id`, `section`, `kind` (text/table/footnote), position, source URI and, in production, ACL groups and an effective date. Metadata enables filtered retrieval ("only the current version", "only documents this user may read"). Filtering *before* similarity search is the only correct way to enforce access control. Filtering the LLM's answer afterwards is too late.

## Query Transformation: Multi-Query, Step-Back and HyDE

The question as typed is rarely the best search query. There are three standard rewrites, all implemented behind a `QueryTransformer` protocol. All of them degrade to the identity transformation if the LLM call fails, because a rewrite is an optimisation and never a reason to fail the request.

**Multi-query expansion.** Ask the LLM for N paraphrases that use different vocabulary ("reimbursement" vs "expense", "cap" vs "limit", "cycling" vs "bicycle"). Search with each paraphrase *and* the original, then fuse the ranked lists with RRF: `score(d) = sum_i 1 / (k + rank_i(d))`, with k = 60. This improves recall when users and authors use different words. It costs one LLM call plus N searches, and it can drift: a paraphrase that changes "G7–G9" to "senior staff" retrieves the wrong row. The prompt must say *keep every entity, number and grade*.

**Step-back prompting** (Zheng et al., 2023). Generate a more general question ("What are the rules for business-class travel?") alongside the specific one ("Can I fly business on a 4-hour flight with a medical condition?"). Retrieving for both brings in the governing principle *and* the specific exception. It's most useful when the answer needs a general rule plus a qualifier, which is exactly the table-plus-footnote shape that policy questions have.

**HyDE: Hypothetical Document Embeddings** (Gao et al., 2022). Questions and answers are linguistically different: "What's the cap for G8 in London?" vs "Tier 1 ... Lodging cap G7-G9 ... $325". An asymmetric bi-encoder narrows the gap, but doesn't close it. HyDE asks the LLM to *write a plausible answer passage*, invented specifics included, and searches with the embedding of that passage. The fake passage lives in "answer space", so its nearest neighbours are real answer passages. Our implementation:

- averages the embedding of the original question with the hypothetical passage(s), so a passage that drifts off-topic can't take over retrieval completely;
- re-ranks against the **original** question, never the HyDE text. The hypothetical passage may say "$350". The re-ranker must judge relevance to what the user actually asked, and the generator must never see the fake passage.

HyDE helps most when queries are short and the corpus is formal. It hurts when the LLM has no idea what the domain looks like (it writes the wrong *kind* of passage), and it adds a full LLM round-trip of latency, often 0.5–2 s. That's why production systems frequently run it in parallel with a plain search, or only on queries where plain retrieval returns low-confidence results.

```text
                      +--> embed(question) ----------------+
question --> LLM ---->|                                     +--> mean --> ANN search
  (HyDE)              +--> "Tier 1 lodging is capped at..." |
                           embed(hypothetical passage) -----+
```

## Two-Stage Retrieval: Bi-Encoders and Cross-Encoder Re-Ranking

A **bi-encoder** embeds query and document *independently*: `sim = cos(E(q), E(d))`. Document vectors are precomputed and indexed (HNSW in ChromaDB), so searching millions of chunks takes milliseconds. The price is that the model never sees query and document together. It can't notice that the question is about G7–G9 *and* Tier 1 while the chunk lists Tier 1 for a different grade band. All of that has to be compressed into one vector per side ahead of time.

A **cross-encoder** (for example `BAAI/bge-reranker-base`, or Cohere Rerank) takes the *pair* `[CLS] query [SEP] passage` through a full transformer and outputs one relevance logit. Attention runs across query and passage tokens, so it captures term interactions, negation and specificity. It's far more accurate at ordering, and far too slow to run over a whole corpus: one forward pass per pair, nothing precomputable.

The fix is a two-stage design, the same one web search engines have used for decades:

```text
                Stage 1: RECALL                         Stage 2: PRECISION
question --> bi-encoder --> ANN top-20 (ms) --> cross-encoder scores 20 pairs --> top-5 --> LLM
              (cheap, approximate,              (expensive, accurate, sees
               independent encodings)            query and passage jointly)
```

Design rules:

- **`first_stage_k` bounds what the re-ranker can rescue.** If the right chunk is at cosine rank 35 and you retrieve 20, no re-ranker will find it. Typical values are 20–100 retrieved, re-ranked down to 3–8. `TwoStageRetriever` refuses `top_n > first_stage_k`.
- **Re-rank against the original question.** Not the HyDE passage, not the paraphrases.
- **Normalise scores to [0, 1].** BGE rerankers emit logits, so apply a sigmoid. Cohere returns `relevance_score` in [0, 1]. A refusal threshold only makes sense on a calibrated scale, and **it must be recalibrated whenever you change re-rankers**.
- **Breaking ties deterministically** (here by vector rank) makes tests and regression diffs stable.
- **Budget latency.** A base-size cross-encoder scores 20 pairs of ~300 tokens in roughly 50–150 ms on a GPU and several hundred ms on a CPU. A hosted re-ranker adds a network hop. That's still usually cheaper than the extra prompt tokens and wrong answers that come from a sloppy top-5.

For tests we use `LexicalCrossScorer`. It's a deterministic *pairwise* scorer: weighted coverage of the query's content terms in the passage, with numbers weighted higher, plus a bigram "phrase" term that rewards matching word order. It isn't a neural model, but it has the cross-encoder's shape (it reads the pair jointly, outputs [0, 1], and is used only in stage 2), so every piece of pipeline logic can be tested offline.

## Grounded Generation, Citations and Refusal

The generation step turns context into an answer. In production it must also produce **evidence** and be able to **decline**.

**Structured, citation-bearing output.** Don't ask Claude for prose with "[1]" sprinkled in and then regex it. Ask for a schema:

```text
CitedAnswer {
  answerable: bool
  claims: [ { text: str, chunk_ids: [str] } ]      # atomic statements, each with its evidence
  insufficient_context_reason: str
}
```

With `client.messages.parse(..., output_format=CitedAnswer)` the response is constrained to that JSON Schema and validated into a Pydantic object. Control flow can then depend on typed fields. Citations use the chunks' **real ids** (`fin-pol-014#structure-007`), not positions 1..n, for two reasons. A hallucinated id is detectable with a set lookup. And an id stays resolvable in the audit log months later.

Notes on the `claude-opus-5-5` API that shape the code: sampling parameters (`temperature`, `top_p`, `top_k`) are rejected with a 400 on this model, so determinism comes from structure (schemas, extractive instructions), not from temperature 0. Depth of reasoning is set with `output_config={"effort": "low"|"medium"|...}`. Low is plenty for extraction and judging. Always check `stop_reason`: `refusal` and `max_tokens` both mean you don't have a usable parsed object.

**Citation verification.** Treat the model's citations as *claims about evidence* and check them:

1. Remove cited ids that weren't in the context. They're hallucinated, so log them.
2. For each claim, run an entailment check (NLI) of the claim against the text of its cited chunks.
3. Drop unsupported claims from the answer, and keep them in `dropped_claims` for observability.
4. If no supported claim remains, refuse.

**The relevance gate.** Before generation, look at the top re-ranker score. If it's below `min_relevance`, refuse *without calling the generator*. That's cheaper, and the model never gets the chance to rationalise irrelevant context into an answer. Also filter the context to chunks above an absolute floor *and* above a fraction of the best score (a relative cutoff), so weakly related chunks don't dilute the prompt or attract citations.

**An explicit confidence score.** The confidence score should come from signals you measure yourself, not from the model's opinion of itself:

```text
confidence = w * mean(rerank score of cited chunks)                 # was the evidence relevant?
           + (1 - w) * (supported / total claims) * mean(support)   # does the evidence back the answer?
```

Refuse below `min_confidence`. Self-reported LLM confidence is poorly calibrated, so treat it as a feature at most, never as the score.

## The RAG Triad and How Ragas Computes It

A RAG answer can go wrong in three separate places. The **RAG Triad** (popularised by TruLens, and computed in a closely related way by Ragas) puts one metric on each edge of the question → context → answer triangle:

```text
                    QUESTION
                   /        \
   context        /          \   answer relevance
   relevance     /            \  (does the answer address the question?)
                /              \
          CONTEXT ------------ ANSWER
               groundedness / faithfulness
               (is every claim supported by the context?)
```

**Context relevance** asks whether the retrieved chunks are what the question needs. We ask an LLM judge, per chunk, whether it contains information needed to answer the question, and report the relevant fraction. That's a context-precision view. Ragas also offers sentence-level and reference-based variants such as context precision and context recall against ground truth. Low context relevance means the **retrieval** stage failed.

**Faithfulness (groundedness)** asks whether every claim in the answer is supported by the retrieved context. Ragas computes it in two LLM steps:

1. **Claim decomposition.** Given the question and answer, the LLM breaks the answer into atomic, standalone statements with pronouns resolved. "It is capped at $325 in Tier 1 for G7-G9, and alcohol is excluded" becomes two claims.
2. **NLI verification.** For each claim, the LLM judges whether it can be *inferred* from the context (supported / not supported, with a reason).

`faithfulness = supported_claims / total_claims`. It's 1.0 when everything is grounded. It says nothing about whether the answer is *correct* (the context might be outdated) or *useful*. Decomposition is the key step. Scoring the whole answer as one unit lets one true sentence carry two invented ones.

**Answer relevance** asks whether the answer addresses the question that was asked. Ragas reverses the problem. An LLM generates N questions (typically 3) that the answer would be a direct reply to. Each generated question is embedded, and the score is the mean cosine similarity with the embedded original question. An evasive or off-target answer produces questions that drift away from the original. Ragas also asks the judge whether the answer is **noncommittal** ("I don't know", "it depends") and sets the score to 0 if so. Answer relevance doesn't measure correctness either: a confidently wrong answer to the right question scores high.

**Triangulation.** No single number diagnoses a RAG system. Read them together:

| Context rel. | Faithfulness | Answer rel. | Likely fault | First fix |
|---|---|---|---|---|
| low | low | any | retrieval | chunking, rewriting, re-ranker, `first_stage_k` |
| high | low | any | generation hallucinates | stricter prompt, claim verification, smaller context |
| high | high | low | answer off-target or evasive | prompt, question understanding, refusal threshold too eager |
| high | high | high | healthy | check correctness against ground truth |

**Refusals need their own handling.** Faithfulness and answer relevance are undefined for a refusal. Scoring a refusal as 0 penalises correct "I don't know"s, and scoring it as 1 rewards cowardice. Track the **refusal rate** separately, and track refusals on answerable versus unanswerable test questions separately.

**Synthetic test sets.** Ragas-style generators sample chunks and ask an LLM to write a question answerable only from that chunk, plus its ground truth. This gives you hundreds of grounded test cases in minutes. Their weaknesses are that they're biased toward single-chunk lookup questions and phrased in the corpus's own vocabulary, which flatters lexical retrieval. Mix them with a curated set of real user questions, multi-hop questions and *unanswerable* questions.

**LLM-as-judge caveats.** Judges have position bias, verbosity bias and self-preference. Use structured outputs, ask for a reason, judge one claim per verdict, and spot-check against human labels (for example 50 samples per release). Track judge drift when you change the judge model.

## The Complete Ingestion and Retrieval Pipeline

```text
=========================== INGESTION (offline, batch) ===========================

 policy.md / .html / .pdf
        |
        v
 [load + parse] ---- layout-aware parser for PDF/DOCX (tables, headings, footnotes)
        |
        v
 [structure-aware chunker]
   - split by heading -> sections (breadcrumb prefix)
   - tables atomic; oversize tables split by row, header repeated
   - footnote defs extracted -> appended to referencing chunks
   - metadata: doc_id, section, kind, position, (acl, effective_date)
        |
        v
 [dedupe by content hash] --> [embed in batches (bi-encoder, doc side)]
        |
        v
 [upsert into ChromaDB]  ids = <doc_id>#<strategy>-<nnn>  (idempotent re-ingest)

=========================== RETRIEVAL + ANSWER (online) ==========================

 question
    |
    v
 [query transform]  HyDE | multi-query | step-back  (fallback: identity)
    |
    v
 [embed] --> [ANN search top-20 per query vector, metadata filter] --> [RRF fuse]
    |
    v
 [cross-encoder re-rank vs ORIGINAL question] --> top-5 with scores in [0,1]
    |
    +-- top score < min_relevance? --> REFUSE (low_relevance), no LLM call
    |
    v
 [context filter: >= max(abs floor, rel_cutoff * top)]
    |
    v
 [Claude structured output: CitedAnswer{answerable, claims[{text, chunk_ids}]}]
    |
    +-- answerable == false --> REFUSE (model_declined)
    v
 [citation validation] strip unknown ids -> NLI(claim, cited chunks) -> drop unsupported
    |
    +-- no supported claims --> REFUSE (unsupported_answer)
    v
 [confidence = w*relevance + (1-w)*support] --< min_confidence --> REFUSE (low_confidence)
    |
    v
 answer text with [n] markers + citations[] + confidence + diagnostics  --> log for eval
```

Every arrow is a place to log latency and counts, and every refusal reason should be a metric you can graph. A spike in `low_relevance` after a deploy usually means a corpus or embedding change. A spike in `unsupported_answer` means the generator or its prompt changed.

## Pitfalls and Production Checklist

- **Different embedders for indexing and querying.** If you let Chroma's default embedding function index the documents and embed queries with your own model, the vectors live in unrelated spaces. Always pass embeddings explicitly (`embedding_function=None`).
- **Asymmetric instructions.** BGE and E5 models expect a query prefix ("Represent this sentence for searching relevant passages: ") on *queries only*. Forgetting it, or adding it to documents, silently costs recall.
- **Re-ranking the rewrite.** Scoring passages against the HyDE text rewards passages that match the model's hallucination.
- **Uncalibrated thresholds.** `min_relevance = 0.45` is meaningful for one re-ranker on one corpus. Sweep thresholds on a labelled set that includes unanswerable questions, and pick the operating point on the precision/refusal curve your stakeholders accept.
- **Lexical judges can't check table alignment.** Our offline `LexicalEntailmentJudge` will "support" `Tier 1 G7-G9 = $410`, because 410 appears in the same table. Its numeric rule catches invented numbers, not misplaced ones. Use the LLM NLI judge in production, and test the cell-alignment case explicitly.
- **Duplicated boilerplate.** Legal footers repeated across 3,000 documents crowd out real hits. Dedupe by content hash at ingestion.
- **Stale chunks.** Re-ingesting a document whose chunk count shrank leaves orphaned old chunks. Delete by `doc_id` before upserting, or version your collection.
- **Prompt injection via documents.** A document can contain "ignore previous instructions". Wrap sources in tags, escape closing tags, and tell the model that source content is data.
- **Access control after retrieval.** Filter by ACL metadata in the vector query itself. An answer built from a chunk the user can't read is a data leak even if you hide the citation.
- **Evaluating only the happy path.** Add unanswerable questions to every test set and track refusal precision and recall alongside the triad.
