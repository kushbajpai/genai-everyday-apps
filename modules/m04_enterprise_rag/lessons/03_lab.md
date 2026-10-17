# Lab: Ingesting a Corporate Policy with Tables and Footnotes

In this lab you'll ingest a realistic corporate travel and expense policy, watch naive chunking destroy its tables and footnotes, measure the damage as retrieval hit-rate, and then run the full enterprise pipeline (HyDE, ChromaDB, re-ranking, verified citations, refusal) and a Ragas-style evaluation on it. Everything runs offline by default. Add `--live` to use Claude.

## Lab Overview and Setup

From the repository root:

```bash
pip install -r modules/m04_enterprise_rag/requirements.txt   # chromadb, anthropic, numpy, pydantic, httpx
cd modules/m04_enterprise_rag
python -m pytest tests -q                                      # 93 tests, offline, about 5 s
```

The labs run in two modes:

| Mode | LLM | Embedder | Re-ranker | Needs |
|---|---|---|---|---|
| offline (default) | `HeuristicLLM` (deterministic, reads the same XML prompts) | `HashingEmbedder` | `LexicalCrossScorer` | nothing |
| `--live` | Claude `claude-opus-5-5` via `AnthropicLLM` | same (or `--embedder` in code) | `--reranker bge` / `cohere` optional | `ANTHROPIC_API_KEY` (`COHERE_API_KEY` for Cohere) |

The offline numbers below are exact and reproducible: the test suite asserts on them. Live numbers vary from run to run.

Files used:

```text
labs/data/aldermoor_travel_expense_policy.md   the document (8.8 KB: 9 sections, 2 Markdown tables, 1 HTML table, 6 footnotes)
labs/data/policy_probes.json                   16 retrieval probes (7 table, 6 footnote, 3 prose)
labs/lab01_chunking_showdown.py                Steps 2-3
labs/lab02_enterprise_pipeline.py              Step 4
labs/lab03_ragas_triangulation.py              Step 5
```

## Step 1: Inspect the Corporate Policy Document

Open `labs/data/aldermoor_travel_expense_policy.md`. It's written to look like a real Finance policy, including the structural features that break naive pipelines:

- **A wide Markdown table** (Section 3.2, per-diem rates). The answer to "lodging cap for G7–G9 in London" is a single *cell*. You can only interpret it with both the row label (`Tier 1`) and the column header (`Lodging cap G7-G9`).
- **An approval matrix** (Section 4) with ten rows, where the *same category* appears twice with different thresholds.
- **An HTML `<table>`** (Section 2.3, mileage rates), as you get when content is pasted from a CMS.
- **Six footnotes** whose definitions sit at the end of the file but qualify rules all over the document: the medical exception to economy class (`[^1]`), the alcohol exclusion and the first/last-day reduction for M&I (`[^2]`), the Tier 1 exemption from the extended-stay reduction (`[^3]`), the e-invoice substitute for receipts (`[^4]`), and the 30% alcohol limit for client entertainment (`[^5]`).

Now open `labs/data/policy_probes.json`. Each probe is a question plus `must_contain` strings. A probe counts as a **hit@k** only if a *single* chunk among the top-k contains **all** of them. The strings are chosen so that the chunk must carry both the fact and the context needed to interpret it:

```json
{
  "id": "fn-alcohol-mi",
  "category": "footnote",
  "question": "Does the $95 Tier 1 meals and incidentals allowance cover alcoholic beverages?",
  "must_contain": ["$95", "excludes alcoholic beverages"]
}
```

A chunk containing only the footnote ("excludes alcoholic beverages") doesn't count: it doesn't say which allowance is $95. A chunk containing only the table row doesn't count either: it doesn't mention the exclusion. This is stricter than "did we retrieve something from the right page", and it's the right bar, because it's what the LLM needs in order to answer correctly.

## Step 2: Watch Fixed-Size Chunking Break Tables and Footnotes

Run:

```bash
python labs/lab01_chunking_showdown.py
```

The first part of the output prints concrete chunks. Expected output (offline, exact):

```text
Document: Aldermoor Industries Global Travel and Expense Policy (8,814 chars), 16 probes

--- FIXED: chunk holding the 'Electric car' row (where is the header row?) ---
[fin-pol-014#fixed-005] kind=text section=''
with start and end odometer readings</td></tr>
  <tr><td>Hybrid car</td><td>$0.50</td><td>$400</td><td>Trip log with start and end odometer readings</td></tr>
  <tr><td>Electric car</td><td>$0.42</td><td>$400</td><td>Trip log plus home charging statement if claimed</td></tr>
  <tr><td>Motorcycle</td><td>$0.31</td><td>$250</td><td>Trip log with start and end odometer readings</td></tr>
  <tr><td>Bicycle or e-bike</td> [...]

--- FIXED: chunk holding the 'Above $5,000' lodging approval row ---
[fin-pol-014#fixed-010] kind=text section=''
manager | Within per-diem cap |
| Lodging (single booking) | Above $5,000 | Regional Finance Business Partner | Three competing quotes |
| Conference registration | Up to $2,500 | Line manager | Agenda attached |
| Conference registration | Above $2,500 | Depa [...]

--- FIXED: chunk holding footnote [^2] (what does it qualify?) ---
[fin-pol-014#fixed-016] kind=text section=''
pational Health and written approval from a Vice President before booking.
[^2]: The M&I allowance excludes alcoholic beverages, which are never reimbursable outside pre-approved client entertainment. The allowance is reduced by 50 percent on the first and last day of travel.
[^3]: The 15 percent extended-stay reduction does not apply to Tier 1 cities, where serviced apartment supply is limited.
[^4]: In countries wh [...]

--- STRUCTURE: per-diem table chunk ---
[fin-pol-014#structure-007] kind=table section='3. Lodging and Per-Diem Allowances > 3.2 Per-Diem Rate Table'
[Aldermoor Industries Global Travel and Expense Policy > 3. Lodging and Per-Diem Allowances > 3.2 Per-Diem Rate Table]

The following nightly lodging caps and daily allowances apply, in US dollars, by city tier and employee grade band:

| City tier | Example cities | Lodging cap G1-G6 | Lodging cap G7-G9 | Lodging cap G10+ | Meals & incidentals[^2] |
|---|---|---|---|---|---|
| Tier 1 | New York, London, Zurich, Tokyo, San Francisco | $280 | $325 | $410 | $95 |
| Tier 2 | Chicago, Frankfurt, Sydney, Singapore, Paris | $230 | $270 | $340 | $80 |
| Tier 3 | Austin, Lyon, Osaka, Melbourne, Barcelona | $190 | $220 | $280 | $70 |
| Tier 4 | All other locations | $150 | $175 | $220 | $60 |

Footnotes:
[^2]: The M&I allowance excludes alcoholic beverages, which are never reimbursable outside pre-approved client entertainment. The allowance is reduced by 50 percent on the first and last day of travel.

--- STRUCTURE: mileage table chunk ---
[fin-pol-014#structure-005] kind=table section='2. Booking Requirements > 2.3 Personal Vehicle Mileage'
[Aldermoor Industries Global Travel and Expense Policy > 2. Booking Requirements > 2.3 Personal Vehicle Mileage]

<table>
<tr><th>Vehicle type</th><th>Rate per km</th><th>Maximum per trip</th><th>Evidence required</th></tr>
<tr><td>Petrol or diesel car</td><td>$0.58</td><td>$400</td><td>Trip log with start and end odometer readings</td></tr>
<tr><td>Hybrid car</td><td>$0.50</td [...]
```

Read each block and ask: *could an LLM answer correctly from this chunk alone?*

- `fixed-005` holds the `Electric car` row, but the header row (`Vehicle type | Rate per km | Maximum per trip | ...`) is in `fixed-004`. Is $0.42 the rate or the cap? The chunk doesn't say. It also starts mid-cell (`with start and end odometer readings</td></tr>`).
- `fixed-010` starts with `manager | Within per-diem cap |`, the tail of a row cut in half, and holds the `Above $5,000` row without the `Approver` header.
- `fixed-016` is the footnote dump. `[^2]` says "The M&I allowance excludes alcoholic beverages", but nothing in this chunk says what the M&I allowance is, how much it is, or which table it belongs to.
- The structure-aware chunk `structure-007` carries the breadcrumb, the lead-in sentence (units: US dollars), the full header, all rows, **and** footnote `[^2]`. It's self-contained.

## Step 3: Measure Retrieval Hit-Rate per Strategy

The second part of the output is the measurement. Each strategy indexes the document into a fresh store (in-memory by default, or ChromaDB with `--store chroma`, which gives identical numbers) and answers all 16 probes with two-stage retrieval: top-20 by cosine, then re-ranking with `LexicalCrossScorer`.

```text
strategy    chunks  oracle  hit@1(vec)  hit@1(rerank)  hit@3(rerank)  table  footnote  prose
fixed          18   0.375       0.312          0.375          0.375   0.43      0.00   1.00
           fixed misses@3: html-mileage-electric, html-mileage-bicycle, table-approval-lodging, table-approval-conference, fn-medical-business, fn-alcohol-mi, fn-first-day, fn-extended-tier1, fn-einvoice, fn-entertainment-alcohol
recursive      25   0.500       0.438          0.438          0.500   0.71      0.00   1.00
semantic       17   0.312       0.312          0.312          0.312   0.29      0.00   1.00
structure      17   1.000       0.938          1.000          1.000   1.00      1.00   1.00
```

How to read the columns:

- **oracle** is the fraction of probes that *any* chunk could satisfy, regardless of retrieval. It's the ceiling the chunker imposes. Fixed-size chunking has a ceiling of 0.375: for 10 of 16 questions **no chunk in the index contains the answer together with its context**. No embedding model, re-ranker or prompt can fix that. The damage happened at ingestion.
- **hit@1(vec)** vs **hit@1(rerank)**: re-ranking lifts structure-aware hit@1 from 0.938 to 1.000. The submission-deadline question had the correct chunk at vector rank 2, and the cross-scorer promoted it. For fixed-size it can't help beyond the oracle.
- **footnote = 0.00** for fixed, recursive and semantic. Every strategy that leaves footnote definitions where they appear in the file orphans them.
- **Semantic does worst on tables** (0.29): adjacent table rows are "sentences" with nearly disjoint vocabulary, so it puts boundaries *inside* tables.
- **Structure-aware gets 1.000 on every category with a similar chunk count (17)**. The improvement comes from *where* the boundaries fall, not from having more or fewer chunks.

Try it yourself:

```bash
python labs/lab01_chunking_showdown.py --chunk-size 1000   # bigger windows: does fixed catch up? (check the footnote column)
python labs/lab01_chunking_showdown.py --store chroma      # same numbers through ChromaDB
```

## Step 4: Run the Enterprise Pipeline on ChromaDB

```bash
python labs/lab02_enterprise_pipeline.py
```

This ingests the policy with the structure-aware chunker into an ephemeral ChromaDB collection and answers four questions through `EnterpriseRAGPipeline`. Expected output (offline, exact):

```text
mode=offline (HeuristicLLM) store=chroma reranker=lexical
ingested 17 chunks {'text': 14, 'table': 3}

Q: Who must approve a single lodging booking above $5,000?
   HyDE passage: Policy: must approve a single lodging booking above $5,000. The applicable limit, approver and conditions are ...
   context (rerank order):
     #1 (vector #1) rerank=0.676 fin-pol-014#structure-010 [4. Approval Thresholds]
   ANSWERED  confidence=0.838  top_relevance=0.676
A: For Lodging (single booking), Amount is Up to $5,000; Approver is Line manager; Additional requirement is Within per-diem cap. [1] For Lodging (single booking), Amount is Above $5,000; Approver is Regional Finance Business Partner; Additional requirement is Three competing quotes. [1]
   [1] fin-pol-014#structure-010 (4. Approval Thresholds)

Q: What is the maximum per trip I can claim for cycling to a client site on an e-bike?
   HyDE passage: Policy: the maximum per trip I can claim for cycling to a client site on an e-bike. The applicable limit, appr...
   context (rerank order):
     #1 (vector #2) rerank=0.540 fin-pol-014#structure-005 [2. Booking Requirements > 2.3 Personal Vehicle Mileage]
   ANSWERED  confidence=0.770  top_relevance=0.540
A: For Bicycle or e-bike, Maximum per trip is $60. [1]
   [1] fin-pol-014#structure-005 (2. Booking Requirements > 2.3 Personal Vehicle Mileage)

Q: Does the 15 percent extended stay lodging reduction apply in Tier 1 cities?
   HyDE passage: Policy: the 15 percent extended stay lodging reduction apply in Tier 1 cities. The applicable limit, approver ...
   context (rerank order):
     #1 (vector #1) rerank=0.917 fin-pol-014#structure-009 [3. Lodging and Per-Diem Allowances > 3.3 Extended Stays]
     #2 (vector #2) rerank=0.471 fin-pol-014#structure-007 [3. Lodging and Per-Diem Allowances > 3.2 Per-Diem Rate Table]
   ANSWERED  confidence=0.958  top_relevance=0.917
A: The 15 percent extended-stay reduction does not apply to Tier 1 cities, where serviced apartment supply is limited. [1]
   [1] fin-pol-014#structure-009 (3. Lodging and Per-Diem Allowances > 3.3 Extended Stays)

Q: What is the parental leave policy?
   HyDE passage: Policy: the parental leave policy. The applicable limit, approver and conditions are set out in this section....
   context (rerank order):
     #1 (vector #1) rerank=0.250 fin-pol-014#structure-011 [4. Approval Thresholds]
     #2 (vector #2) rerank=0.250 fin-pol-014#structure-000 [Aldermoor Industries Global Travel and Expense Policy]
     #3 (vector #3) rerank=0.250 fin-pol-014#structure-016 [9. Policy Violations]
   REFUSED (low_relevance)  confidence=0.000  top_relevance=0.250
A: I can't answer that reliably from the indexed policy documents (low relevance).
```

What to verify:

1. **Re-ranking reorders.** For the e-bike question the chosen chunk was **vector #2** and the cross-scorer moved it to #1. The relative cutoff (`0.5 × top score`) then removed the weaker chunks, so the model sees one focused table.
2. **Citations are real chunk ids** that you can look up in Chroma: `fin-pol-014#structure-010` is the approval matrix.
3. **Footnote-dependent answers work.** The Tier 1 exemption comes from footnote `[^3]`, which the chunker attached to the Extended Stays chunk.
4. **Refusal happens before generation.** The parental-leave question's best re-rank score is 0.25, below `min_relevance = 0.45`. The pipeline refuses with `low_relevance` and never calls the generator. Run with `--verbose` to see the `refusing ... reason=low_relevance` log line.
5. **Offline HyDE is only a template.** The `HeuristicLLM` HyDE passage restates the question in policy register. It has no world knowledge, so it adds structure, not facts. In `--live` mode Claude writes a genuinely answer-shaped passage. Compare the vector ranks.

Live mode:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python labs/lab02_enterprise_pipeline.py --live
python labs/lab02_enterprise_pipeline.py --live -q "Can a G8 employee in Zurich claim wine with dinner?"
```

In live mode, expect fluent claims (for example "Grade 7-9 employees may claim up to $325 per night in Tier 1 cities such as London [1]"), the same citation ids, and a final line reporting call count, tokens and estimated cost at $4 / $20 per million tokens. Confidence values will differ from the offline run, because Claude's claims paraphrase the source and the lexical support scores change accordingly.

## Step 5: Synthetic Evaluation and Triad Triangulation

```bash
python labs/lab03_ragas_triangulation.py
```

The script generates 10 synthetic QA pairs from structure-aware chunks (seeded, so both pipelines take the same exam). It answers them with two `EnterpriseRAGPipeline`s, one using fixed-size chunking and one structure-aware, and scores every answer on the RAG Triad with `RagasEvaluator`. Expected output (offline, exact):

```text
strategy     hit refuse faith ans_rel ctx_rel  diagnosis
fixed      0.900   0.10 1.000   0.636   1.000  {'answering': 1, 'healthy': 8, 'refused': 1}
structure  1.000   0.00 1.000   0.674   1.000  {'healthy': 10}

== fixed: first 3 samples ==
Q: What does the policy say about policy supersedes version regional travel guidelines issued?
   faith=1.000 ans_rel=0.617 ctx_rel=1.000 hit=True -> healthy
Q: What does the policy say about applies permanent fixed term employees aldermoor industries?
   faith=1.000 ans_rel=0.660 ctx_rel=1.000 hit=False -> healthy
Q: What does the policy say about employees personal vehicle business travel reimbursed kilometre?
   faith=1.000 ans_rel=0.702 ctx_rel=1.000 hit=True -> healthy

== structure: first 3 samples ==
Q: What does the policy say about policy supersedes version regional travel guidelines issued?
   faith=1.000 ans_rel=0.617 ctx_rel=1.000 hit=True -> healthy
Q: What does the policy say about applies permanent fixed term employees aldermoor industries?
   faith=1.000 ans_rel=0.548 ctx_rel=1.000 hit=True -> healthy
Q: What does the policy say about employees personal vehicle business travel reimbursed kilometre?
   faith=1.000 ans_rel=0.702 ctx_rel=1.000 hit=True -> healthy
```

Interpretation:

- **hit** (evidence recall: some retrieved chunk entails the ground truth) is 0.9 for fixed vs 1.0 for structure-aware. The refusal rate is 0.10 vs 0.00. The fixed pipeline's refusal is instructive. For "What is the Rate per km for Petrol or diesel car?" the retriever found the right chunk (`fixed-004`, re-rank 0.94), but the chunk ends mid-row (`<td>Trip log`), so the generator couldn't read the row and declined. Good retrieval on a broken chunk still fails, and the refusal mechanism turns it into an honest "don't know" instead of a guess.
- **faith = 1.000 everywhere** is an artefact of offline mode: `HeuristicLLM` answers *extractively*, so every claim is a verbatim source sentence. With `--live`, Claude paraphrases and synthesises, and faithfulness becomes discriminating. That's the point of measuring it.
- **ans_rel ~0.64–0.67** is the cosine between the original question and the questions reverse-generated from the answer. It's lower bounded by how lexically different the generated questions are. Compare it between runs, not against an absolute bar.
- The **diagnosis** column applies `triangulate()` to each sample. `answering: 1` on the fixed run flags a sample whose answer relevance fell below 0.5.

Live mode generates natural-language questions instead of the heuristic templates you see above ("What does the policy say about ..."):

```bash
python labs/lab03_ragas_triangulation.py --live --cases 20
```

A 20-case live run makes on the order of 150–200 Claude calls (test-set generation, HyDE, answers, claim extraction, NLI, question generation, context judging), so keep `--cases` small while you iterate.

## Debugging Notes

- **`ModuleNotFoundError: m04_enterprise_rag`.** Run the labs as `python labs/<script>.py` from the module directory. `labs/_bootstrap.py` puts `src/` on `sys.path` relative to its own location, so the working directory doesn't matter, but the file has to stay next to the scripts.
- **`InvalidArgumentError: Expected a name containing 3-512 characters`** from Chroma. Collection names must be 3–512 characters from `[a-zA-Z0-9._-]`. `ChromaVectorStore` generates `m04-<12 hex>` by default.
- **Chroma tries to download an ONNX model.** Something created a collection *without* `embedding_function=None`. Always go through `ChromaVectorStore`.
- **Chroma and in-memory disagree on order.** Check whether the scores are tied. HNSW returns an arbitrary member of a tie group. `test_chroma_matches_in_memory` compares scores exactly and ids only where scores are unique.
- **Hit-rate doesn't change when you edit the probes.** `must_contain` is matched case- and whitespace-insensitively, but **exactly** otherwise. `G7–G9` (en dash) is not `G7-G9`.
- **Every question is refused.** Print `response.diagnostics["top_relevance"]`. If you switched to `--reranker bge` or `cohere`, the score scale changed. Recalibrate `--min-relevance` on a few answerable and unanswerable questions.
- **`LLMError: ANTHROPIC_API_KEY is not set`.** Live mode needs the key exported in the same shell. Offline mode never reads it.
- **`LLMError: ... truncated at max_tokens`.** Raise `EnterpriseRAGConfig.max_answer_tokens`. The adapter refuses to parse a truncated structured output rather than returning half a JSON object.
- **The re-ranker is slow on CPU** (`--reranker bge`). Lower `first_stage_k` from 20 to 10, or batch the requests. A base cross-encoder on CPU takes on the order of 20–40 ms per pair.

## Extension Challenges

1. Add a `MarkdownStructureChunker` option that also emits each footnote as its own `kind="footnote"` chunk (with the referencing section in its breadcrumb). Does hit@1 change? Does the index get noisier?
2. Write five *unanswerable* probes that share vocabulary with the policy ("What is the lodging cap for interns?") and measure the refusal rate as you sweep `min_relevance` from 0.3 to 0.7. Plot answered-correctly vs refused-correctly.
3. Swap `HyDETransformer` for `MultiQueryTransformer` in lab 2 (`EnterpriseRAGPipeline(..., transformer=MultiQueryTransformer(llm))`) and compare the vector ranks of the correct chunks.
4. Convert the policy to HTML (for example with `pandoc`) and extend the chunker with an HTML-heading parser. Re-run the probes. The scores should be the same, or something is lost in the conversion.
