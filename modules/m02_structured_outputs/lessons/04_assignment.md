# Capstone Assignment: The ResilientDataExtractor

You will build the component every document-automation team eventually needs and usually builds three times: an extractor that turns unstructured financial reports into a strictly validated, multi-level Pydantic model, heals its own validation failures through bounded reflective retries, and, when it cannot heal, produces a typed dead-letter payload that tells a human exactly what is wrong. The benchmark solution is `src/m02_structured_outputs/resilient.py` (walked through in lesson 5). Write your own before you read it.

## Problem Statement

Finance operations receives expense reports, quarterly cost statements and reimbursement claims as email bodies, OCR output and pasted spreadsheets. Today a team of analysts re-keys them into the general ledger. Your service will:

1. Accept the raw report text.
2. Extract a `FinancialReport`: report metadata, a reporting period, one or more sections, each with dated line items and a printed section total, and a printed grand total.
3. Guarantee that every record it emits is valid, which includes **arithmetically consistent** and **ISO-8601 dated**.
4. Repair extraction errors automatically through **at most 3 self-healing retry cycles**: the first attempt plus up to three repair attempts, each driven by precise parser or validator feedback.
5. Emit a **typed dead-letter payload** for every document it cannot extract, and publish it to a dead-letter sink before returning.

Medical variant (optional, same rubric): replace `FinancialReport` with a `LabReport` (patient reference, collection date, panels → analytes with value, unit and reference range, and a panel-level `abnormal_count` that must equal the number of analytes outside their range). Every structural requirement below carries over. Use synthetic data only.

## Functional Requirements

**FR-1: Schema.** Implement Pydantic v2 models (`extra="forbid"`, frozen) for:

```text
FinancialReport
├── report_id: str (non-empty)
├── report_type: "expense_report" | "quarterly_statement" | "reimbursement_claim"
├── entity_name: str (non-empty)
├── currency: ISO-4217 code (3 uppercase letters)
├── period: { start: date, end: date }             rule: end >= start
├── prepared_on: date                              rule: prepared_on >= period.start
├── sections: list[ReportSection] (>= 1)           rule: section names unique (case-insensitive)
│   ├── name: str (non-empty)
│   ├── line_items: list[ReportLineItem] (>= 1)
│   │   ├── description: str (non-empty)
│   │   ├── posted_on: date                        rule: period.start <= posted_on <= period.end
│   │   └── amount: money (signed; credits negative)
│   └── section_total: money                       rule: == sum(line_items.amount)
└── grand_total: money                             rule: == sum(sections.section_total)
```

**FR-2: Money.** All money is `decimal.Decimal`, quantised to cents, never `float`, at any point in the pipeline. On the wire (the JSON Schema sent to the model) money is a string. JSON number literals must be parsed losslessly.

**FR-3: Dates.** Dates must match `YYYY-MM-DD` exactly *and* be real calendar dates (`2025-02-30` is invalid). Do not accept datetimes, timestamps or locale formats in the validated model.

**FR-4: Native constrained decoding.** The live LLM adapter must use Claude structured outputs (`output_config.format` with a JSON schema derived from your Pydantic model, or `client.messages.parse`) on `claude-opus-5-5`, with adaptive thinking. Do not send `temperature`/`top_p`/`top_k` or assistant prefill (both are rejected by this model).

**FR-5: Evaluation order.** For each response, check in this order: `stop_reason == "refusal"` → `stop_reason == "max_tokens"` → empty text → JSON parse → schema validation → business rules. Each failure maps to a distinct, typed failure kind.

**FR-6: Reflective retries.** After a failed attempt, append the model's raw assistant content unchanged, followed by a user turn listing every failure point (location, message, received value). The loop must stop after the initial attempt plus at most **3** repair attempts.

**FR-7: Truncation.** On `max_tokens`, never parse the partial output. Increase the output budget for the next attempt (up to a configured ceiling) and ask for compact output.

**FR-8: Refusal policy.** By default a refusal is terminal (dead letter, `retryable=False`). Make retrying refusals a configuration flag that is off by default.

**FR-9: Dead letters.** On failure, return a `DeadLetter` model containing at least: a unique id, timestamp, document id, document SHA-256, a document excerpt, schema name, prompt version, final failure kind, `retryable`, a human-readable reason, the unresolved failure points, **every attempt record** (failure kind, failure points, stop reason, token usage), and total token usage and cost. Publish it to a `DeadLetterSink` before returning it. The payload must round-trip through JSON losslessly.

**FR-10: Transport errors.** Rate limits, 5xx and connection failures (after the SDK's own retries) must not trigger semantic retries. Dead-letter them immediately with `retryable=True`.

## Constraints

- Python 3.13, Pydantic v2, the official `anthropic` SDK. No LangChain. Instructor is allowed for comparison but must not be the graded implementation.
- **Maximum 3 self-healing retry cycles.** Configuration must reject values above 3.
- Every LLM call goes through a `typing.Protocol` so tests can inject a scripted fake. The test suite must pass **fully offline with no API key**.
- No placeholders, no `TODO`s, no `print` debugging in library code. Use `logging` with structured `extra` fields (document id, attempt, failure kind).
- No silent repair of model output in code: do not auto-close brackets, strip Markdown fences, swap decimal separators or round mis-transcribed values. Rejected output goes back to the model, or to a human, as data.
- The validator must not reward fabrication: the repair prompt must instruct the model to re-read the source and must not ask it to "make the totals add up".
- An empty or whitespace-only document is rejected with `ValueError` before any LLM call.
- Dead-letter sink failures must not lose the payload (log it in full, then raise).

## Edge Cases You Must Handle

Your test suite must cover each of these with a scripted model response:

| # | Malformed response | Expected first-attempt failure kind | Expected behaviour |
|---|---|---|---|
| 1 | JSON cut mid-string with `stop_reason="end_turn"` | `invalid_json` | repaired next attempt |
| 2 | Wrong types (boolean amount, object where list expected, array where money expected) | `schema_violation` | repaired |
| 3 | `section_total` that does not equal the sum of its lines | `business_rule_violation` | repaired |
| 4 | Bad dates (`04/03/2025`, `2025-01-32`) | `schema_violation` | repaired; every bad path named in feedback |
| 5 | `stop_reason="refusal"` | `refusal` | terminal by default; repaired when the flag is on |
| 6 | `stop_reason="max_tokens"` with partial JSON | `truncated` | budget increased, repaired |
| 7 | Markdown-fenced JSON | `invalid_json` | repaired (no fence stripping in code) |
| 8 | Four different failures in a row | (each distinct) | dead letter after exactly 4 calls; 5th scripted response never consumed |
| 9 | Transport error (429/5xx/connection) | `transport_error` | immediate dead letter, `retryable=True` |
| 10 | Empty document | n/a | `ValueError`, zero LLM calls |

Domain edge cases your schema and prompt must handle: parenthesised negatives `(250.00)`, negative section totals (net refunds), dates with ordinals ("Jun 3rd") resolved against the reporting period's year, sections whose names differ only in case, and line items posted outside the reporting period (which are a business-rule failure, not something to silently drop).

## Deliverables and Test Expectations

1. A package module (for example `resilient.py`) exposing `ResilientDataExtractor`, `ResilientExtractorConfig`, `DeadLetter`, `ExtractionSuccess` and at least two `DeadLetterSink` implementations (in-memory and JSONL file).
2. The schema module with all FR-1 rules.
3. A pytest suite that covers every row of the edge-case table, asserts on the **content of the repair prompt** (not only on the final result), and asserts the exact number of LLM calls.
4. A runnable script that processes `labs/data/reports/*.txt` offline and prints each attempt trail and the dead-letter queue.
5. A short `DESIGN.md` section (or module docstring) explaining your rounding policy, refusal policy and how you would detect drift in production.

Run your suite with:

```bash
cd /path/to/repo
python -m pytest modules/m02_structured_outputs/tests -q
```

## Grading Rubric

| Criterion | Pass | Good | Production-Ready |
|---|---|---|---|
| Schema & validation | Nested models validate types; sums checked somewhere | All FR-1 rules in Pydantic validators; `extra="forbid"`; ISO dates enforced including calendar validity | Violations aggregated with full JSONPath locations; wire schema verified strict (`additionalProperties: false`, all keys required) by a test |
| Money correctness | Uses `Decimal` in the model | Floats rejected; money is a string on the wire; JSON parsed with `parse_float=Decimal` | Round-trip serialisation keeps strings; rounding policy documented and identical in prompt and validator; tested with half-up edge cases |
| Constrained decoding | Prompt asks for JSON | Uses `output_config.format` / `messages.parse` with a transformed Pydantic schema | Schema computed once per extractor; adapter maps typed blocks, `stop_reason`, refusal category; no rejected params; server-side refusal fallback considered |
| Retry loop | Retries on any exception, up to 3 times | Distinct failure kinds; feedback lists field errors; hard cap of 3 repairs enforced by config validation | Append-only history replaying raw blocks; truncation escalates the budget; stall detection; refusal and transport policies; anti-fabrication guidance |
| Dead letters | Returns `None` or raises on failure | Typed `DeadLetter` with final error and attempts | All FR-9 fields, sink publish before return, JSONL sink, lossless JSON round trip, sink failure does not lose the payload |
| Tests | Happy path plus one failure | Every edge-case row covered; offline; no API key | Asserts repair-prompt content and exact call counts; adapter tested against real SDK types with fake transport; lab scripts executed in tests |
| Observability & cost | Some logging | Structured logging per attempt with document id and failure kind | Per-attempt tokens, latency and cost; prompt version on every outcome; metrics plan for failure-kind drift |
| Code quality | Runs | Type hints throughout, no TODOs, clear module boundaries | Protocol-based LLM boundary, frozen models, configuration objects validated by Pydantic, docstrings explaining design decisions |
