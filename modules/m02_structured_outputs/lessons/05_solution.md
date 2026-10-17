# Benchmark Solution: ResilientDataExtractor and Its Test Harness

This lesson walks through the reference solution to the capstone: `reports.py` (the schema), `resilient.py` (the extractor and dead-letter sinks), the shared retry engine in `extractor.py`, and `tests/test_resilient_extractor.py`, the harness that proves the self-healing loop recovers from each class of malformed response and dead-letters after three failed repairs. All code below is copied verbatim from the repository.

## Solution Architecture

The capstone is deliberately a *thin configuration* of the generic engine from lesson 2, not a fork of it. Retry semantics live in exactly one place.

```text
                       ResilientDataExtractor.extract(report_text)
                                      │
                 empty? ── yes ──► ValueError (0 LLM calls)
                                      │ no
                                      ▼
        SelfHealingExtractor[FinancialReport](llm, REPORT_PROMPT, ExtractorConfig(max_retries<=3))
                                      │
          ┌───────────────────────────┴────────────────────────────┐
          ▼                                                        ▼
 ExtractionSuccess[FinancialReport]                         DeadLetter
 (data, attempts, tokens, cost)                    ──► DeadLetterSink.publish()  (JSONL / queue)
                                                       sink OSError ─► log full payload, re-raise
```

Responsibilities:

| Layer | File | Owns |
|---|---|---|
| Contract | `reports.py` | the shape and every invariant of a valid report |
| Policy | `resilient.py` | retry cap of 3, refusal policy, sink routing, input guard |
| Mechanism | `extractor.py` | evaluation order, feedback turns, truncation budget, stall detection, attempt records |
| Transport | `llm.py` | SDK call, block mapping, error classification |

Because the policy object (`ResilientExtractorConfig`) is a validated Pydantic model, "at most 3 retry cycles" is enforced as a *type constraint*, not as a comment.

## The FinancialReport Schema

```python
class ReportType(StrEnum):
    EXPENSE_REPORT = "expense_report"
    QUARTERLY_STATEMENT = "quarterly_statement"
    REIMBURSEMENT_CLAIM = "reimbursement_claim"


class ReportingPeriod(BaseModel):
    model_config = _STRICT

    start: IsoDate
    end: IsoDate

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.end < self.start:
            raise_if_violations([RuleViolation("end", f"period end {self.end} is before start {self.start}")])
        return self


class ReportLineItem(BaseModel):
    model_config = _STRICT

    description: str = Field(min_length=1)
    posted_on: IsoDate
    amount: Money = Field(description="Signed amount; refunds and credits are negative.")


class ReportSection(BaseModel):
    model_config = _STRICT

    name: str = Field(min_length=1, description="Section heading, e.g. 'Travel' or 'Software'.")
    line_items: list[ReportLineItem] = Field(min_length=1)
    section_total: Money = Field(description="Section total exactly as printed in the report.")

    @model_validator(mode="after")
    def _sum_matches(self) -> Self:
        computed = sum((li.amount for li in self.line_items), Decimal("0.00"))
        if computed != self.section_total:
            raise_if_violations(
                [
                    RuleViolation(
                        "section_total",
                        f"sum of line_items[*].amount is {computed}, but section_total is {self.section_total}",
                    )
                ]
            )
        return self


class FinancialReport(BaseModel):
    model_config = _STRICT

    report_id: str = Field(min_length=1)
    report_type: ReportType
    entity_name: str = Field(min_length=1, description="Company, department or employee the report is about.")
    currency: CurrencyCode
    period: ReportingPeriod
    prepared_on: IsoDate
    sections: list[ReportSection] = Field(min_length=1)
    grand_total: Money = Field(description="Grand total exactly as printed in the report.")

    @model_validator(mode="after")
    def _report_rules(self) -> Self:
        violations: list[RuleViolation] = []
        computed = sum((s.section_total for s in self.sections), Decimal("0.00"))
        if computed != self.grand_total:
            violations.append(
                RuleViolation(
                    "grand_total", f"sum of sections[*].section_total is {computed}, but grand_total is {self.grand_total}"
                )
            )
        if self.prepared_on < self.period.start:
            violations.append(
                RuleViolation("prepared_on", f"prepared_on {self.prepared_on} is before period start {self.period.start}")
            )
        seen: set[str] = set()
        for s_idx, section in enumerate(self.sections):
            key = section.name.casefold()
            if key in seen:
                violations.append(RuleViolation(f"sections[{s_idx}].name", f"duplicate section name '{section.name}'"))
            seen.add(key)
            for l_idx, item in enumerate(section.line_items):
                if not self.period.start <= item.posted_on <= self.period.end:
                    violations.append(
                        RuleViolation(
                            f"sections[{s_idx}].line_items[{l_idx}].posted_on",
                            f"{item.posted_on} is outside the reporting period "
                            f"{self.period.start}..{self.period.end}",
                        )
                    )
        raise_if_violations(violations)
        return self
```

Design notes:

- **Sums are checked at the level that owns them.** `ReportSection` checks its own total, and `FinancialReport` checks the grand total against the *printed* section totals. If a section total is wrong, the error points at `sections[0].section_total` rather than cascading into a confusing grand-total error as well.
- **Period checks happen at the report level**, because only the report knows the period. Each out-of-range `posted_on` gets its own fully qualified path (`sections[1].line_items[0].posted_on`), so one repair turn can fix every one of them.
- **Duplicate section names are compared with `casefold()`.** Downstream ledgers key on section names, and `Travel` vs `TRAVEL` is a classic duplicate-posting bug.
- **`ReportType` is an enum**, so the JSON Schema carries an `enum` constraint that constrained decoding enforces. Enum drift (`"Expense Report"`) becomes impossible on the live path, and the validator still catches it on any other path.
- **Signed amounts.** Credits are negative, and the prompt tells the model that `(250.00)` means -250.00. Lab report 02 shows what happens when the model misses this: the section sum check catches the sign error.

## ResilientDataExtractor and Dead-Letter Sinks

```python
MAX_SELF_HEALING_RETRIES: Final[int] = 3


class DeadLetterSink(Protocol):
    def publish(self, letter: DeadLetter) -> None: ...


class InMemoryDeadLetterSink:
    """Test/development sink."""

    def __init__(self) -> None:
        self.letters: list[DeadLetter] = []

    def publish(self, letter: DeadLetter) -> None:
        self.letters.append(letter)


class JsonlDeadLetterSink:
    """Append-only JSONL file; one dead letter per line. Thread-safe within a process."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def publish(self, letter: DeadLetter) -> None:
        line = letter.model_dump_json()
        with self._lock, self._path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def read_all(self) -> list[DeadLetter]:
        if not self._path.exists():
            return []
        with self._path.open(encoding="utf-8") as fh:
            return [DeadLetter.model_validate(json.loads(line)) for line in fh if line.strip()]


class ResilientExtractorConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_retries: int = Field(default=MAX_SELF_HEALING_RETRIES, ge=0, le=MAX_SELF_HEALING_RETRIES)
    max_tokens: int = Field(default=8192, ge=512)
    max_tokens_ceiling: int = Field(default=16000, ge=512)
    retry_on_refusal: bool = False
    use_stimulus_hints: bool = True
    stop_on_no_progress: bool = True


class ResilientDataExtractor:
    """Financial report -> validated ``FinancialReport`` or typed dead letter."""

    def __init__(
        self,
        llm: StructuredLLM,
        *,
        config: ResilientExtractorConfig | None = None,
        dead_letter_sink: DeadLetterSink | None = None,
        prompt: PromptSpec = REPORT_PROMPT,
    ) -> None:
        cfg = config or ResilientExtractorConfig()
        self._sink: DeadLetterSink = dead_letter_sink or InMemoryDeadLetterSink()
        self._engine: SelfHealingExtractor[FinancialReport] = SelfHealingExtractor(
            llm,
            FinancialReport,
            prompt,
            config=ExtractorConfig(
                max_retries=cfg.max_retries,
                max_tokens=cfg.max_tokens,
                max_tokens_ceiling=cfg.max_tokens_ceiling,
                retry_on_refusal=cfg.retry_on_refusal,
                use_stimulus_hints=cfg.use_stimulus_hints,
                stop_on_no_progress=cfg.stop_on_no_progress,
            ),
        )

    @property
    def sink(self) -> DeadLetterSink:
        return self._sink

    def extract(self, report_text: str, *, document_id: str | None = None) -> ExtractionSuccess[FinancialReport] | DeadLetter:
        if not report_text.strip():
            raise ValueError("report_text is empty; refusing to spend tokens on an empty document")
        outcome = self._engine.extract(report_text, document_id=document_id)
        if isinstance(outcome, DeadLetter):
            try:
                self._sink.publish(outcome)
            except OSError:
                # The sink failing must not lose the payload: log it in full, then re-raise.
                logger.critical("dead-letter sink failed; payload follows: %s", outcome.model_dump_json())
                raise
        return outcome
```

Decisions, block by block:

- **`MAX_SELF_HEALING_RETRIES` is a module constant used as the `le=` bound** of the config field. `ResilientExtractorConfig(max_retries=4)` raises `ValidationError`, and the test suite pins that behaviour. Lowering it (for example `max_retries=1` for a cheap pre-screen) is allowed.
- **The `DeadLetterSink` Protocol** lets you swap the JSONL file for SQS, Kafka or a database table without touching the extractor. `InMemoryDeadLetterSink` is used in tests and `JsonlDeadLetterSink` in the lab. The JSONL sink is append-only with one JSON document per line, so it is both human-greppable and replayable: `read_all()` re-validates every line into a `DeadLetter`.
- **Publish before return.** A caller that crashes after receiving the dead letter has not lost it. If the sink itself fails, the full payload is logged at CRITICAL *before* the exception propagates. Losing a failed document silently is the one outcome this design forbids.
- **The empty-document guard** runs before any tokens are spent. An empty OCR result is an upstream bug, not an extraction failure, so it raises instead of producing a dead letter.

The dead-letter payload itself (from `extractor.py`) carries everything an operator or a replay job needs:

```python
class _Totals(BaseModel):
    attempts: list[AttemptRecord]
    prompt_id: str
    schema_name: str
    document_id: str

    @property
    def input_tokens(self) -> int:
        return sum(a.input_tokens for a in self.attempts)

    @property
    def output_tokens(self) -> int:
        return sum(a.output_tokens for a in self.attempts)

    @property
    def estimated_cost_usd(self) -> Decimal:
        return estimate_cost_usd(self.input_tokens, self.output_tokens)


class DeadLetter(_Totals):
    """Typed payload for a document that could not be extracted. Routed to a human/requeue."""

    kind: Literal["dead_letter"] = "dead_letter"
    dead_letter_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    document_sha256: str
    document_excerpt: str
    final_failure_kind: FailureKind
    retryable: bool = Field(description="True if re-queueing later may succeed (transport errors).")
    unresolved_failures: list[FailurePoint] = Field(description="Failure points of the last attempt.")
    reason: str
```

`document_sha256` is the idempotency key: re-submitting the same document after a prompt fix can be matched to its earlier dead letter. `prompt_id` (for example `financial_report_extraction@1.4.0`) records which interface version failed, so after a prompt change you can replay exactly the affected dead letters.

## The Pytest Harness: Mocking Malformed Responses

The harness defines one *mutation* per malformed-response class. Each takes a known-good payload (`report_payload`, a fixture loaded from `labs/report_fixtures.py`) and returns the `LLMResponse` a misbehaving model would produce:

```python
def truncated_json(p: dict[str, Any]) -> LLMResponse:
    return ScriptedLLM.reply(_dumps(p)[:180])  # stop_reason end_turn, but the JSON is cut


def wrong_types(p: dict[str, Any]) -> LLMResponse:
    bad = copy.deepcopy(p)
    bad["sections"][0]["line_items"][0]["amount"] = True
    bad["sections"][1]["line_items"] = {"description": "dinner"}
    bad["grand_total"] = ["2276.00"]  # array where a decimal string is required
    return ScriptedLLM.reply(_dumps(bad))


def sum_mismatch(p: dict[str, Any]) -> LLMResponse:
    bad = copy.deepcopy(p)
    bad["sections"][0]["section_total"] = "1918.85"
    return ScriptedLLM.reply_json(bad)


def bad_dates(p: dict[str, Any]) -> LLMResponse:
    bad = copy.deepcopy(p)
    bad["prepared_on"] = "04/03/2025"
    bad["sections"][0]["line_items"][2]["posted_on"] = "2025-01-32"
    return ScriptedLLM.reply_json(bad)


def refusal(_p: dict[str, Any]) -> LLMResponse:
    return ScriptedLLM.reply("", stop_reason="refusal", refusal_category="reasoning_extraction")


def max_tokens_truncation(p: dict[str, Any]) -> LLMResponse:
    return ScriptedLLM.reply(_dumps(p)[:300], stop_reason="max_tokens")


def markdown_fenced(p: dict[str, Any]) -> LLMResponse:
    return ScriptedLLM.reply("```json\n" + _dumps(p) + "\n```")


CASES: dict[str, tuple[Mutation, FailureKind]] = {
    "truncated_json": (truncated_json, FailureKind.INVALID_JSON),
    "wrong_types": (wrong_types, FailureKind.SCHEMA_VIOLATION),
    "sum_mismatch": (sum_mismatch, FailureKind.BUSINESS_RULE_VIOLATION),
    "bad_dates": (bad_dates, FailureKind.SCHEMA_VIOLATION),
    "refusal": (refusal, FailureKind.REFUSAL),
    "max_tokens": (max_tokens_truncation, FailureKind.TRUNCATED),
    "markdown_fenced": (markdown_fenced, FailureKind.INVALID_JSON),
}
```

The parametrised test runs each case through a two-response script, `[malformed, correct]`, and asserts four things: the outcome is a success; exactly two attempts were made; the *first* attempt was classified with the expected failure kind; and the repair prompt actually contains the failure kind and the failing locations. The last assertion is the one most homegrown suites miss. A loop that retries with a generic "try again" passes a "does it eventually succeed" test against a scripted model, and fails in production.

```python
def _make(script: list[Any], **cfg: Any) -> tuple[ResilientDataExtractor, ScriptedLLM, InMemoryDeadLetterSink]:
    llm = ScriptedLLM(script)
    sink = InMemoryDeadLetterSink()
    config = ResilientExtractorConfig(**{"retry_on_refusal": True, **cfg})
    return ResilientDataExtractor(llm, config=config, dead_letter_sink=sink), llm, sink


@pytest.mark.parametrize("case", list(CASES))
def test_each_malformation_heals_on_next_attempt(case: str, report_payload: dict[str, Any]) -> None:
    mutate, expected_kind = CASES[case]
    extractor, llm, sink = _make([mutate(report_payload), ScriptedLLM.reply_json(report_payload)])
    outcome = extractor.extract(REPORT_TEXT, document_id=case)

    assert isinstance(outcome, ExtractionSuccess), outcome
    assert outcome.healed and len(outcome.attempts) == 2
    assert outcome.attempts[0].failure_kind is expected_kind
    assert outcome.data == FinancialReport.model_validate(report_payload)
    assert outcome.data.grand_total == Decimal("2276.00")
    assert sink.letters == []
    # The repair prompt actually told the model what went wrong.
    feedback = llm.calls[1]["messages"][-1]["content"][-1]["text"]
    assert f'failure="{expected_kind.value}"' in feedback
    for point in outcome.attempts[0].failure_points[:3]:
        assert point.loc in feedback
```

Notes:

- `_make` turns `retry_on_refusal` **on** for the parametrised cases so the refusal row can show recovery. The default-off policy is covered separately in `test_refusal_not_retried_when_policy_disabled`.
- `truncated_json` uses `stop_reason="end_turn"`: a payload cut by a proxy or a buggy stream reassembly, not by the model's budget. It must be classified as `invalid_json`. `max_tokens_truncation` uses `stop_reason="max_tokens"` and must be classified as `truncated`, never parsed. Keeping these two apart is the reason the evaluation order checks `stop_reason` first.
- `markdown_fenced` documents a deliberate non-feature: the code does not strip fences. With native structured outputs fences cannot occur. On any other path, the model is told to return bare JSON and does so.
- `bad_dates` has a dedicated follow-up test asserting that *both* bad paths (`prepared_on` and `sections[0].line_items[2].posted_on`) and their received values appear in the feedback.

## Proving the Dead-Letter Path

```python
def test_dead_letter_after_three_failed_retries(report_payload: dict[str, Any]) -> None:
    script = [
        truncated_json(report_payload),
        wrong_types(report_payload),
        sum_mismatch(report_payload),
        bad_dates(report_payload),
        ScriptedLLM.reply_json(report_payload),  # would succeed, but must never be requested
    ]
    extractor, llm, sink = _make(script)
    outcome = extractor.extract(REPORT_TEXT, document_id="rpt-9")

    assert isinstance(outcome, DeadLetter)
    assert len(llm.calls) == 1 + MAX_SELF_HEALING_RETRIES == 4
    assert llm.remaining == 1
    assert [a.failure_kind for a in outcome.attempts] == [
        FailureKind.INVALID_JSON,
        FailureKind.SCHEMA_VIOLATION,
        FailureKind.BUSINESS_RULE_VIOLATION,
        FailureKind.SCHEMA_VIOLATION,
    ]
    assert outcome.final_failure_kind is FailureKind.SCHEMA_VIOLATION
    assert outcome.retryable is False
    assert {p.loc for p in outcome.unresolved_failures} == {"prepared_on", "sections[0].line_items[2].posted_on"}
    assert outcome.document_id == "rpt-9" and len(outcome.document_sha256) == 64
    assert outcome.schema_name == "FinancialReport"
    assert sink.letters == [outcome]
    # The payload is fully serialisable for a queue and round-trips losslessly.
    assert DeadLetter.model_validate_json(outcome.model_dump_json()) == outcome
```

What this test pins down:

1. **Exactly `1 + MAX_SELF_HEALING_RETRIES == 4` calls.** The script holds a fifth, *correct* response, and `llm.remaining == 1` proves it was never requested. An off-by-one in the loop (`range(max_retries)` instead of `range(max_retries + 1)`) fails here.
2. **Every attempt is classified** in order: `invalid_json → schema_violation → business_rule_violation → schema_violation`. Because the failures differ, stall detection correctly does not fire.
3. **`unresolved_failures` holds the last attempt's failure points**: what a human must look at first.
4. **The sink received the identical object**, and **the payload round-trips through JSON losslessly** (Decimal amounts, datetimes and enums included).

The surrounding tests cover the remaining policies: repeated refusals with retry enabled dead-letter after four calls; refusal with the default policy dead-letters after one; `max_retries=4` is rejected; an empty document makes zero calls; the JSONL sink round-trips (with `stop_on_no_progress=False`, so four identical sum mismatches reach the cap); and a failing sink raises after logging the payload.

The adapter has its own tests (`tests/test_llm_adapter.py`) using genuine `anthropic.types.Message` and `BetaMessage` objects and real SDK exception classes over a fake transport. They verify that no `temperature`/`top_p`/`top_k`/`tool_choice` is sent, that `thinking` and `output_config.format` are present, that the fallback beta is used, that thinking blocks are preserved in `assistant_content`, and that 400/401 are non-retryable while 429/5xx/connection errors are retryable.

Run the whole module suite:

```bash
python -m pytest modules/m02_structured_outputs/tests -q
```

## Running the Benchmark End to End

`labs/run_resilient_extractor.py` processes the three sample reports in `labs/data/reports/` with scripted model behaviour: a clean expense report, a quarterly statement that needs two repairs (ordinal dates, then a lost credit sign), and a reimbursement claim whose four attempts fail in four different ways.

```bash
python labs/run_resilient_extractor.py            # offline (dead letters go to a fresh temp file)
python labs/run_resilient_extractor.py --live     # real Claude
python labs/run_resilient_extractor.py --dlq ./dead_letters.jsonl
```

Expected offline output:

```text

=== report_01_expense_report ===
  attempt 1: ok
  OK EXP-2025-Q1-0042 (expense_report) USD 2276.00 across 3 sections, healed=False

=== report_02_quarterly_statement ===
  attempt 1: schema_violation | sections[0].line_items[0].posted_on: 'Apr 30th' is not an ISO-8601 calendar date; use exactly YYYY-MM-DD (e.g. "2025-03-14")
  attempt 2: business_rule_violation | sections[1].section_total: sum of line_items[*].amount is 2700.00, but section_total is 2200.00
  attempt 3: ok
  OK FAC-Q2-2025 (quarterly_statement) USD 9652.72 across 2 sections, healed=True

=== report_03_reimbursement_claim ===
  attempt 1: invalid_json | $: JSON syntax error at line 1 column 646: Illegal trailing comma before end of object
  attempt 2: schema_violation | sections[1].line_items: Input should be a valid list
  attempt 3: business_rule_violation | sections[0].section_total: sum of line_items[*].amount is 1409.40, but section_total is 1409.00
  attempt 4: schema_violation | sections[1].line_items[0].posted_on: '2025-02-30' is not a real calendar date (day is out of range for month)
  DEAD LETTER schema_violation: validation still failing after 4 attempts (3 repairs)

dead letters in queue: 1
  report_03_reimbursement_claim: attempts=4 kinds=['invalid_json', 'schema_violation', 'business_rule_violation', 'schema_violation']
    unresolved sections[1].line_items[0].posted_on: '2025-02-30' is not a real calendar date (day is out of range for month)
```

The quarterly statement shows **layered validation** at work. Attempt 1 fails on date *format*, so field validation stops before any sums are checked. Only after the dates are fixed does attempt 2 reveal the sign error in the `Maintenance` section (`2700.00` computed vs `2200.00` printed: the `(250.00)` credit was read as positive). Expect this pattern in live traffic too: fixing one layer can surface the next, which is why three repairs is a sensible cap rather than one.

In live mode, report 03 (the reimbursement claim typed from a photographed form) is the realistic dead-letter candidate. Its `~1409.40` subtotal and "hard to read" disclaimer are exactly the kind of input where a human should confirm the figures.

## Production Hardening Checklist

Before putting this behind a real queue:

- **Metrics per failure kind**, labelled by prompt version and model: `extraction_attempts_total{kind=...}`, `dead_letters_total{kind=...}`, `healed_ratio`. A step change in `business_rule_violation` after a prompt release is a regression. A rise in `schema_violation` on money fields after onboarding a new region is input drift.
- **An eval set built from dead letters.** Every dead letter that a human resolves becomes a test case: input document plus corrected expected output. Re-run the set on every prompt or model change.
- **Idempotency.** Key processing on `document_sha256` so that re-delivered documents do not double-post, and so that dead-letter replays can be matched.
- **Streaming for large budgets.** Above roughly 16K output tokens, switch the adapter to `client.messages.stream(...)` with `get_final_message()` so long generations do not hit HTTP timeouts.
- **Cost guardrails.** Cap total tokens per document across attempts (the attempt records already hold the numbers), and alert when the average attempts per success rises above about 1.2.
- **PII and retention.** Dead letters contain document excerpts. Route them to storage with the same access controls and retention as the source documents.
- **Effort tuning.** Measure `effort="low"` vs `"medium"` on your eval set. If low effort plus an occasional repair turn reaches the same accuracy, it is usually cheaper per *completed* document.
- **Human-in-the-loop UI.** Show the dead letter's unresolved failure points next to the source text, let the reviewer correct the JSON, validate it with the same `FinancialReport` model, and post it. The validator is your single source of truth for humans and models alike.
