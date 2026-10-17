# Building a Self-Healing Structured Extractor

This lesson walks through `src/m02_structured_outputs/` block by block. Every snippet below is copied verbatim from the package, so you can open the file next to this page. The design goal is one sentence: **model output is untrusted input; turn it into either a validated Pydantic object or a typed, explainable rejection, never anything in between.**

```text
src/m02_structured_outputs/
├── llm.py          StructuredLLM Protocol, AnthropicStructuredLLM adapter, ScriptedLLM fake, pricing
├── fields.py       Money / Quantity / Percent / IsoDate / CurrencyCode strict scalar types
├── rules.py        aggregated business-rule errors (one Pydantic error, many violations)
├── schemas.py      InvoiceBatch -> Invoice -> LineItem (lab schema)
├── reports.py      FinancialReport -> ReportSection -> ReportLineItem (capstone schema)
├── feedback.py     FailureKind, FailurePoint, error -> repair-prompt rendering
├── prompts.py      versioned PromptSpec, directional-stimulus hints, strict tool builder
├── extractor.py    SelfHealingExtractor: the retry loop, ExtractionSuccess, DeadLetter
├── resilient.py    ResilientDataExtractor + dead-letter sinks (capstone solution)
├── naive.py        the anti-pattern, kept for contrast and tests
└── constrained_decoding.py  toy logit-masking simulation for the theory lesson
```

Dependencies only point downward. `extractor.py` knows nothing about Anthropic SDK types, and `llm.py` knows nothing about invoices. That one-way dependency is what lets the whole pipeline run offline in tests.

## The LLM Boundary: a Protocol and a Neutral Response

Everything above the adapter depends on one tiny interface:

```python
class LLMResponse(BaseModel):
    """Provider-neutral view of one model turn."""

    model_config = ConfigDict(frozen=True)

    text: str = Field(description="Concatenation of all text blocks (the JSON payload under structured outputs).")
    stop_reason: str | None
    assistant_content: list[dict[str, Any]] = Field(
        default_factory=list, description="Raw content blocks, replayed unchanged in repair turns."
    )
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = DEFAULT_MODEL
    refusal_category: str | None = None


class LLMCallError(RuntimeError):
    """Transport/API failure. ``retryable`` tells the caller whether re-queueing can help."""

    def __init__(self, message: str, *, retryable: bool, status_code: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


@runtime_checkable
class StructuredLLM(Protocol):
    """One schema-constrained completion. Implementations must not retry semantically."""

    def complete(
        self,
        *,
        system: str,
        messages: Sequence[MessageParam],
        output_schema: dict[str, Any],
        max_tokens: int,
    ) -> LLMResponse: ...
```

Design decisions:

- **`text` is pre-joined, but `assistant_content` keeps the raw blocks.** The validator only needs the JSON text. The repair turn, however, must replay the assistant message *exactly* as returned, including `thinking` blocks, because current Claude models expect thinking blocks to be passed back unchanged and an append-only history keeps the prompt cache valid. Keeping both views avoids reconstructing one from the other.
- **`stop_reason` and `refusal_category` are first-class fields.** They are the two signals that constrained decoding does *not* cover, so they must reach the loop without an SDK import.
- **`LLMCallError.retryable`** separates "the request is wrong" (400, auth) from "the service is busy" (429, 5xx, network). The loop never answers a transport failure with a *semantic* retry: re-prompting cannot fix a 529. It dead-letters with `retryable=True` so a queue consumer can replay later.
- **A `Protocol`, not an ABC.** `ScriptedLLM` and the real adapter satisfy it structurally. Tests need no inheritance and no mocking library.

## The Anthropic Adapter

```python
    def complete(
        self,
        *,
        system: str,
        messages: Sequence[MessageParam],
        output_schema: dict[str, Any],
        max_tokens: int,
    ) -> LLMResponse:
        import anthropic

        params: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": list(messages),
            "thinking": {"type": "adaptive"},
            "output_config": {
                "effort": self._effort,
                "format": {"type": "json_schema", "schema": output_schema},
            },
        }
        try:
            if self._server_side_fallback:
                response = self._client.beta.messages.create(
                    **params, betas=[SERVER_SIDE_FALLBACK_BETA], fallbacks="default"
                )
            else:
                response = self._client.messages.create(**params)
        except anthropic.BadRequestError as exc:
            # 400 = our request is wrong (schema too complex, invalid param). Never retry blindly.
            raise LLMCallError(f"request rejected: {exc.message}", retryable=False, status_code=400) from exc
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError) as exc:
            raise LLMCallError(f"non-retryable API error: {exc.message}", retryable=False, status_code=exc.status_code) from exc
        except anthropic.RateLimitError as exc:
            raise LLMCallError("rate limited after SDK retries", retryable=True, status_code=429) from exc
        except anthropic.APIStatusError as exc:
            raise LLMCallError(
                f"API error {exc.status_code}: {exc.message}", retryable=exc.status_code >= 500, status_code=exc.status_code
            ) from exc
        except anthropic.APIConnectionError as exc:  # includes APITimeoutError
            raise LLMCallError(f"connection failed: {exc}", retryable=True) from exc
        return self._to_llm_response(response)
```

Block by block:

- **`thinking={"type": "adaptive"}` plus `output_config.effort`.** On `claude-opus-5-5` thinking is always on. Effort (`medium` by default) is the knob for how hard the model reasons before writing JSON. There is deliberately no `temperature`: the model rejects sampling parameters with a 400.
- **`output_config.format` with a JSON schema.** This is native constrained decoding. The schema passed in is already `transform_schema(Model)`, computed once per extractor and not per call: schema compilation has a one-time cost on the API side and is cached for 24 hours, but only if the bytes are identical.
- **Server-side refusal fallback.** With `server_side_fallback=True` the call goes to `client.beta.messages.create` with the `server-side-fallback-2026-07-01` beta and `fallbacks="default"`. If a safety classifier declines a legitimate business document, the API itself retries on a server-chosen fallback model. That is far better than a client-side retry loop that re-sends a declined prompt. Turn it off if compliance pins you to exactly one model.
- **The exception chain goes from most specific to least specific.** `BadRequestError` must come before the generic `APIStatusError` branch, or a malformed request would be classified by status code alone. The SDK has already retried 408/409/429/5xx with backoff (`max_retries=2`), so anything that reaches here is final for this request.

The response mapper iterates over typed blocks and checks `block.type` before it reads `.text`:

```python
    @staticmethod
    def _to_llm_response(response: Any) -> LLMResponse:
        text_parts: list[str] = []
        blocks: list[dict[str, Any]] = []
        for block in response.content:
            blocks.append(block.model_dump(mode="json", exclude_none=True))
            if block.type == "text":
                text_parts.append(block.text)
        stop_details = getattr(response, "stop_details", None)
        category = getattr(stop_details, "category", None) if stop_details is not None else None
        usage = response.usage
        return LLMResponse(
            text="".join(text_parts),
            stop_reason=response.stop_reason,
            assistant_content=blocks,
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            model=str(response.model),
            refusal_category=category,
        )
```

`model_dump(mode="json", exclude_none=True)` turns SDK block objects into plain request-param dicts, so they can be appended to `messages` as they are.

## Strict Scalar Types for Money and Dates

The JSON Schema sent to the model and the validation applied afterwards are two different contracts, and `fields.py` keeps them aligned:

```python
def _coerce_decimal(value: Any, *, kind: str, max_places: int) -> Decimal:
    """Convert a raw JSON value into an exact Decimal or raise a model-readable error."""
    if isinstance(value, bool):  # bool is a subclass of int: reject it explicitly
        raise PydanticCustomError(
            f"{kind}_type", "expected a decimal string like \"12.50\", got boolean {value}", {"value": value}
        )
    if isinstance(value, float):
        raise PydanticCustomError(
            f"{kind}_float",
            "binary float {value} is not allowed; emit the amount as a decimal string like \"12.50\"",
            {"value": value},
        )
    if isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, Decimal):
        dec = value
    elif isinstance(value, str):
        text = value.strip()
        if not _DECIMAL_STRING.fullmatch(text):
            raise PydanticCustomError(
                f"{kind}_format",
                "'{value}' is not a plain decimal string; use digits with an optional '-' and a '.' decimal "
                "separator, no currency symbols, spaces or thousands separators (e.g. \"1234.50\")",
                {"value": value},
            )
        try:
            dec = Decimal(text)
        except InvalidOperation as exc:  # pragma: no cover - regex already guarantees parseability
            raise PydanticCustomError(f"{kind}_format", "'{value}' is not a decimal", {"value": value}) from exc
    else:
        raise PydanticCustomError(
            f"{kind}_type",
            "expected a decimal string like \"12.50\", got {type_name}",
            {"type_name": type(value).__name__},
        )
    if not dec.is_finite():
        raise PydanticCustomError(f"{kind}_format", "amount must be finite", {})
    exponent = dec.as_tuple().exponent
    if isinstance(exponent, int) and exponent < -max_places:
        raise PydanticCustomError(
            f"{kind}_precision",
            "'{value}' has more than {max_places} decimal places",
            {"value": str(value), "max_places": max_places},
        )
    return dec
```

Why each branch exists:

- **`bool` before `int`.** In Python `True` is an `int`. Without this check `"amount": true` would quietly become `Decimal(1)`.
- **Floats are rejected outright.** The extractor parses JSON with `parse_float=Decimal`, so a numeric literal like `992.17` arrives as an exact `Decimal`. A real `float` can therefore only come from code paths that already lost precision, and money must never cross that line.
- **The string regex is strict on purpose.** `"$1,234.50"` and `"1.234,50"` are rejected with a message that states the expected format. Do not quietly normalise locale formats in the validator. A wrong guess about `1.234` (one thousand two hundred thirty-four, or one point two three four?) is a silent data error. Rejection plus precise feedback lets the model, which can see the whole document, decide.
- **Precision is checked, not rounded.** `"10.505"` fails instead of being rounded to `10.51`. Rounding a transcribed value hides a mis-read.

The annotated types bind validator, serializer and wire schema together:

```python
Money = Annotated[
    Decimal,
    BeforeValidator(_to_money),
    PlainSerializer(_decimal_to_str, return_type=str, when_used="json"),
    WithJsonSchema(
        {
            "type": "string",
            "description": 'Monetary amount as a plain decimal string with at most 2 decimal places, e.g. "1234.50" '
            'or "-20.00". No currency symbols, no thousands separators, "." as decimal separator.',
        }
    ),
]
"""Exact money value (Decimal quantized to cents)."""
```

`WithJsonSchema` declares money as a **string** on the wire. Constrained decoding then guarantees a string, and the validator guarantees its format. `PlainSerializer(..., when_used="json")` keeps it a string on the way out, so a round trip through a queue never introduces floats.

Dates get the same treatment. `IsoDate` accepts only `YYYY-MM-DD` and then calls `date.fromisoformat`, so `"2025-02-30"` fails with "not a real calendar date". The schema's `format: date` is advisory for the model; the regex plus calendar check is the actual enforcement:

```python
def _to_iso_date(value: Any) -> date:
    if isinstance(value, datetime):
        raise PydanticCustomError(
            "iso_date", "expected a calendar date YYYY-MM-DD, got a datetime {value}", {"value": str(value)}
        )
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not _ISO_DATE.fullmatch(value.strip()):
        raise PydanticCustomError(
            "iso_date",
            "'{value}' is not an ISO-8601 calendar date; use exactly YYYY-MM-DD (e.g. \"2025-03-14\")",
            {"value": str(value)},
        )
    try:
        return date.fromisoformat(value.strip())
    except ValueError as exc:
        raise PydanticCustomError(
            "iso_date", "'{value}' is not a real calendar date ({reason})", {"value": value, "reason": str(exc)}
        ) from exc
```

Pitfall: a field-level `Field(description=...)` *replaces* the type-level description from `WithJsonSchema` in the generated schema. That is why the system prompt restates the money and date rules: the formatting guidance must survive even when a field has its own description.

## Schemas with Cross-Field Business Rules

Pydantic reports field errors individually, but a `model_validator` can raise only one error. To give the model *every* broken invariant in one repair turn, the rules are collected and raised as a single aggregated error:

```python
def raise_if_violations(violations: list[RuleViolation]) -> None:
    """Raise a single aggregated ``business_rule`` error if any rule was broken."""
    if not violations:
        return
    raise PydanticCustomError(
        BUSINESS_RULE_ERROR_TYPE,
        "{count} business rule violation(s): {summary}",
        {
            "count": len(violations),
            "summary": "; ".join(f"{v.loc}: {v.message}" for v in violations),
            "violations": [{"loc": v.loc, "message": v.message} for v in violations],
        },
    )
```

The invoice model then reads like the accounting policy it enforces:

```python
def tax_by_rate(items: list[LineItem]) -> dict[Decimal, Decimal]:
    """Tax per rate group, rounded once per group (the policy the validator enforces)."""
    groups: dict[Decimal, Decimal] = defaultdict(Decimal)
    for item in items:
        groups[item.tax_rate_percent.normalize()] += item.amount
    return {rate: round_money(base * rate / Decimal(100)) for rate, base in groups.items()}


class Invoice(BaseModel):
    """A single invoice with header, line items and printed totals."""

    model_config = _STRICT

    invoice_number: str = Field(min_length=1, description="Invoice identifier exactly as printed.")
    vendor_name: str = Field(min_length=1, description="Legal or trading name of the party issuing the invoice.")
    customer_name: str | None = Field(description="Billed party, or null if not stated.")
    issue_date: IsoDate
    due_date: IsoDate | None = Field(description="Payment due date; derive from terms like 'net 30' if needed.")
    currency: CurrencyCode
    line_items: list[LineItem] = Field(min_length=1)
    subtotal: Money = Field(description="Sum of line amounts before tax, as printed.")
    tax_total: Money = Field(description="Total tax as printed.")
    total: Money = Field(description="Grand total including tax, as printed.")

    @model_validator(mode="after")
    def _check_invoice_math(self) -> Self:
        violations: list[RuleViolation] = []
        computed_subtotal = sum((i.amount for i in self.line_items), Decimal("0.00"))
        if computed_subtotal != self.subtotal:
            violations.append(
                RuleViolation(
                    "subtotal",
                    f"sum of line_items[*].amount is {computed_subtotal}, but subtotal is {self.subtotal}",
                )
            )
        computed_tax = sum(tax_by_rate(list(self.line_items)).values(), Decimal("0.00"))
        if computed_tax != self.tax_total:
            violations.append(
                RuleViolation(
                    "tax_total",
                    f"tax computed per rate group is {computed_tax}, but tax_total is {self.tax_total}",
                )
            )
        if self.subtotal + self.tax_total != self.total:
            violations.append(
                RuleViolation(
                    "total",
                    f"subtotal {self.subtotal} + tax_total {self.tax_total} = {self.subtotal + self.tax_total}, "
                    f"but total is {self.total}",
                )
            )
        if self.due_date is not None and self.due_date < self.issue_date:
            violations.append(
                RuleViolation("due_date", f"due_date {self.due_date} is before issue_date {self.issue_date}")
            )
        raise_if_violations(violations)
        return self
```

Design decisions:

- **The model transcribes, the code calculates.** Every arithmetic check recomputes from transcribed inputs with exact `Decimal` math and ROUND_HALF_UP. The model is never trusted to do arithmetic, only to copy what is printed. That is why `subtotal`, `tax_total` and `total` are described as "as printed".
- **Tax is rounded per rate group, matching the prompt.** `test_tax_is_rounded_per_rate_group` shows why this matters: two 0.07 lines at 7% give 0.00 tax with per-line rounding and 0.01 with per-group rounding. Neither is universally right. What matters is that the prompt and the validator state the *same* rule.
- **`extra="forbid"` and `frozen=True`.** Invented keys (an injected `"paid": true`) are rejected instead of ignored, and validated records cannot be mutated afterwards.
- **Validator order matters.** Field validation runs before `model_validator(mode="after")`. A section whose line items have bad dates does not run its sum check at all, which is why lab report 02 surfaces its errors in layers (dates first, then the sign error).

## Turning Validation Errors into Repair Prompts

`feedback.py` is where convergence speed is decided. First, Pydantic's error list becomes flat, located failure points, and aggregated business-rule errors are unpacked:

```python
def failure_points_from_validation_error(exc: ValidationError) -> list[FailurePoint]:
    points: list[FailurePoint] = []
    for err in exc.errors(include_url=False):
        base = format_loc(err["loc"])
        if err["type"] == BUSINESS_RULE_ERROR_TYPE:
            for v in err.get("ctx", {}).get("violations", []):
                points.append(
                    FailurePoint(loc=_join(base, v["loc"]), error_type=BUSINESS_RULE_ERROR_TYPE, message=v["message"])
                )
            continue
        received = None if err["type"] == "missing" else excerpt(err.get("input"))
        points.append(FailurePoint(loc=base, error_type=err["type"], message=err["msg"], received=received))
    return points


def classify_validation_error(points: list[FailurePoint]) -> FailureKind:
    """Business-rule-only failures are distinguished: they often mean the SOURCE is inconsistent."""
    if points and all(p.error_type == BUSINESS_RULE_ERROR_TYPE for p in points):
        return FailureKind.BUSINESS_RULE_VIOLATION
    return FailureKind.SCHEMA_VIOLATION
```

Then the points are rendered into the next user turn:

```python
def render_repair_feedback(
    kind: FailureKind,
    points: list[FailurePoint],
    *,
    attempt: int,
    max_attempts: int,
    max_points: int = MAX_POINTS_IN_PROMPT,
) -> str:
    """Build the user turn that follows a failed attempt."""
    lines = [
        f"<validation_feedback attempt=\"{attempt}\" of=\"{max_attempts}\" failure=\"{kind.value}\">",
        _KIND_GUIDANCE.get(kind, "Your previous output was rejected."),
    ]
    if points:
        lines.append("Problems to fix:")
        for i, p in enumerate(points[:max_points], start=1):
            got = f" (received: {p.received})" if p.received is not None else ""
            lines.append(f"{i}. {p.loc}: {p.message}{got}")
        if len(points) > max_points:
            lines.append(f"... and {len(points) - max_points} more problems of the same kind.")
    lines.append(
        "Return the COMPLETE corrected JSON object for the whole document (not a diff), following the same schema."
    )
    lines.append("</validation_feedback>")
    return "\n".join(lines)
```

Choices that matter in production:

- **Locations use JSONPath-like strings** (`invoices[1].line_items[0].amount`), which models handle reliably, rather than Pydantic's tuple form.
- **`received:` is included, except for missing fields.** Showing the model its own wrong value next to the rule it broke is the strongest repair signal you can give.
- **The list is capped at 20.** A 200-line error dump usually has one root cause (for example, every amount in European notation). Capping keeps the repair turn cheap and the root cause visible.
- **Per-kind guidance.** Business-rule failures get the anti-fabrication instruction ("Do NOT invent or adjust numbers just to make the arithmetic balance"). Truncation gets "compact output". The kind is also an XML attribute, which makes repair turns easy to find in logs.
- **"Return the COMPLETE corrected JSON."** Asking for a patch or diff saves output tokens but adds a merge step you must validate as well. A full re-emission is simpler and is checked by the same validator.

## The Self-Healing Loop

Evaluation is a pure function from a response to (model | failure kind | failure points). The checks are ordered from cheapest to most expensive:

```python
    def evaluate(self, response: LLMResponse) -> tuple[T | None, FailureKind | None, list[FailurePoint]]:
        """Pure function: response -> (model | None, failure kind, failure points)."""
        if response.stop_reason == "refusal":
            category = response.refusal_category or "unspecified"
            return None, FailureKind.REFUSAL, [
                FailurePoint(loc="$", error_type="refusal", message=f"model declined (category: {category})")
            ]
        if response.stop_reason == "max_tokens":
            # Never trust a truncated payload, even if the prefix happens to parse.
            return None, FailureKind.TRUNCATED, [
                FailurePoint(
                    loc="$",
                    error_type="max_tokens",
                    message=f"output truncated after {response.output_tokens} tokens",
                    received=excerpt(response.text[-80:]) if response.text else None,
                )
            ]
        if not response.text.strip():
            return None, FailureKind.EMPTY_RESPONSE, [
                FailurePoint(loc="$", error_type="empty", message="no text block in the response")
            ]
        try:
            # parse_float=Decimal: numeric literals stay exact; floats never touch money.
            data = json.loads(response.text, parse_float=Decimal)
        except json.JSONDecodeError as exc:
            return None, FailureKind.INVALID_JSON, [failure_point_from_json_error(exc)]
        try:
            return self._schema.model_validate(data), None, []
        except ValidationError as exc:
            points = failure_points_from_validation_error(exc)
            return None, classify_validation_error(points), points
```

Note that `max_tokens` is checked *before* parsing. Even when a truncated payload happens to parse (a closed array, say), it is incomplete. `test_truncation_escalates_max_tokens_and_skips_partial_parse` sends a complete JSON body with `stop_reason="max_tokens"` and expects a failure.

The main loop:

```python
    def extract(self, document: str, *, document_id: str | None = None) -> ExtractionSuccess[T] | DeadLetter:
        doc_hash = hashlib.sha256(document.encode("utf-8")).hexdigest()
        doc_id = document_id or doc_hash[:12]
        hints = derive_stimulus_hints(document) if self._config.use_stimulus_hints else []
        messages: list[MessageParam] = [
            {"role": "user", "content": [{"type": "text", "text": self._prompt.render_user(document, hints)}]}
        ]
        max_attempts = self._config.max_retries + 1
        max_tokens = self._config.max_tokens
        attempts: list[AttemptRecord] = []
        common = {"prompt_id": self._prompt.id, "schema_name": self._schema.__name__, "document_id": doc_id}

        for attempt_no in range(1, max_attempts + 1):
            started = self._clock()
            try:
                response = self._llm.complete(
                    system=self._prompt.system,
                    messages=messages,
                    output_schema=self._wire_schema,
                    max_tokens=max_tokens,
                )
            except LLMCallError as exc:
                logger.error(
                    "extraction transport failure",
                    extra={"document_id": doc_id, "attempt": attempt_no, "retryable": exc.retryable},
                )
                point = FailurePoint(loc="$", error_type="transport", message=str(exc))
                attempts.append(
                    AttemptRecord(
                        attempt=attempt_no,
                        stop_reason=None,
                        succeeded=False,
                        failure_kind=FailureKind.TRANSPORT_ERROR,
                        failure_points=[point],
                        max_tokens=max_tokens,
                        latency_ms=int((self._clock() - started) * 1000),
                    )
                )
                return self._dead_letter(
                    document, doc_hash, attempts, FailureKind.TRANSPORT_ERROR, [point],
                    retryable=exc.retryable, reason="LLM call failed; not a content problem", common=common,
                )

            parsed, kind, points = self.evaluate(response)
            record = AttemptRecord(
                attempt=attempt_no,
                stop_reason=response.stop_reason,
                succeeded=parsed is not None,
                failure_kind=kind,
                failure_points=points,
                raw_output_excerpt=excerpt(response.text, 400),
                max_tokens=max_tokens,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                latency_ms=int((self._clock() - started) * 1000),
            )
            attempts.append(record)

            if parsed is not None:
                logger.info(
                    "extraction succeeded",
                    extra={"document_id": doc_id, "attempts": attempt_no, "prompt": self._prompt.id},
                )
                return ExtractionSuccess[self._schema](data=parsed, attempts=attempts, **common)  # type: ignore[name-defined,valid-type]

            assert kind is not None  # for type checkers: failure always carries a kind
            logger.warning(
                "extraction attempt failed",
                extra={
                    "document_id": doc_id,
                    "attempt": attempt_no,
                    "failure_kind": kind.value,
                    "failure_count": len(points),
                },
            )
            if kind is FailureKind.REFUSAL and not self._config.retry_on_refusal:
                return self._dead_letter(
                    document, doc_hash, attempts, kind, points, retryable=False,
                    reason="model refused; refusals are not retried by policy", common=common,
                )
            if self._is_stalled(attempts, kind):
                return self._dead_letter(
                    document, doc_hash, attempts, kind, points, retryable=False,
                    reason="no progress: identical business-rule violations on consecutive attempts; "
                    "the source document is likely internally inconsistent",
                    common=common,
                )
            if attempt_no == max_attempts:
                break

            # ---- build the repair turn (append-only history) ----
            if response.assistant_content:
                messages.append({"role": "assistant", "content": response.assistant_content})
            if kind is FailureKind.TRUNCATED:
                max_tokens = min(max_tokens * 2, self._config.max_tokens_ceiling)
            _append_user_text(
                messages,
                render_repair_feedback(kind, points, attempt=attempt_no, max_attempts=max_attempts),
            )

        last = attempts[-1]
        assert last.failure_kind is not None
        return self._dead_letter(
            document, doc_hash, attempts, last.failure_kind, list(last.failure_points), retryable=False,
            reason=f"validation still failing after {len(attempts)} attempts ({self._config.max_retries} repairs)",
            common=common,
        )
```

Walkthrough:

1. **Attempt bookkeeping first.** Each call yields an `AttemptRecord` with stop reason, failure kind, failure points, a raw excerpt, the `max_tokens` used, token counts and latency. The audit trail is the product, not a debugging aid. It ends up in both `ExtractionSuccess` and `DeadLetter`.
2. **Transport errors exit immediately.** No semantic retry, and `retryable` is copied from the adapter.
3. **Refusals are terminal by policy** unless `retry_on_refusal=True`. When retried, the feedback is merged into the trailing user turn by `_append_user_text`, because a refusal may carry no content and an empty assistant turn would be invalid.
4. **Stall detection.** `_is_stalled` compares the current business-rule failure points with the previous attempt's. Identical points mean the model re-read the document and reached the same values, so the source is probably inconsistent:

```python
    def _is_stalled(self, attempts: list[AttemptRecord], kind: FailureKind) -> bool:
        """The model re-asserted the same values after seeing the feedback: more retries only burn tokens."""
        if not self._config.stop_on_no_progress or kind is not FailureKind.BUSINESS_RULE_VIOLATION:
            return False
        if len(attempts) < 2:
            return False
        previous, current = attempts[-2], attempts[-1]
        return previous.failure_kind is kind and previous.failure_points == current.failure_points
```

5. **Append-only repair turn.** The raw assistant blocks are replayed unchanged, followed by the feedback. On truncation `max_tokens` doubles up to `max_tokens_ceiling` (16000 by default, which keeps non-streaming calls well inside SDK HTTP timeouts; switch the adapter to streaming if you need more).
6. **Exhaustion produces a `DeadLetter`** whose `unresolved_failures` are the *last* attempt's failure points, the most useful starting point for a human.

The result types are plain Pydantic models, so they serialise straight onto a queue:

```python
class ExtractionSuccess(_Totals, Generic[T]):
    kind: Literal["success"] = "success"
    data: T

    @property
    def healed(self) -> bool:
        """True if at least one repair turn was needed."""
        return len(self.attempts) > 1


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

## Testing Offline with a Scripted Model

`ScriptedLLM` returns queued responses (or raises queued exceptions) and records a deep copy of every request:

```python
class ScriptedLLM:
    """Deterministic fake: returns queued responses (or raises queued exceptions) in order.

    Records a deep copy of every request so tests can assert on the exact repair
    prompt that was sent back to the "model".
    """

    def __init__(self, script: Iterable[LLMResponse | Exception]) -> None:
        self._script: list[LLMResponse | Exception] = list(script)
        self.calls: list[dict[str, Any]] = []

    @staticmethod
    def reply(text: str, *, stop_reason: str = "end_turn", refusal_category: str | None = None) -> LLMResponse:
        """Build a canned response; token usage is a deterministic ~4 chars/token estimate."""
        content = [{"type": "text", "text": text}] if text else []
        return LLMResponse(
            text=text,
            stop_reason=stop_reason,
            assistant_content=content,
            input_tokens=0,
            output_tokens=max(1, len(text) // 4) if text else 0,
            refusal_category=refusal_category,
        )

    @staticmethod
    def reply_json(payload: Any, **kwargs: Any) -> LLMResponse:
        return ScriptedLLM.reply(json.dumps(payload, separators=(",", ":")), **kwargs)

    @property
    def remaining(self) -> int:
        return len(self._script)

    def complete(
        self,
        *,
        system: str,
        messages: Sequence[MessageParam],
        output_schema: dict[str, Any],
        max_tokens: int,
    ) -> LLMResponse:
        self.calls.append(
            {
                "system": system,
                "messages": copy.deepcopy(list(messages)),
                "output_schema": output_schema,
                "max_tokens": max_tokens,
            }
        )
        if not self._script:
            raise LLMCallError("ScriptedLLM exhausted: more calls than scripted responses", retryable=False)
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        prompt_chars = len(system) + len(json.dumps(list(messages), default=str))
        return item.model_copy(update={"input_tokens": max(1, prompt_chars // 4)})
```

Recording deep copies is what lets tests assert on the *exact* repair conversation, for example that history is append-only:

```python
def test_history_is_append_only_across_repairs(invoice_payload: dict[str, Any]) -> None:
    extractor, llm = _extractor(
        [ScriptedLLM.reply("{oops"), ScriptedLLM.reply('{"invoices": 3}'), ScriptedLLM.reply_json(invoice_payload)]
    )
    outcome = extractor.extract(EMAIL)
    assert isinstance(outcome, ExtractionSuccess)
    second, third = llm.calls[1]["messages"], llm.calls[2]["messages"]
    assert third[: len(second)] == second  # earlier turns are never edited
    assert [m["role"] for m in third] == ["user", "assistant", "user", "assistant", "user"]
```

The real adapter is tested against a fake client object that returns genuine `anthropic.types.Message` / `BetaMessage` instances. That catches block-type handling and error-mapping bugs without a network connection (`tests/test_llm_adapter.py`).

## Naive vs. Production, Side by Side

Here is the anti-pattern this module replaces, kept in the package so its failures stay demonstrable:

```python
def naive_extract(call_model: Callable[[str], str], document: str) -> dict[str, Any] | None:
    """Ask for JSON, grab the first {...} span, hope for the best. Do not ship this."""
    raw = call_model(f"Extract the invoice from this email as JSON:\n\n{document}")
    match = _JSON_BLOCK.search(raw)
    if match is None:
        logger.warning("naive extractor: no JSON object found")
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        logger.warning("naive extractor: JSON decode failed: %s", exc)
        return None
    return parsed if isinstance(parsed, dict) else None
```

| Concern | `naive_extract` | `SelfHealingExtractor` |
|---|---|---|
| Syntax | regex + hope; chatty or fenced output breaks it | constrained decoding (`output_config.format`) |
| Money | JSON floats accepted (`0.30000000000000004`) | strings on the wire, `Decimal` in code, floats rejected |
| Dates | any string accepted | strict ISO-8601 + real-calendar check |
| Arithmetic | never checked | line, subtotal, tax-group and total invariants |
| Truncation | `None`, no reason | `TRUNCATED`, budget doubled, retried |
| Refusal | parsed as if it were content | detected via `stop_reason`, policy-driven |
| Failure output | `None` + a log line | typed `DeadLetter` with every attempt and failure point |
| Observability | none | attempt records, prompt version, tokens, cost |

`tests/test_feedback_prompts_naive.py::TestNaiveAntiPattern` pins these behaviours: the naive extractor accepts float drift and is broken by a trailing brace in commentary. Keep tests like this in your own codebase. They document *why* the extra machinery exists, for the next engineer who wants to "simplify" it away.

**Alternative: Instructor.** The `instructor` library wraps the same idea (Pydantic response models plus validation-error re-asking) behind a decorator-style API and supports many providers. It is a reasonable choice for prototypes. The explicit loop here exists because production needs things a generic wrapper hides: `stop_reason`-aware branching, append-only histories with thinking blocks, stall detection, cost accounting and a typed dead-letter contract.
