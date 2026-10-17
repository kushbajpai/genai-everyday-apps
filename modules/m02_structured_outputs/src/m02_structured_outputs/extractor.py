"""Self-healing, schema-constrained extraction loop.

Control flow for one document::

    attempt 1: [user: hints + document] ------------------------> LLM
    evaluate:  stop_reason -> text -> json.loads -> Pydantic model + business rules
    ok?        return ExtractionSuccess
    failed?    append [assistant: raw blocks] + [user: validation feedback]
               (truncation also doubles max_tokens up to a ceiling)
    attempt N: ... until max_retries repair turns are used
    exhausted: return DeadLetter (typed, with every attempt's failure points)

The loop is generic over the target Pydantic model ``T``; the invoice lab and
the capstone ``ResilientDataExtractor`` are thin configurations of it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Generic, Literal, TypeVar

from anthropic import transform_schema
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .feedback import (
    FailureKind,
    FailurePoint,
    classify_validation_error,
    excerpt,
    failure_point_from_json_error,
    failure_points_from_validation_error,
    render_repair_feedback,
)
from .llm import LLMCallError, LLMResponse, MessageParam, StructuredLLM, estimate_cost_usd
from .prompts import PromptSpec, derive_stimulus_hints

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class ExtractorConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_retries: int = Field(default=3, ge=0, le=10, description="Repair turns after the first attempt.")
    max_tokens: int = Field(default=4096, ge=256)
    max_tokens_ceiling: int = Field(
        default=16000, ge=256, description="Upper bound when escalating after truncation (non-streaming safe)."
    )
    retry_on_refusal: bool = Field(default=False, description="Refusals are terminal unless explicitly enabled.")
    use_stimulus_hints: bool = True
    stop_on_no_progress: bool = Field(
        default=True,
        description="Dead-letter early when two consecutive attempts fail with identical business-rule violations.",
    )


class AttemptRecord(BaseModel):
    """Audit trail for one LLM call."""

    model_config = ConfigDict(frozen=True)

    attempt: int
    stop_reason: str | None
    succeeded: bool
    failure_kind: FailureKind | None = None
    failure_points: list[FailurePoint] = Field(default_factory=list)
    raw_output_excerpt: str = ""
    max_tokens: int
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0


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


type ExtractionOutcome[M: BaseModel] = ExtractionSuccess[M] | DeadLetter


def _append_user_text(messages: list[MessageParam], text: str) -> None:
    """Append a user text block, merging into a trailing user turn to keep roles alternating."""
    if messages and messages[-1]["role"] == "user":
        messages[-1]["content"].append({"type": "text", "text": text})
    else:
        messages.append({"role": "user", "content": [{"type": "text", "text": text}]})


class SelfHealingExtractor(Generic[T]):
    """Schema-constrained extraction with reflective validation-feedback retries."""

    def __init__(
        self,
        llm: StructuredLLM,
        schema: type[T],
        prompt: PromptSpec,
        *,
        config: ExtractorConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._llm = llm
        self._schema = schema
        self._prompt = prompt
        self._config = config or ExtractorConfig()
        self._clock = clock
        # Computed once: the strict wire schema (unsupported keywords folded into descriptions).
        self._wire_schema: dict[str, Any] = transform_schema(schema.model_json_schema())

    @property
    def wire_schema(self) -> dict[str, Any]:
        return self._wire_schema

    @property
    def config(self) -> ExtractorConfig:
        return self._config

    # ---------------------------------------------------------------- evaluation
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

    # ---------------------------------------------------------------- main loop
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

    def _is_stalled(self, attempts: list[AttemptRecord], kind: FailureKind) -> bool:
        """The model re-asserted the same values after seeing the feedback: more retries only burn tokens."""
        if not self._config.stop_on_no_progress or kind is not FailureKind.BUSINESS_RULE_VIOLATION:
            return False
        if len(attempts) < 2:
            return False
        previous, current = attempts[-2], attempts[-1]
        return previous.failure_kind is kind and previous.failure_points == current.failure_points

    def _dead_letter(
        self,
        document: str,
        doc_hash: str,
        attempts: list[AttemptRecord],
        kind: FailureKind,
        points: list[FailurePoint],
        *,
        retryable: bool,
        reason: str,
        common: dict[str, str],
    ) -> DeadLetter:
        letter = DeadLetter(
            attempts=attempts,
            document_sha256=doc_hash,
            document_excerpt=excerpt(document, 300),
            final_failure_kind=kind,
            retryable=retryable,
            unresolved_failures=points,
            reason=reason,
            **common,
        )
        logger.error(
            "extraction dead-lettered",
            extra={
                "document_id": letter.document_id,
                "dead_letter_id": letter.dead_letter_id,
                "failure_kind": kind.value,
                "attempts": len(attempts),
            },
        )
        return letter
