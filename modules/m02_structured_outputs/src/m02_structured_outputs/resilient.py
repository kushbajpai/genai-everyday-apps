"""Capstone benchmark solution: ``ResilientDataExtractor`` for financial reports.

Contract:

* Input: unstructured financial report text.
* Output: ``ExtractionSuccess[FinancialReport]`` or a typed ``DeadLetter``.
* At most 3 self-healing retry cycles (1 initial attempt + up to 3 repairs).
* Every dead letter is published to a ``DeadLetterSink`` (JSONL file, queue, ...)
  before being returned, so no failed document is ever silently dropped.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Final, Protocol

from pydantic import BaseModel, ConfigDict, Field

from .extractor import DeadLetter, ExtractionSuccess, ExtractorConfig, SelfHealingExtractor
from .llm import StructuredLLM
from .prompts import REPORT_PROMPT, PromptSpec
from .reports import FinancialReport

logger = logging.getLogger(__name__)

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
