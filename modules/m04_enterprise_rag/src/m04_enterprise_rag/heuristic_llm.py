"""A deterministic, offline stand-in for Claude that genuinely reads the prompt.

It parses the XML-tagged prompts built in :mod:`prompts` and produces each
structured output with transparent heuristics (extractive answering,
sentence-split claim extraction, lexical NLI). It lets the labs run end to end
with no API key and gives reproducible numbers - but it has no world
knowledge, so offline HyDE adds little and paraphrased questions fare worse
than with Claude. Treat its scores as a smoke test, not a benchmark.
"""

from __future__ import annotations

import html
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar, cast

from pydantic import BaseModel

from .errors import LLMError
from .judges import LexicalEntailmentJudge
from .rerank import LexicalCrossScorer
from .schemas import (
    CitedAnswer,
    CitedClaim,
    ClaimVerdict,
    ClaimVerdicts,
    ContextVerdict,
    ContextVerdicts,
    ExtractedClaims,
    GeneratedQuestions,
    HypotheticalDocuments,
    QueryVariants,
    StepBackQuestion,
    SyntheticQA,
)
from .text_utils import STOPWORDS, content_terms, split_sentences, tokenize

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# The opening tag sits on one line; section attributes may contain '>' (breadcrumbs).
_SOURCE_RE = re.compile(r'<source id="([^"]+)"[^\n]*>\n(.*?)\n</source>', re.DOTALL)
_CLAIM_RE = re.compile(r'<claim index="(\d+)">(.*?)</claim>', re.DOTALL)
_CELL_RE = re.compile(r"<t[hd][^>]*>(.*?)</t[hd]>", re.IGNORECASE | re.DOTALL)
_FOOTNOTE_REF_RE = re.compile(r"\[\^[^\]]+\]")
_MARKER_RE = re.compile(r"\s*\[\d+(?:,\s*\d+)*\]")
_SEPARATOR_ROW_RE = re.compile(r"^\|?[\s:|-]+\|?$")
_NONCOMMITTAL_RE = re.compile(
    r"(i (do not|don't) know|cannot answer|can't answer|not enough information|unable to answer|"
    r"no information|i can't answer|sources do not)",
    re.IGNORECASE,
)
_ROW_FACT_RE = re.compile(r"^For (.+?), (.+?) is ")
_QUESTION_WORDS = {"what", "which", "who", "how", "when", "where", "why", "is", "are", "does", "do", "can", "may"}


def _tag(prompt: str, name: str) -> str:
    match = re.search(rf"<{name}>(.*?)</{name}>", prompt, re.DOTALL)
    return match.group(1).strip() if match else ""


def _int_tag(prompt: str, name: str, default: int) -> int:
    value = _tag(prompt, name)
    return int(value) if value.isdigit() else default


@dataclass(frozen=True)
class _Unit:
    """An answerable unit extracted from a source: a sentence, footnote or table-row fact."""

    text: str
    source_id: str
    source_rank: int


def _clean(text: str) -> str:
    return " ".join(_FOOTNOTE_REF_RE.sub("", html.unescape(text)).split())


def _row_fact(header: list[str], row: list[str], question: str) -> str:
    """Render one table row as a sentence, keeping the columns the question asks about."""
    if not row:
        return ""
    label = row[0]
    q_terms = set(content_terms(question))
    scored = [
        (len(q_terms & set(content_terms(h))), i) for i, h in enumerate(header[1:], start=1) if i < len(row)
    ]
    best = max((s for s, _ in scored), default=0)
    columns = [i for s, i in scored if s == best and best > 0] or [i for _, i in scored]
    if len(row) > 2 and 1 not in columns and not any(ch.isdigit() for ch in row[1]):
        label = f"{label} ({row[1]})"  # descriptive second column, e.g. example cities
    parts = [f"{header[i]} is {row[i]}" for i in columns]
    return f"For {label}, " + "; ".join(parts) + "."


def _units_from_source(source_id: str, rank: int, text: str, question: str) -> list[_Unit]:
    units: list[_Unit] = []
    lines = [ln for ln in text.splitlines() if not (ln.startswith("[") and ln.endswith("]") and "^" not in ln)]
    md_rows = [ln.strip() for ln in lines if ln.strip().startswith("|")]
    if md_rows:
        cells = [[_clean(c) for c in r.strip("|").split("|")] for r in md_rows if not _SEPARATOR_ROW_RE.match(r)]
        if len(cells) > 1:
            units.extend(_Unit(_row_fact(cells[0], r, question), source_id, rank) for r in cells[1:])
    html_rows = re.findall(r"<tr\b.*?</tr>", text, re.IGNORECASE | re.DOTALL)
    if len(html_rows) > 1:
        cells = [[_clean(c) for c in _CELL_RE.findall(r)] for r in html_rows]
        units.extend(_Unit(_row_fact(cells[0], r, question), source_id, rank) for r in cells[1:])
    prose = "\n".join(
        ln for ln in lines if not ln.strip().startswith(("|", "<")) and ln.strip() not in {"Footnotes:"}
    )
    for sentence in split_sentences(prose):
        sentence = re.sub(r"^\[\^[^\]]+\]:\s*", "", sentence)
        cleaned = _clean(sentence)
        # Lead-ins such as "The following rates apply:" introduce a fact; they are not one.
        if len(content_terms(cleaned)) >= 3 and not cleaned.endswith(":"):
            units.append(_Unit(cleaned, source_id, rank))
    return [u for u in units if u.text]


class HeuristicLLM:
    """Offline LLM: dispatches on the requested schema and answers from the prompt."""

    def __init__(
        self, min_answer_score: float = 0.35, second_claim_ratio: float = 0.75, rank_prior: float = 0.05
    ) -> None:
        self.rank_prior = rank_prior
        self.scorer = LexicalCrossScorer()
        self.nli = LexicalEntailmentJudge()
        self.min_answer_score = min_answer_score
        self.second_claim_ratio = second_claim_ratio
        self._handlers: dict[type[BaseModel], Callable[[str], BaseModel]] = {
            HypotheticalDocuments: self._hyde,
            QueryVariants: self._multi_query,
            StepBackQuestion: self._step_back,
            CitedAnswer: self._answer,
            ExtractedClaims: self._extract_claims,
            ClaimVerdicts: self._nli,
            GeneratedQuestions: self._generate_questions,
            ContextVerdicts: self._context_relevance,
            SyntheticQA: self._synthetic_qa,
        }

    def generate(self, *, system: str, prompt: str, schema: type[T], max_tokens: int = 2048) -> T:
        handler = self._handlers.get(schema)
        if handler is None:
            raise LLMError(f"HeuristicLLM does not support schema {schema.__name__}")
        return cast(T, handler(prompt))

    # ---- query transformation ---------------------------------------------------------

    @staticmethod
    def _statement(question: str) -> str:
        words = question.rstrip("?").split()
        while words and words[0].lower() in _QUESTION_WORDS:
            words = words[1:]
        return " ".join(words)

    def _hyde(self, prompt: str) -> HypotheticalDocuments:
        question = _tag(prompt, "question")
        n = _int_tag(prompt, "num_passages", 1)
        body = self._statement(question)
        templates = [
            f"Policy: {body}. The applicable limit, approver and conditions are set out in this section.",
            f"Under the travel and expense policy, {body} is governed by the caps and approvals below.",
            f"Employees should note the rules for {body}, including any exceptions in the footnotes.",
        ]
        return HypotheticalDocuments(passages=[templates[i % len(templates)] for i in range(n)])

    def _multi_query(self, prompt: str) -> QueryVariants:
        question = _tag(prompt, "question")
        n = _int_tag(prompt, "num_queries", 3)
        keywords = " ".join(t for t in tokenize(question) if t not in STOPWORDS)
        body = self._statement(question)
        variants = [keywords, f"policy rules for {body}", f"limit cap approval {keywords}"]
        return QueryVariants(queries=[v for v in variants if v][:n])

    def _step_back(self, prompt: str) -> StepBackQuestion:
        question = _tag(prompt, "question")
        nouns = [t for t in tokenize(question) if t not in STOPWORDS and not t[0].isdigit()][:3]
        topic = " ".join(nouns) or "this topic"
        return StepBackQuestion(step_back_question=f"What are the general policy rules about {topic}?")

    # ---- grounded answering -----------------------------------------------------------

    def _answer(self, prompt: str) -> CitedAnswer:
        question = _tag(prompt, "question")
        sources = _SOURCE_RE.findall(prompt)
        if not question or not sources:
            return CitedAnswer(answerable=False, claims=[], insufficient_context_reason="no sources provided")
        units = [u for rank, (sid, text) in enumerate(sources) for u in _units_from_source(sid, rank, text, question)]
        # Lexical score with a small prior for the re-ranker's ordering of sources.
        scored = sorted(
            ((self.scorer.pair_score(question, u.text) - self.rank_prior * u.source_rank, u) for u in units),
            key=lambda pair: (-pair[0], pair[1].source_rank),
        )
        if not scored or scored[0][0] < self.min_answer_score:
            return CitedAnswer(
                answerable=False,
                claims=[],
                insufficient_context_reason="no source sentence addresses the question",
            )
        best_score = scored[0][0]
        chosen = [scored[0][1]]
        for score, unit in scored[1:]:
            if len(chosen) == 2:
                break
            if score >= best_score * self.second_claim_ratio and unit.text != chosen[0].text:
                chosen.append(unit)
        claims = [CitedClaim(text=u.text, chunk_ids=[u.source_id]) for u in chosen]
        return CitedAnswer(answerable=True, claims=claims, insufficient_context_reason="")

    # ---- evaluation -------------------------------------------------------------------

    def _extract_claims(self, prompt: str) -> ExtractedClaims:
        answer = _MARKER_RE.sub("", _tag(prompt, "answer"))
        return ExtractedClaims(claims=[s for s in split_sentences(answer) if len(content_terms(s)) >= 2])

    def _nli(self, prompt: str) -> ClaimVerdicts:
        context = _tag(prompt, "context")
        verdicts: list[ClaimVerdict] = []
        for index, claim in _CLAIM_RE.findall(prompt):
            judged = self.nli.judge_one(claim, context)
            verdicts.append(
                ClaimVerdict(
                    index=int(index),
                    verdict="supported" if judged.supported else "not_supported",
                    reason=judged.reason,
                )
            )
        return ClaimVerdicts(verdicts=verdicts)

    def _generate_questions(self, prompt: str) -> GeneratedQuestions:
        answer = _MARKER_RE.sub("", _tag(prompt, "answer"))
        n = _int_tag(prompt, "num_questions", 3)
        noncommittal = bool(_NONCOMMITTAL_RE.search(answer)) or not answer.strip()
        sentences = split_sentences(answer) or [answer]
        questions = [f"What does the policy say about {self._statement(s).rstrip('.')}?" for s in sentences]
        while len(questions) < n:
            questions.append(f"What is the rule regarding {' '.join(content_terms(answer)[:6])}?")
        return GeneratedQuestions(questions=questions[:n], noncommittal=noncommittal)

    def _context_relevance(self, prompt: str) -> ContextVerdicts:
        question = _tag(prompt, "question")
        return ContextVerdicts(
            verdicts=[
                ContextVerdict(source_id=sid, relevant=self.scorer.pair_score(question, text) >= 0.4)
                for sid, text in _SOURCE_RE.findall(prompt)
            ]
        )

    def _synthetic_qa(self, prompt: str) -> SyntheticQA:
        sources = _SOURCE_RE.findall(prompt)
        if not sources:
            raise LLMError("synthetic QA prompt contained no <source>")
        sid, text = sources[0]
        units = _units_from_source(sid, 0, text, "")
        if not units:
            raise LLMError(f"source {sid} has no usable sentences")
        # Prefer specific, fact-dense units: money amounts first, then the longest sentence.
        unit = max(units, key=lambda u: ("$" in u.text, len(content_terms(u.text))))
        row = _ROW_FACT_RE.match(unit.text)
        if row:
            label, header = row.group(1), row.group(2)
            question = f"What is the {header} for {label}?"
        else:
            terms = [t for t in tokenize(unit.text) if t not in STOPWORDS and not t[0].isdigit()][:7]
            question = f"What does the policy say about {' '.join(terms)}?"
        return SyntheticQA(question=question, ground_truth=unit.text)

