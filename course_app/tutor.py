"""AI tutor: answers per-topic doubts, generates reinforcement questions, grades answers.

Two interchangeable backends behind the ``Tutor`` protocol:

* ``ClaudeTutor``  - Claude via the official ``anthropic`` SDK (streaming, adaptive
  thinking, prompt caching of the stable course context, server-side refusal fallback).
* ``OfflineTutor`` - no credentials needed. Retrieves the most relevant passages from
  the module text with BM25 and grades open answers by rubric coverage. Lets the app
  (and its tests) run anywhere.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel, Field, ValidationError

from .content import CourseModule, Lesson, QuizQuestion, Topic

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
MAX_HISTORY_TURNS = 12
MAX_TOPIC_CHARS = 24_000


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20_000)


class GeneratedQuestion(BaseModel):
    question: str
    type: Literal["mcq", "open"]
    options: list[str] = Field(default_factory=list)
    answer: int | None = None
    explanation: str
    reference_answer: str = ""
    rubric: list[str] = Field(default_factory=list)


class Grade(BaseModel):
    score: int = Field(ge=0, le=100)
    verdict: Literal["correct", "partially_correct", "incorrect"]
    feedback: str
    missing_points: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class TopicContext:
    module: CourseModule
    lesson: Lesson
    topic: Topic | None

    @property
    def label(self) -> str:
        where = f"Module {self.module.meta.number}: {self.module.meta.title} > {self.lesson.title}"
        return f"{where} > {self.topic.title}" if self.topic else where

    def material(self) -> str:
        if self.topic is not None:
            body = f"## {self.topic.title}\n\n{self.topic.markdown}"
        else:
            body = "\n\n".join(f"## {t.title}\n\n{t.markdown}" for t in self.lesson.topics)
        if len(body) > MAX_TOPIC_CHARS:
            body = body[:MAX_TOPIC_CHARS] + "\n\n[... section truncated for length ...]"
        return body


class Tutor(Protocol):
    name: str

    def stream_answer(self, ctx: TopicContext, question: str, history: list[ChatTurn]) -> Iterator[str]: ...

    def generate_question(self, ctx: TopicContext, kind: Literal["mcq", "open"]) -> GeneratedQuestion: ...

    def grade(self, ctx: TopicContext, question: str, reference: str, rubric: list[str], answer: str) -> Grade: ...


# --------------------------------------------------------------------------- prompts

TUTOR_SYSTEM = """You are the teaching assistant for the course "Full-Stack Generative AI & \
Autonomous Agent Systems", whose learners are senior software engineers moving into AI engineering.

How to answer:
- Ground every answer in the course material provided for the current topic. If the question goes \
beyond it, say so briefly and then answer from solid engineering knowledge.
- Be technically precise and code-first: prefer a short Python snippet, a formula, or an ASCII \
flow over metaphors. Keep answers focused (usually under 350 words) unless asked for depth.
- When the learner reveals a misconception, name it explicitly and correct it.
- End with one short "Check yourself:" question that reinforces the concept (do not answer it).
- Never invent APIs. When unsure about a library or API detail, say what to verify and where."""

MODULE_CONTEXT = """<module id="{id}" number="{number}">
<title>{title}</title>
<summary>{summary}</summary>
<learning_objectives>
{objectives}
</learning_objectives>
</module>"""


def _module_block(module: CourseModule) -> str:
    m = module.meta
    return MODULE_CONTEXT.format(
        id=m.id,
        number=m.number,
        title=m.title,
        summary=m.summary,
        objectives="\n".join(f"- {o}" for o in m.learning_objectives),
    )


def _topic_message(ctx: TopicContext) -> str:
    return (
        f"<current_topic location=\"{ctx.label}\">\n{ctx.material()}\n</current_topic>\n\n"
        "The learner is studying the topic above. Their messages follow."
    )


# --------------------------------------------------------------------------- Claude backend


class ClaudeTutor:
    """Claude-backed tutor using the ``anthropic`` SDK."""

    name = "claude"

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "medium") -> None:
        import anthropic  # imported lazily so offline mode never needs the SDK configured

        self._anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=3, timeout=120.0)
        self.model = model
        self.effort = effort

    def _system(self, ctx: TopicContext) -> list[dict[str, object]]:
        # Stable across every topic in a module; the volatile topic text goes in messages.
        return [
            {"type": "text", "text": TUTOR_SYSTEM},
            {"type": "text", "text": _module_block(ctx.module)},
        ]

    def _messages(self, ctx: TopicContext, question: str, history: list[ChatTurn]) -> list[dict[str, object]]:
        turns = history[-MAX_HISTORY_TURNS:]
        # Conversation must start with a user turn; drop a dangling leading assistant turn.
        while turns and turns[0].role == "assistant":
            turns = turns[1:]
        merged: list[tuple[str, str]] = []
        for role, text in [(t.role, t.content) for t in turns] + [("user", question)]:
            if merged and merged[-1][0] == role:  # roles must alternate
                merged[-1] = (role, f"{merged[-1][1]}\n\n{text}")
            else:
                merged.append((role, text))
        messages: list[dict[str, object]] = [{"role": r, "content": c} for r, c in merged]
        # The topic material is identical on every turn of this chat, so it sits in the
        # first user message behind a cache breakpoint; follow-ups re-read it from cache.
        messages[0]["content"] = [
            {"type": "text", "text": _topic_message(ctx), "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": merged[0][1]},
        ]
        return messages

    def stream_answer(self, ctx: TopicContext, question: str, history: list[ChatTurn]) -> Iterator[str]:
        anthropic = self._anthropic
        try:
            with self.client.beta.messages.stream(
                model=self.model,
                max_tokens=16_000,
                system=self._system(ctx),
                messages=self._messages(ctx, question, history),
                thinking={"type": "adaptive"},
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ) as stream:
                yield from stream.text_stream
                final = stream.get_final_message()
            if final.stop_reason == "refusal":
                yield "\n\n_The model declined to answer this request. Try rephrasing the question._"
            elif final.stop_reason == "max_tokens":
                yield "\n\n_(Answer truncated — ask a narrower follow-up.)_"
        except anthropic.AuthenticationError:
            logger.exception("Claude authentication failed")
            yield "\n\n**Tutor error:** Anthropic credentials were rejected. Check `ANTHROPIC_API_KEY`."
        except anthropic.RateLimitError:
            logger.warning("Claude rate limited")
            yield "\n\n**Tutor error:** rate limited by the API. Wait a moment and ask again."
        except anthropic.APIStatusError as exc:
            logger.exception("Claude API error %s", exc.status_code)
            yield f"\n\n**Tutor error:** API returned HTTP {exc.status_code}."
        except anthropic.APIConnectionError:
            logger.exception("Claude connection error")
            yield "\n\n**Tutor error:** could not reach the Anthropic API."

    def _structured(self, ctx: TopicContext, instruction: str, schema: type[BaseModel], effort: str) -> BaseModel:
        response = self.client.messages.parse(
            model=self.model,
            max_tokens=8_000,
            system=self._system(ctx),
            messages=[{"role": "user", "content": f"{_topic_message(ctx)}\n\n{instruction}"}],
            output_config={"effort": effort},
            output_format=schema,
        )
        if response.stop_reason == "refusal" or response.parsed_output is None:
            raise RuntimeError(f"Structured call did not produce output (stop_reason={response.stop_reason})")
        return response.parsed_output

    def generate_question(self, ctx: TopicContext, kind: Literal["mcq", "open"]) -> GeneratedQuestion:
        if kind == "mcq":
            instruction = (
                "Write ONE new multiple-choice question that tests real understanding of this topic "
                "(a scenario, a code-reading or a debugging question beats recall). Give exactly 4 "
                "options, `answer` as the 0-based index of the single correct option, and an "
                "explanation covering why each distractor is wrong. Set type to \"mcq\"."
            )
        else:
            instruction = (
                "Write ONE new open-ended question that makes the learner explain, design or debug "
                "something from this topic in 3-8 sentences. Provide a model `reference_answer` and "
                "a `rubric` of 3-5 key points a good answer must contain, plus a one-line "
                "`explanation` of what the question tests. Set type to \"open\"."
            )
        result = self._structured(ctx, instruction, GeneratedQuestion, "low")
        assert isinstance(result, GeneratedQuestion)
        result.type = kind
        if kind == "mcq" and (result.answer is None or not 0 <= result.answer < len(result.options)):
            raise RuntimeError("Generated MCQ had an invalid answer index")
        return result

    def grade(self, ctx: TopicContext, question: str, reference: str, rubric: list[str], answer: str) -> Grade:
        instruction = (
            "Grade the learner's answer to the question below against the reference answer and rubric. "
            "Score 0-100. Be strict about technical correctness but accept different wording. In "
            "`feedback`, address the learner directly: what they got right, what is wrong or missing, "
            "and how to fix their mental model. List uncovered rubric points in `missing_points`.\n\n"
            f"<question>{question}</question>\n<reference_answer>{reference}</reference_answer>\n"
            f"<rubric>{json.dumps(rubric)}</rubric>\n<learner_answer>{answer}</learner_answer>"
        )
        result = self._structured(ctx, instruction, Grade, "low")
        assert isinstance(result, Grade)
        return result


# --------------------------------------------------------------------------- offline backend

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOP = frozenset(
    "a an the and or of to in on for with is are was were be been it this that these those as at by "
    "from how what why when which who do does did can could should would i you we they my your our "
    "not no if then than so into about over under vs".split()
)


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP and len(t) > 1]


@dataclass
class _Passage:
    where: str
    text: str
    tokens: list[str] = field(default_factory=list)


def _passages(module: CourseModule) -> list[_Passage]:
    out: list[_Passage] = []
    for key, _ in module.lesson_keys():
        lesson = module.lesson(key)
        if lesson is None:
            continue
        for topic in lesson.topics:
            for block in re.split(r"\n\s*\n", topic.markdown):
                block = block.strip()
                if len(block) < 40:
                    continue
                out.append(_Passage(f"{lesson.title} › {topic.title}", block, _tokens(block)))
    return out


class OfflineTutor:
    """Credential-free tutor: BM25 retrieval over module text + rubric-coverage grading."""

    name = "offline"

    def __init__(self) -> None:
        self._index: dict[str, list[_Passage]] = {}

    def _bm25(self, module: CourseModule, query: str, k: int = 3, prefer: str | None = None) -> list[_Passage]:
        passages = self._index.setdefault(module.id, _passages(module))
        q = _tokens(query)
        if not passages or not q:
            return []
        n = len(passages)
        avgdl = sum(len(p.tokens) for p in passages) / n or 1.0
        df: Counter[str] = Counter()
        for p in passages:
            df.update(set(p.tokens))
        scored: list[tuple[float, _Passage]] = []
        for p in passages:
            tf = Counter(p.tokens)
            dl = len(p.tokens) or 1
            score = 0.0
            for term in q:
                if term not in tf:
                    continue
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * tf[term] * 2.2 / (tf[term] + 1.2 * (0.25 + 0.75 * dl / avgdl))
            if prefer and prefer in p.where:
                score *= 1.25  # nudge toward the topic the learner is reading
            if score > 0:
                scored.append((score, p))
        scored.sort(key=lambda sp: sp[0], reverse=True)
        return [p for _, p in scored[:k]]

    def stream_answer(self, ctx: TopicContext, question: str, history: list[ChatTurn]) -> Iterator[str]:
        prefer = ctx.topic.title if ctx.topic else None
        hits = self._bm25(ctx.module, question, k=3, prefer=prefer)
        yield (
            "_Offline tutor mode (no Anthropic credentials found). Showing the most relevant course "
            "passages. Set `ANTHROPIC_API_KEY` and restart for full AI answers._\n\n"
        )
        if not hits:
            yield "I couldn't find passages in this module matching your question. Try different keywords."
            return
        for hit in hits:
            yield f"**From _{hit.where}_:**\n\n{hit.text}\n\n---\n\n"

    def generate_question(self, ctx: TopicContext, kind: Literal["mcq", "open"]) -> GeneratedQuestion:
        raise RuntimeError("Question generation needs the Claude tutor; serving the curated question bank instead.")

    def grade(self, ctx: TopicContext, question: str, reference: str, rubric: list[str], answer: str) -> Grade:
        points = rubric or [reference]
        answer_tokens = set(_tokens(answer))
        covered: list[str] = []
        missing: list[str] = []
        for point in points:
            pt = set(_tokens(point))
            overlap = len(pt & answer_tokens) / len(pt) if pt else 0.0
            (covered if overlap >= 0.4 else missing).append(point)
        score = round(100 * len(covered) / len(points)) if points else 0
        verdict: Literal["correct", "partially_correct", "incorrect"] = (
            "correct" if score >= 80 else "partially_correct" if score >= 40 else "incorrect"
        )
        feedback = (
            "Offline keyword grading (approximate). "
            f"You covered {len(covered)} of {len(points)} key points. Compare with the reference answer."
        )
        return Grade(score=score, verdict=verdict, feedback=feedback, missing_points=missing)


def has_anthropic_credentials() -> bool:
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    return bool(os.environ.get("ANTHROPIC_PROFILE"))


def build_tutor(mode: str | None = None) -> Tutor:
    """``mode``: "claude", "offline" or None/"auto" (Claude when credentials exist)."""
    mode = (mode or os.environ.get("COURSE_TUTOR_MODE") or "auto").lower()
    if mode == "offline" or (mode == "auto" and not has_anthropic_credentials()):
        logger.info("Using offline tutor")
        return OfflineTutor()
    try:
        tutor = ClaudeTutor(
            model=os.environ.get("COURSE_TUTOR_MODEL", DEFAULT_MODEL),
            effort=os.environ.get("COURSE_TUTOR_EFFORT", "medium"),
        )
    except Exception:  # noqa: BLE001 - any SDK/config failure degrades to offline mode
        logger.exception("Could not initialise Claude tutor; falling back to offline mode")
        return OfflineTutor()
    logger.info("Using Claude tutor (%s)", tutor.model)
    return tutor


def grade_mcq(question: QuizQuestion, choice: int) -> dict[str, object]:
    correct = question.answer == choice
    return {
        "correct": correct,
        "answer": question.answer,
        "explanation": question.explanation,
    }


__all__ = [
    "ChatTurn",
    "ClaudeTutor",
    "GeneratedQuestion",
    "Grade",
    "OfflineTutor",
    "TopicContext",
    "Tutor",
    "ValidationError",
    "build_tutor",
    "grade_mcq",
    "has_anthropic_credentials",
]
