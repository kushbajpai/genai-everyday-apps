"""Course content loader.

Reads every ``modules/mNN_<slug>/`` directory (see ``modules/CONTENT_CONTRACT.md``),
splits each lesson into H2 *topics*, and exposes typed, cached views for the API.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from functools import cached_property
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)

LESSON_ORDER: tuple[tuple[str, str], ...] = (
    ("01_theory", "Conceptual Deep-Dive & Architecture"),
    ("02_code", "Hands-on Code Implementation"),
    ("03_lab", "Practical Lab"),
    ("04_assignment", "Capstone Assignment"),
    ("05_solution", "Benchmark Solution & Tests"),
)

_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_SLUG_STRIP_RE = re.compile(r"[^a-z0-9\s-]")
_SLUG_SPACE_RE = re.compile(r"[\s-]+")


def slugify(text: str) -> str:
    """GitHub-style heading slug: lowercase, drop punctuation, spaces -> hyphens."""
    cleaned = _SLUG_STRIP_RE.sub("", text.strip().lower().replace("`", ""))
    return _SLUG_SPACE_RE.sub("-", cleaned).strip("-") or "section"


class Topic(BaseModel):
    id: str
    title: str
    markdown: str


class Lesson(BaseModel):
    key: str
    label: str
    title: str
    intro: str
    topics: list[Topic]

    def topic(self, topic_id: str) -> Topic | None:
        return next((t for t in self.topics if t.id == topic_id), None)


class LessonSummary(BaseModel):
    key: str
    label: str
    title: str
    topics: list[dict[str, str]]


class QuizQuestion(BaseModel):
    id: str
    lesson: str
    topic: str
    type: Literal["mcq", "open"]
    question: str
    options: list[str] = Field(default_factory=list)
    answer: int | None = None
    explanation: str = ""
    reference_answer: str = ""
    rubric: list[str] = Field(default_factory=list)

    @property
    def topic_id(self) -> str:
        return slugify(self.topic)

    def public(self) -> dict[str, object]:
        """Learner-facing view: never leaks the answer key."""
        data: dict[str, object] = {
            "id": self.id,
            "lesson": self.lesson,
            "topic": self.topic,
            "topic_id": self.topic_id,
            "type": self.type,
            "question": self.question,
        }
        if self.type == "mcq":
            data["options"] = self.options
        return data


class ModuleMeta(BaseModel):
    id: str
    number: int
    slug: str
    title: str
    tier: int
    tier_name: str = ""
    summary: str = ""
    learning_objectives: list[str] = Field(default_factory=list)
    prerequisites: list[str] = Field(default_factory=list)
    estimated_hours: float | None = None
    run_tests: str = ""


def parse_lesson(key: str, label: str, text: str) -> Lesson:
    """Split markdown into H1 title, intro (pre-first-H2) and H2 topics.

    Headings inside fenced code blocks are ignored, so ``## comment`` lines in a
    bash snippet never create phantom topics.
    """
    title = label
    intro_lines: list[str] = []
    topics: list[Topic] = []
    current_title: str | None = None
    current_lines: list[str] = []
    seen_ids: dict[str, int] = {}
    in_fence = False

    def flush() -> None:
        if current_title is None:
            return
        base = slugify(current_title)
        count = seen_ids.get(base, 0)
        seen_ids[base] = count + 1
        topic_id = base if count == 0 else f"{base}-{count}"
        topics.append(
            Topic(id=topic_id, title=current_title, markdown="\n".join(current_lines).strip())
        )

    for line in text.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        if not in_fence and line.startswith("# ") and title == label and not topics and current_title is None:
            title = line[2:].strip()
            continue
        if not in_fence and line.startswith("## "):
            flush()
            current_title = line[3:].strip()
            current_lines = []
            continue
        (current_lines if current_title is not None else intro_lines).append(line)
    flush()
    return Lesson(key=key, label=label, title=title, intro="\n".join(intro_lines).strip(), topics=topics)


class CourseModule:
    """One module directory with lazily parsed, cached lessons and quiz."""

    def __init__(self, path: Path, meta: ModuleMeta) -> None:
        self.path = path
        self.meta = meta
        self._lock = threading.Lock()
        self._lessons: dict[str, Lesson] = {}

    @property
    def id(self) -> str:
        return self.meta.id

    def lesson_keys(self) -> list[tuple[str, str]]:
        return [(k, label) for k, label in LESSON_ORDER if (self.path / "lessons" / f"{k}.md").is_file()]

    def lesson(self, key: str) -> Lesson | None:
        labels = dict(LESSON_ORDER)
        if key not in labels:
            return None
        with self._lock:
            if key not in self._lessons:
                file = self.path / "lessons" / f"{key}.md"
                if not file.is_file():
                    return None
                self._lessons[key] = parse_lesson(key, labels[key], file.read_text(encoding="utf-8"))
            return self._lessons[key]

    def lesson_summaries(self) -> list[LessonSummary]:
        out: list[LessonSummary] = []
        for key, _ in self.lesson_keys():
            lesson = self.lesson(key)
            if lesson is None:
                continue
            out.append(
                LessonSummary(
                    key=lesson.key,
                    label=lesson.label,
                    title=lesson.title,
                    topics=[{"id": t.id, "title": t.title} for t in lesson.topics],
                )
            )
        return out

    @cached_property
    def quiz(self) -> list[QuizQuestion]:
        file = self.path / "quiz.json"
        if not file.is_file():
            return []
        try:
            raw = json.loads(file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.exception("Invalid quiz.json in %s", self.path)
            return []
        questions: list[QuizQuestion] = []
        for item in raw.get("questions", []):
            try:
                q = QuizQuestion.model_validate(item)
            except ValidationError as exc:
                logger.warning("Skipping invalid quiz question in %s: %s", self.path.name, exc)
                continue
            if q.type == "mcq" and (q.answer is None or not 0 <= q.answer < len(q.options)):
                logger.warning("Skipping MCQ %s with out-of-range answer", q.id)
                continue
            questions.append(q)
        return questions

    def questions_for(self, lesson: str | None = None, topic_id: str | None = None) -> list[QuizQuestion]:
        qs = self.quiz
        if lesson:
            qs = [q for q in qs if q.lesson == lesson]
        if topic_id:
            qs = [q for q in qs if q.topic_id == topic_id]
        return qs

    def summary(self) -> dict[str, object]:
        return {
            **self.meta.model_dump(),
            "lessons": [s.model_dump() for s in self.lesson_summaries()],
            "quiz_count": len(self.quiz),
        }


class CourseCatalog:
    """All modules found under ``root`` ordered by module number."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.modules: dict[str, CourseModule] = {}
        self.reload()

    def reload(self) -> None:
        modules: dict[str, CourseModule] = {}
        if not self.root.is_dir():
            logger.warning("Modules directory %s not found", self.root)
        else:
            for meta_file in sorted(self.root.glob("m*/module.json")):
                try:
                    meta = ModuleMeta.model_validate_json(meta_file.read_text(encoding="utf-8"))
                except (ValidationError, OSError) as exc:
                    logger.warning("Skipping %s: %s", meta_file.parent.name, exc)
                    continue
                modules[meta.id] = CourseModule(meta_file.parent, meta)
        self.modules = dict(sorted(modules.items(), key=lambda kv: kv[1].meta.number))
        logger.info("Loaded %d modules from %s", len(self.modules), self.root)

    def get(self, module_id: str) -> CourseModule | None:
        return self.modules.get(module_id)

    def question(self, question_id: str) -> tuple[CourseModule, QuizQuestion] | None:
        for module in self.modules.values():
            for q in module.quiz:
                if q.id == question_id:
                    return module, q
        return None

    def outline(self) -> list[dict[str, object]]:
        tiers: dict[int, dict[str, object]] = {}
        for module in self.modules.values():
            tier = tiers.setdefault(
                module.meta.tier,
                {"tier": module.meta.tier, "name": module.meta.tier_name, "modules": []},
            )
            tier["modules"].append(  # type: ignore[union-attr]
                {
                    "id": module.id,
                    "number": module.meta.number,
                    "title": module.meta.title,
                    "summary": module.meta.summary,
                    "estimated_hours": module.meta.estimated_hours,
                    "lessons": [s.model_dump() for s in module.lesson_summaries()],
                    "quiz_count": len(module.quiz),
                }
            )
        return [tiers[k] for k in sorted(tiers)]
