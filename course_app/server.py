"""FastAPI server for the course app: content API, AI tutor (SSE), quizzes."""

from __future__ import annotations

import json
import logging
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .content import CourseCatalog
from .tutor import ChatTurn, TopicContext, Tutor, build_tutor, grade_mcq

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
COURSE_TITLE = "Full-Stack Generative AI & Autonomous Agent Systems"


class AskRequest(BaseModel):
    module_id: str
    lesson: str
    topic_id: str | None = None
    question: str = Field(min_length=1, max_length=4_000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=40)


class CheckRequest(BaseModel):
    question_id: str
    choice: int | None = None
    answer: str | None = Field(default=None, max_length=8_000)


class GenerateRequest(BaseModel):
    module_id: str
    lesson: str
    topic_id: str | None = None
    kind: Literal["mcq", "open"] = "mcq"


class GradeRequest(BaseModel):
    module_id: str
    lesson: str
    topic_id: str | None = None
    question: str = Field(min_length=1, max_length=4_000)
    reference_answer: str = Field(default="", max_length=8_000)
    rubric: list[str] = Field(default_factory=list, max_length=12)
    answer: str = Field(min_length=1, max_length=8_000)


def create_app(modules_dir: Path | None = None, tutor: Tutor | None = None) -> FastAPI:
    catalog = CourseCatalog(modules_dir or REPO_ROOT / "modules")
    app = FastAPI(title=COURSE_TITLE)
    app.state.catalog = catalog
    app.state.tutor = tutor or build_tutor()

    def context(module_id: str, lesson_key: str, topic_id: str | None) -> TopicContext:
        module = catalog.get(module_id)
        if module is None:
            raise HTTPException(404, f"Unknown module {module_id!r}")
        lesson = module.lesson(lesson_key)
        if lesson is None:
            raise HTTPException(404, f"Unknown lesson {lesson_key!r}")
        topic = lesson.topic(topic_id) if topic_id else None
        if topic_id and topic is None:
            raise HTTPException(404, f"Unknown topic {topic_id!r}")
        return TopicContext(module=module, lesson=lesson, topic=topic)

    @app.get("/api/status")
    def status() -> dict[str, object]:
        t: Tutor = app.state.tutor
        return {
            "course": COURSE_TITLE,
            "tutor": t.name,
            "model": getattr(t, "model", None),
            "modules": len(catalog.modules),
        }

    @app.get("/api/course")
    def course() -> dict[str, object]:
        return {"title": COURSE_TITLE, "tiers": catalog.outline()}

    @app.post("/api/reload")
    def reload() -> dict[str, int]:
        catalog.reload()
        return {"modules": len(catalog.modules)}

    @app.get("/api/modules/{module_id}")
    def module_detail(module_id: str) -> dict[str, object]:
        module = catalog.get(module_id)
        if module is None:
            raise HTTPException(404, f"Unknown module {module_id!r}")
        return module.summary()

    @app.get("/api/modules/{module_id}/lessons/{lesson_key}")
    def lesson_detail(module_id: str, lesson_key: str) -> dict[str, object]:
        ctx = context(module_id, lesson_key, None)
        counts: dict[str, int] = {}
        for q in ctx.module.questions_for(lesson=lesson_key):
            counts[q.topic_id] = counts.get(q.topic_id, 0) + 1
        data = ctx.lesson.model_dump()
        for t in data["topics"]:
            t["quiz_count"] = counts.get(t["id"], 0)
        return data

    @app.get("/api/modules/{module_id}/quiz")
    def quiz(module_id: str, lesson: str | None = None, topic_id: str | None = None) -> dict[str, object]:
        module = catalog.get(module_id)
        if module is None:
            raise HTTPException(404, f"Unknown module {module_id!r}")
        questions = module.questions_for(lesson, topic_id)
        scope = "topic"
        if not questions and topic_id:  # no curated question for this exact topic -> lesson bank
            questions, scope = module.questions_for(lesson), "lesson"
        if not questions:
            questions, scope = module.questions_for(), "module"
        return {"scope": scope, "questions": [q.public() for q in questions]}

    @app.post("/api/quiz/check")
    def check(req: CheckRequest) -> dict[str, object]:
        found = catalog.question(req.question_id)
        if found is None:
            raise HTTPException(404, f"Unknown question {req.question_id!r}")
        module, q = found
        if q.type == "mcq":
            if req.choice is None:
                raise HTTPException(422, "MCQ answers need `choice`")
            return grade_mcq(q, req.choice)
        if not req.answer or not req.answer.strip():
            raise HTTPException(422, "Open answers need `answer`")
        lesson = module.lesson(q.lesson) or next(
            (module.lesson(k) for k, _ in module.lesson_keys()), None
        )
        if lesson is None:
            raise HTTPException(500, "Module has no lessons")
        ctx = TopicContext(module=module, lesson=lesson, topic=lesson.topic(q.topic_id))
        grade = _safe_grade(app.state.tutor, ctx, q.question, q.reference_answer, q.rubric, req.answer)
        return {**grade, "reference_answer": q.reference_answer, "explanation": q.explanation}

    @app.post("/api/quiz/generate")
    def generate(req: GenerateRequest) -> dict[str, object]:
        ctx = context(req.module_id, req.lesson, req.topic_id)
        try:
            q = app.state.tutor.generate_question(ctx, req.kind)
            return {"source": "ai", "question": q.model_dump()}
        except Exception as exc:  # noqa: BLE001 - degrade to curated bank on any failure
            logger.info("AI question generation unavailable: %s", exc)
        bank = ctx.module.questions_for(req.lesson, req.topic_id) or ctx.module.questions_for(req.lesson)
        if not bank:
            raise HTTPException(404, "No questions available for this topic")
        q = random.choice(bank)
        return {"source": "bank", "question": q.public()}

    @app.post("/api/quiz/grade")
    def grade(req: GradeRequest) -> dict[str, object]:
        ctx = context(req.module_id, req.lesson, req.topic_id)
        return _safe_grade(app.state.tutor, ctx, req.question, req.reference_answer, req.rubric, req.answer)

    @app.post("/api/ask")
    def ask(req: AskRequest) -> StreamingResponse:
        ctx = context(req.module_id, req.lesson, req.topic_id)
        tutor: Tutor = app.state.tutor

        def events() -> Iterator[str]:
            try:
                for chunk in tutor.stream_answer(ctx, req.question, req.history):
                    yield f"data: {json.dumps({'delta': chunk})}\n\n"
            except Exception:  # noqa: BLE001 - surface failure to the client, keep server alive
                logger.exception("Tutor stream failed")
                yield f"data: {json.dumps({'error': 'The tutor failed to answer. Check server logs.'})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def _safe_grade(
    tutor: Tutor, ctx: TopicContext, question: str, reference: str, rubric: list[str], answer: str
) -> dict[str, object]:
    try:
        return tutor.grade(ctx, question, reference, rubric, answer).model_dump()
    except Exception:  # noqa: BLE001 - fall back to offline rubric grading
        logger.exception("AI grading failed; using offline grader")
        from .tutor import OfflineTutor

        return OfflineTutor().grade(ctx, question, reference, rubric, answer).model_dump()
