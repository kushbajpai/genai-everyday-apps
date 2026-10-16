"""Tests for the course web app (offline tutor; no network)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from course_app.content import CourseCatalog, parse_lesson, slugify
from course_app.server import create_app
from course_app.tutor import ChatTurn, ClaudeTutor, GeneratedQuestion, OfflineTutor, TopicContext

FIXTURES = Path(__file__).parent / "fixtures" / "modules"
REPO_MODULES = Path(__file__).resolve().parents[2] / "modules"


@pytest.fixture()
def client() -> TestClient:
    return TestClient(create_app(FIXTURES, tutor=OfflineTutor()))


def test_slugify() -> None:
    assert slugify("Reciprocal Rank Fusion (RRF) & `k`") == "reciprocal-rank-fusion-rrf-k"


def test_parse_lesson_ignores_headings_in_code_fences_and_dedupes_ids() -> None:
    text = (FIXTURES / "m99_demo/lessons/01_theory.md").read_text()
    lesson = parse_lesson("01_theory", "Theory", text)
    assert lesson.title == "Demo Theory"
    assert lesson.intro == "Intro paragraph before any topic."
    assert [t.id for t in lesson.topics] == ["reciprocal-rank-fusion", "cosine-similarity", "cosine-similarity-1"]
    assert "## this is a bash comment" in lesson.topics[0].markdown


def test_catalog_skips_invalid_mcq() -> None:
    module = CourseCatalog(FIXTURES).get("m99")
    assert module is not None
    assert [q.id for q in module.quiz] == ["m99-q1", "m99-q2"]


def test_course_outline(client: TestClient) -> None:
    data = client.get("/api/course").json()
    mod = data["tiers"][0]["modules"][0]
    assert mod["id"] == "m99"
    assert mod["lessons"][0]["topics"][0]["id"] == "reciprocal-rank-fusion"
    assert client.get("/api/status").json()["tutor"] == "offline"


def test_lesson_endpoint_and_404s(client: TestClient) -> None:
    lesson = client.get("/api/modules/m99/lessons/01_theory").json()
    assert lesson["topics"][0]["quiz_count"] == 1
    assert client.get("/api/modules/nope/lessons/01_theory").status_code == 404
    assert client.get("/api/modules/m99/lessons/09_nope").status_code == 404


def test_quiz_never_leaks_answers_and_falls_back_to_lesson(client: TestClient) -> None:
    topic = client.get("/api/modules/m99/quiz", params={"lesson": "01_theory", "topic_id": "reciprocal-rank-fusion"}).json()
    assert topic["scope"] == "topic"
    assert all("answer" not in q and "explanation" not in q and "rubric" not in q for q in topic["questions"])
    fallback = client.get("/api/modules/m99/quiz", params={"lesson": "01_theory", "topic_id": "cosine-similarity-1"}).json()
    assert fallback["scope"] == "lesson" and len(fallback["questions"]) == 2


def test_check_mcq(client: TestClient) -> None:
    right = client.post("/api/quiz/check", json={"question_id": "m99-q1", "choice": 1}).json()
    wrong = client.post("/api/quiz/check", json={"question_id": "m99-q1", "choice": 0}).json()
    assert right["correct"] is True and wrong["correct"] is False and wrong["answer"] == 1
    assert client.post("/api/quiz/check", json={"question_id": "m99-q1"}).status_code == 422
    assert client.post("/api/quiz/check", json={"question_id": "zzz", "choice": 0}).status_code == 404


def test_check_open_offline_rubric_grading(client: TestClient) -> None:
    good = client.post("/api/quiz/check", json={
        "question_id": "m99-q2",
        "answer": "After normalisation cosine equals the dot product, and you normalise once at index time to save compute.",
    }).json()
    bad = client.post("/api/quiz/check", json={"question_id": "m99-q2", "answer": "Because GPUs like it."}).json()
    assert good["score"] == 100 and good["verdict"] == "correct"
    assert bad["score"] == 0 and len(bad["missing_points"]) == 2
    assert good["reference_answer"]


def test_generate_falls_back_to_bank_offline(client: TestClient) -> None:
    data = client.post("/api/quiz/generate", json={"module_id": "m99", "lesson": "01_theory", "topic_id": "reciprocal-rank-fusion"}).json()
    assert data["source"] == "bank" and data["question"]["id"] == "m99-q1"


def _sse(text: str) -> list[dict[str, str]]:
    frames = [f[6:] for f in text.split("\n\n") if f.startswith("data: ")]
    assert frames[-1] == "[DONE]"
    return [json.loads(f) for f in frames[:-1]]


def test_ask_streams_offline_retrieval(client: TestClient) -> None:
    res = client.post("/api/ask", json={
        "module_id": "m99", "lesson": "01_theory", "topic_id": "reciprocal-rank-fusion",
        "question": "how does the k constant dampen ranks in RRF?",
    })
    assert res.status_code == 200
    text = "".join(e["delta"] for e in _sse(res.text))
    assert "Offline tutor mode" in text and "1/(k + rank)" in text


def test_ask_validates_input(client: TestClient) -> None:
    assert client.post("/api/ask", json={"module_id": "m99", "lesson": "01_theory", "question": ""}).status_code == 422
    assert client.post("/api/ask", json={"module_id": "m99", "lesson": "01_theory", "topic_id": "nope", "question": "x"}).status_code == 404


class _ExplodingTutor(OfflineTutor):
    def stream_answer(self, ctx: TopicContext, question: str, history: list[ChatTurn]) -> Iterator[str]:
        yield "partial"
        raise RuntimeError("boom")

    def grade(self, *args: object, **kwargs: object):  # type: ignore[override]
        raise RuntimeError("grader down")


def test_stream_errors_and_grader_failures_degrade_gracefully() -> None:
    c = TestClient(create_app(FIXTURES, tutor=_ExplodingTutor()))
    events = _sse(c.post("/api/ask", json={"module_id": "m99", "lesson": "01_theory", "question": "x"}).text)
    assert events[0] == {"delta": "partial"} and "error" in events[1]
    graded = c.post("/api/quiz/check", json={"question_id": "m99-q2", "answer": "cosine equals dot product"}).json()
    assert "Offline keyword grading" in graded["feedback"]


def test_claude_message_building_alternates_roles_and_caches_topic() -> None:
    tutor = ClaudeTutor.__new__(ClaudeTutor)  # no client needed for message building
    module = CourseCatalog(FIXTURES).get("m99")
    assert module is not None
    lesson = module.lesson("01_theory")
    assert lesson is not None
    ctx = TopicContext(module, lesson, lesson.topics[0])
    history = [
        ChatTurn(role="assistant", content="dangling"),
        ChatTurn(role="user", content="q1"),
        ChatTurn(role="assistant", content="a1"),
        ChatTurn(role="user", content="q2-unanswered"),
    ]
    msgs = tutor._messages(ctx, "q3", history)
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    first = msgs[0]["content"]
    assert isinstance(first, list) and first[0]["cache_control"] == {"type": "ephemeral"}
    assert "Reciprocal Rank Fusion" in first[0]["text"] and first[1]["text"] == "q1"
    assert msgs[2]["content"] == "q2-unanswered\n\nq3"


def test_generated_question_schema() -> None:
    q = GeneratedQuestion(question="q", type="mcq", options=["a", "b"], answer=0, explanation="e")
    assert q.model_dump()["answer"] == 0


def test_index_served(client: TestClient) -> None:
    res = client.get("/")
    assert res.status_code == 200 and "app.js" in res.text
    assert client.get("/static/app.js").status_code == 200


@pytest.mark.skipif(not any(REPO_MODULES.glob("m*/module.json")), reason="no course modules authored yet")
def test_real_course_content_is_well_formed() -> None:
    catalog = CourseCatalog(REPO_MODULES)
    problems: list[str] = []
    for module in catalog.modules.values():
        keys = [k for k, _ in module.lesson_keys()]
        if len(keys) != 5:
            problems.append(f"{module.id}: expected 5 lessons, found {keys}")
        topic_ids = {
            (k, t.id) for k in keys if (lesson := module.lesson(k)) for t in lesson.topics
        }
        for k in keys:
            lesson = module.lesson(k)
            if lesson is None or not lesson.topics:
                problems.append(f"{module.id}/{k}: no H2 topics")
        for q in module.quiz:
            if (q.lesson, q.topic_id) not in topic_ids:
                problems.append(f"{module.id}: quiz {q.id} topic {q.topic!r} not an H2 in {q.lesson}")
        if len(module.quiz) < 15:
            problems.append(f"{module.id}: only {len(module.quiz)} quiz questions")
    assert not problems, "\n".join(problems)
