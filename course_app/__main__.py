"""Entry point.

    python -m course_app                       # web app on http://127.0.0.1:8000
    python -m course_app serve --port 9000
    python -m course_app list                  # print the course outline
    python -m course_app ask m03 "Why does RRF use 1/(k+rank)?" [--lesson 01_theory] [--topic <id>]
"""

from __future__ import annotations

import argparse
import logging
import sys

from .content import CourseCatalog
from .server import REPO_ROOT
from .tutor import TopicContext, build_tutor


def _list() -> int:
    catalog = CourseCatalog(REPO_ROOT / "modules")
    for tier in catalog.outline():
        print(f"\nTier {tier['tier']}: {tier['name']}")
        for m in tier["modules"]:  # type: ignore[union-attr]
            print(f"  [{m['id']}] Module {m['number']}: {m['title']}  ({m['quiz_count']} quiz questions)")
            for lesson in m["lessons"]:
                print(f"      {lesson['key']}: {lesson['title']}")
                for t in lesson["topics"]:
                    print(f"          - {t['id']}")
    return 0


def _ask(module_id: str, question: str, lesson_key: str, topic_id: str | None) -> int:
    catalog = CourseCatalog(REPO_ROOT / "modules")
    module = catalog.get(module_id)
    if module is None:
        print(f"Unknown module {module_id!r}. Try: {', '.join(catalog.modules)}", file=sys.stderr)
        return 2
    lesson = module.lesson(lesson_key)
    if lesson is None:
        print(f"Unknown lesson {lesson_key!r}", file=sys.stderr)
        return 2
    topic = lesson.topic(topic_id) if topic_id else None
    if topic_id and topic is None:
        print(f"Unknown topic {topic_id!r}. Run `python -m course_app list`.", file=sys.stderr)
        return 2
    tutor = build_tutor()
    for chunk in tutor.stream_answer(TopicContext(module, lesson, topic), question, []):
        print(chunk, end="", flush=True)
    print()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="course_app")
    sub = parser.add_subparsers(dest="cmd")
    serve = sub.add_parser("serve", help="run the web app (default)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    sub.add_parser("list", help="print the course outline and topic ids")
    ask = sub.add_parser("ask", help="ask the tutor a question from the terminal")
    ask.add_argument("module_id")
    ask.add_argument("question")
    ask.add_argument("--lesson", default="01_theory")
    ask.add_argument("--topic", default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.cmd == "list":
        return _list()
    if args.cmd == "ask":
        return _ask(args.module_id, args.question, args.lesson, args.topic)

    import uvicorn

    from .server import create_app

    host = getattr(args, "host", "127.0.0.1")
    port = getattr(args, "port", 8000)
    uvicorn.run(create_app(), host=host, port=port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
