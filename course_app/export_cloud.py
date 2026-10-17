"""Export the course into the static data files used by the claude.ai cloud app.

    python -m course_app.export_cloud            # writes cloud_app/data/*.json

The cloud app (``cloud_app/index.html``) is published as a claude.ai artifact and
fetches ``data/course.json`` plus one ``data/<module>.json`` per module.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from .content import CourseCatalog, CourseModule

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "cloud_app" / "data"


def module_payload(module: CourseModule) -> dict[str, object]:
    lessons = []
    for key, _ in module.lesson_keys():
        lesson = module.lesson(key)
        if lesson is not None:
            lessons.append(lesson.model_dump())
    quiz = []
    for q in module.quiz:
        item = q.model_dump()
        item["topic_id"] = q.topic_id
        quiz.append(item)
    return {"meta": module.meta.model_dump(), "lessons": lessons, "quiz": quiz}


def _dump(data: object) -> str:
    # U+FFFD appears on purpose in lessons about broken UTF-8 decoding; keep it as
    # a JSON escape so the published file never contains the raw replacement char.
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("\ufffd", "\\ufffd")


def export(modules_dir: Path = REPO_ROOT / "modules", out_dir: Path = OUT_DIR) -> list[Path]:
    catalog = CourseCatalog(modules_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for module in catalog.modules.values():
        path = out_dir / f"{module.id}.json"
        path.write_text(_dump(module_payload(module)), encoding="utf-8")
        written.append(path)
    outline = {"title": "Full-Stack Generative AI & Autonomous Agent Systems", "tiers": catalog.outline()}
    course = out_dir / "course.json"
    course.write_text(_dump(outline), encoding="utf-8")
    written.append(course)
    return written


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for path in export():
        print(f"{path.relative_to(REPO_ROOT)}  {path.stat().st_size / 1024:.0f} KiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
