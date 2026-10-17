"""Capstone demo: ResilientDataExtractor over financial reports, with a JSONL dead-letter queue.

Usage (from ``modules/m02_structured_outputs``)::

    python labs/run_resilient_extractor.py           # offline scripted model
    python labs/run_resilient_extractor.py --live    # real Claude (needs ANTHROPIC_API_KEY)
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR.parent / "src"))
sys.path.insert(0, str(LAB_DIR))

from m02_structured_outputs import (  # noqa: E402
    AnthropicStructuredLLM,
    ExtractionSuccess,
    JsonlDeadLetterSink,
    ResilientDataExtractor,
    ScriptedLLM,
    StructuredLLM,
)

REPORT_DIR = LAB_DIR / "data" / "reports"


def build_llm(live: bool, report_id: str) -> StructuredLLM:
    if live:
        return AnthropicStructuredLLM(effort="medium")
    from report_fixtures import offline_script

    return ScriptedLLM(offline_script(report_id))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--dlq", type=Path, help="dead-letter JSONL path (default: a temp file)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.CRITICAL)

    dlq_path = args.dlq or Path(tempfile.mkdtemp(prefix="m02_dlq_")) / "dead_letters.jsonl"
    sink = JsonlDeadLetterSink(dlq_path)
    for path in sorted(REPORT_DIR.glob("*.txt")):
        report_id = path.stem
        extractor = ResilientDataExtractor(build_llm(args.live, report_id), dead_letter_sink=sink)
        outcome = extractor.extract(path.read_text(encoding="utf-8"), document_id=report_id)
        print(f"\n=== {report_id} ===")
        for a in outcome.attempts:
            status = "ok" if a.succeeded else (a.failure_kind.value if a.failure_kind else "failed")
            first = f" | {a.failure_points[0].loc}: {a.failure_points[0].message}" if a.failure_points else ""
            print(f"  attempt {a.attempt}: {status}{first}")
        if isinstance(outcome, ExtractionSuccess):
            r = outcome.data
            print(
                f"  OK {r.report_id} ({r.report_type.value}) {r.currency} {r.grand_total} "
                f"across {len(r.sections)} sections, healed={outcome.healed}"
            )
        else:
            print(f"  DEAD LETTER {outcome.final_failure_kind.value}: {outcome.reason}")

    letters = sink.read_all()
    print(f"\ndead letters in queue: {len(letters)}")
    for letter in letters:
        kinds = [a.failure_kind.value if a.failure_kind else "?" for a in letter.attempts]
        print(f"  {letter.document_id}: attempts={len(letter.attempts)} kinds={kinds}")
        for p in letter.unresolved_failures:
            print(f"    unresolved {p.loc}: {p.message}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
