"""Command line: `lettersense analyze bill.pdf` or `lettersense serve`."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from anthropic.types import MessageParam

from . import ics
from .analyzer import AnalysisError, LetterAnalyzer
from .documents import Document, UnsupportedDocumentError
from .models import LetterAnalysis

_BADGE = {"low": "🟢 low", "medium": "🟡 medium", "high": "🔴 high"}


def render(a: LetterAnalysis) -> str:
    out = [f"📄 {a.document_type}" + (f" from {a.sender}" if a.sender else ""), ""]
    out += [a.plain_summary, "", f"Urgency: {_BADGE[a.urgency]}"]
    if a.amounts:
        out += ["", "💰 Money"]
        out += [f"  • {m.label}: {m.amount:,.2f} {m.currency}" for m in a.amounts]
    if a.deadlines:
        out += ["", "📅 Deadlines"]
        for d in a.deadlines:
            flag = " (hard deadline)" if d.is_hard_deadline else ""
            out.append(f"  • {d.date or 'no exact date'}: {d.description}{flag}")
    if a.action_items:
        out += ["", "✅ What to do"]
        out += [f"  {i}. [{s.priority}] {s.step}" for i, s in enumerate(a.action_items, 1)]
    out += ["", f"🛡️  Scam risk: {_BADGE[a.scam_risk.level]}"]
    out += [f"  • {s}" for s in a.scam_risk.signals]
    if a.questions_to_ask:
        out += ["", "❓ Questions you might ask"]
        out += [f"  • {q}" for q in a.questions_to_ask]
    return "\n".join(out)


async def _analyze(args: argparse.Namespace, doc: Document) -> int:
    analyzer = LetterAnalyzer()
    analysis = await analyzer.analyze(doc)
    print(analysis.model_dump_json(indent=2) if args.json else render(analysis))
    if args.ics:
        await asyncio.to_thread(_write, args.ics, ics.to_ics(analysis))
        print(f"\nSaved deadlines to {args.ics}")
    if args.chat:
        history: list[MessageParam] = []
        print("\nAsk a follow-up question (empty line to quit).")
        while question := (await asyncio.to_thread(input, "> ")).strip():
            print(await analyzer.ask(doc, analysis, history, question), "\n")
    return 0


def _write(path: str, content: str) -> None:
    Path(path).write_text(content, encoding="utf-8", newline="")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lettersense", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("analyze", help="explain a letter, bill or notice")
    p.add_argument("file", help="PDF, image (png/jpg/webp/gif) or text file")
    p.add_argument("--json", action="store_true", help="print raw JSON")
    p.add_argument("--ics", metavar="PATH", help="also save deadlines as a calendar file")
    p.add_argument("--chat", action="store_true", help="ask follow-up questions afterwards")

    s = sub.add_parser("serve", help="run the web app")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("lettersense.api:app", host=args.host, port=args.port)
        return 0
    try:
        path = Path(args.file)
        return asyncio.run(_analyze(args, Document(filename=path.name, data=path.read_bytes())))
    except (AnalysisError, UnsupportedDocumentError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
