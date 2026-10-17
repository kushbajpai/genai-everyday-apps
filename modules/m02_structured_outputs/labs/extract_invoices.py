"""Lab 2: extract nested invoices from noisy business emails with a self-healing loop.

Usage (from the module directory ``modules/m02_structured_outputs``)::

    python labs/extract_invoices.py                 # offline, scripted fake model (no API key)
    python labs/extract_invoices.py --live          # real Claude (needs ANTHROPIC_API_KEY)
    python labs/extract_invoices.py --email email_03_two_invoices_agency --show-json
    python labs/extract_invoices.py --show-prompts  # print every repair prompt that was sent
"""

from __future__ import annotations

import argparse
import logging
import sys
from decimal import Decimal
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR.parent / "src"))
sys.path.insert(0, str(LAB_DIR))

from m02_structured_outputs import (  # noqa: E402
    INVOICE_PROMPT,
    AnthropicStructuredLLM,
    DeadLetter,
    ExtractionSuccess,
    ExtractorConfig,
    InvoiceBatch,
    ScriptedLLM,
    SelfHealingExtractor,
    StructuredLLM,
    derive_stimulus_hints,
    estimate_cost_usd,
)

EMAIL_DIR = LAB_DIR / "data" / "emails"


def load_emails(only: str | None) -> list[tuple[str, str]]:
    emails = sorted(EMAIL_DIR.glob("*.txt"))
    pairs = [(p.stem, p.read_text(encoding="utf-8")) for p in emails]
    if only:
        pairs = [(k, v) for k, v in pairs if k == only]
        if not pairs:
            raise SystemExit(f"unknown email id {only!r}; choose from: {', '.join(p.stem for p in emails)}")
    return pairs


def build_llm(live: bool, email_id: str) -> StructuredLLM:
    if live:
        return AnthropicStructuredLLM(effort="medium")
    from invoice_fixtures import offline_script

    return ScriptedLLM(offline_script(email_id))


def print_outcome(email_id: str, outcome: ExtractionSuccess[InvoiceBatch] | DeadLetter, show_json: bool) -> None:
    for a in outcome.attempts:
        if a.succeeded:
            print(f"  attempt {a.attempt}: ok (stop_reason={a.stop_reason}, max_tokens={a.max_tokens})")
            continue
        kind = a.failure_kind.value if a.failure_kind else "unknown"
        print(f"  attempt {a.attempt}: {kind} - {len(a.failure_points)} problem(s) (max_tokens={a.max_tokens})")
        for p in a.failure_points[:4]:
            print(f"      - {p.loc}: {p.message}")
    if isinstance(outcome, ExtractionSuccess):
        batch = outcome.data
        print(f"  RESULT: {len(batch.invoices)} invoice(s), healed={outcome.healed}")
        for inv in batch.invoices:
            due = inv.due_date.isoformat() if inv.due_date else "n/a"
            print(
                f"    {inv.invoice_number} | {inv.vendor_name} | {inv.issue_date} -> {due} | "
                f"{inv.currency} {inv.total} ({len(inv.line_items)} lines, tax {inv.tax_total})"
            )
        if show_json:
            print(batch.model_dump_json(indent=2))
    else:
        print(f"  DEAD LETTER [{outcome.final_failure_kind.value}] retryable={outcome.retryable}")
        print(f"    reason: {outcome.reason}")
        for p in outcome.unresolved_failures:
            print(f"    unresolved: {p.loc}: {p.message}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true", help="call Claude instead of the scripted fake model")
    parser.add_argument("--email", help="process a single email id (file stem)")
    parser.add_argument("--show-json", action="store_true", help="print the validated JSON for successes")
    parser.add_argument("--show-prompts", action="store_true", help="print repair prompts (offline mode)")
    parser.add_argument("--strict", action="store_true", help="exit with status 2 if anything was dead-lettered")
    parser.add_argument("-v", "--verbose", action="store_true", help="enable INFO logging")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.CRITICAL,
        format="%(levelname)s %(name)s: %(message)s",
    )

    print(f"mode: {'LIVE (claude-opus-5-5)' if args.live else 'OFFLINE (scripted model)'} | prompt: {INVOICE_PROMPT.id}")
    ok = healed = dead = calls = tokens_in = tokens_out = 0
    for email_id, text in load_emails(args.email):
        print(f"\n=== {email_id} ===")
        hints = derive_stimulus_hints(text)
        for h in hints:
            print(f"  hint: {h}")
        llm = build_llm(args.live, email_id)
        extractor = SelfHealingExtractor(llm, InvoiceBatch, INVOICE_PROMPT, config=ExtractorConfig(max_retries=3))
        outcome = extractor.extract(text, document_id=email_id)
        print_outcome(email_id, outcome, args.show_json)
        if args.show_prompts and isinstance(llm, ScriptedLLM):
            for call in llm.calls[1:]:
                last_user = call["messages"][-1]["content"][-1]["text"]
                print("  --- repair prompt sent ---")
                print("  " + last_user.replace("\n", "\n  "))
        calls += len(outcome.attempts)
        tokens_in += outcome.input_tokens
        tokens_out += outcome.output_tokens
        if isinstance(outcome, ExtractionSuccess):
            ok += 1
            healed += int(outcome.healed)
        else:
            dead += 1

    cost: Decimal = estimate_cost_usd(tokens_in, tokens_out)
    print("\n=== summary ===")
    print(f"documents={ok + dead} succeeded={ok} healed={healed} dead_lettered={dead} llm_calls={calls}")
    print(f"tokens_in={tokens_in} tokens_out={tokens_out} est_cost_usd={cost}")
    return 2 if (args.strict and dead) else 0


if __name__ == "__main__":
    raise SystemExit(main())
