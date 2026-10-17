"""Lab 6.1 - A 30-turn user interview under an aggressive memory budget.

Shows durable user facts surviving in SQLite while the raw conversation
buffer is compacted (and physically deleted) every few turns, then proves
continuity by reopening the database in a brand-new "process" and session.

    python labs/lab_interview.py              # offline, deterministic
    python labs/lab_interview.py --live       # Claude extractor/summarizer (needs ANTHROPIC_API_KEY)
    python labs/lab_interview.py --no-drain   # let compaction race the conversation
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m06_agent_memory import (  # noqa: E402
    AgentMemoryVault,
    AnthropicMemoryLLM,
    CompactionPolicy,
    RuleBasedMemoryLLM,
    VaultConfig,
)

USER_ID = "user-42"

#: (user turn, scripted assistant reply). 30 turns = 60 messages.
INTERVIEW: list[tuple[str, str]] = [
    ("Hi there, my name is Priya Raman.", "Nice to meet you, Priya! What brings you here today?"),
    ("I want help planning a two week trip next spring.", "Great - let's build a profile first. Where are you based?"),
    ("I live in Austin, Texas.", "Got it. What do you do for work?"),
    ("I work as a data engineer at a fintech startup.", "Sounds busy. How do you like to travel?"),
    ("I prefer trains over planes whenever possible.", "Noted - rail-first itineraries. Any food needs?"),
    ("I'm vegetarian.", "Thanks. Any allergies I should know about?"),
    ("I'm allergic to peanuts.", "Important - I will flag peanut-heavy cuisines."),
    ("My budget is $4,000 for the whole trip.", "That works for a mid-range rail trip in Europe or Japan."),
    ("I hate early morning departures.", "No departures before 9am, then."),
    ("I love hiking and old bookshops.", "Mountains and bookshops - lovely combination."),
    ("Can you remind me what the weather is like in April in the Alps?", "Cool and changeable: 5-15C, snow above 1500m."),
    ("I speak English and Hindi.", "Useful - Hindi helps in some London and Dubai stopovers."),
    ("I'm in the CST timezone.", "I'll schedule calls in Central time."),
    ("My favorite city is Kyoto.", "Kyoto is spectacular in spring - cherry blossoms in early April."),
    ("I must keep the trip under 14 days.", "Hard cap: 14 days door to door."),
    ("Let's compare Japan and Switzerland.", "Japan: JR Pass, temples, hiking on the Kumano Kodo. Switzerland: Swiss Travel Pass, alpine trails."),
    ("I don't like crowded tourist traps.", "I'll favor shoulder-season and lesser-known towns."),
    ("Japan sounds better honestly.", "Agreed, Japan fits trains, hiking and bookshops (Jimbocho in Tokyo)."),
    ("Actually, I moved to Denver last month.", "Thanks for the update - departures from DEN then."),
    ("How long is the flight from Denver to Tokyo?", "About 12 hours nonstop to Haneda or Narita."),
    ("I prefer aisle seats on long flights.", "Aisle seat preference saved."),
    ("Let's do Tokyo, Kyoto, Kanazawa and the Kumano Kodo.", "Draft route: Tokyo 4n, Kanazawa 2n, Kyoto 4n, Kumano Kodo 3n."),
    ("I really like small family-run inns.", "Ryokan and minshuku it is."),
    ("What about the JR Pass cost?", "A 14-day JR Pass is roughly 80,000 yen; worth it for this route."),
    ("Please call me Pri, everyone does.", "Will do, Pri!"),
    ("Can we add a day trip to Nara?", "Yes - Nara is 45 minutes from Kyoto; I'll add it on day 9."),
    ("I'm allergic to shellfish as well.", "Noted - peanuts and shellfish. I'll add an allergy card in Japanese."),
    ("Let's keep one free day in Tokyo.", "Day 4 in Tokyo is now unscheduled."),
    ("Summarize the plan for me.", "13 days: Tokyo, Kanazawa, Kyoto + Nara, Kumano Kodo; rail only; vegetarian; allergy card."),
    ("Thanks, that's perfect for now.", "Anytime, Pri. Your preferences are saved for next time."),
]

RECALL_QUERIES = [
    "what name should I use for the user",
    "which foods is the user allergic to",
    "where does the user live",
    "how does the user prefer to travel by train",
    "what is the trip budget",
    "favorite programming language",
    "stock market news today",
]


def build_vault(db_path: Path, live: bool) -> AgentMemoryVault:
    policy = CompactionPolicy(
        context_budget_tokens=600,  # tiny on purpose: forces compaction every few turns
        trigger_ratio=0.8,
        target_ratio=0.5,
        max_summary_ratio=0.25,
        keep_recent_messages=4,
        retention="delete",  # aggressive: raw turns are physically deleted once summarized
    )
    llm = AnthropicMemoryLLM() if live else RuleBasedMemoryLLM()
    return AgentMemoryVault(db_path, summarizer=llm, extractor=llm, config=VaultConfig(policy=policy))


async def run_interview(db_path: Path, live: bool, drain: bool) -> None:
    vault = build_vault(db_path, live)
    session = "session-001"
    print(f"{'turn':>4} {'live':>4} {'ctx_tok':>7} {'use%':>5}  event")
    try:
        for turn, (user_text, reply) in enumerate(INTERVIEW, start=1):
            observed = await vault.observe(USER_ID, session, "user", user_text)
            if drain:  # deterministic output: let the background task finish before the next write
                await vault.manager.condenser.drain()
            replied = await vault.observe(USER_ID, session, "assistant", reply)
            if drain:
                await vault.manager.condenser.drain()
            counts = vault.store.message_counts(session)
            used = await vault.manager.context_tokens(session)
            events: list[str] = []
            if observed.append.compaction_scheduled or replied.append.compaction_scheduled:
                events.append("COMPACT")
            events += [f"+{f.predicate}={f.object}" for f in observed.facts_written]
            if observed.facts_removed:
                events.append(f"(superseded {len(observed.facts_removed)})")
            pct = 100 * used / vault.config.policy.context_budget_tokens
            print(f"{turn:>4} {counts['live']:>4} {used:>7} {pct:>4.0f}%  {' '.join(events)}")
        await vault.manager.condenser.drain()
        counts = vault.store.message_counts(session)
        reports = vault.manager.condenser.reports
        print()
        print(f"compactions run      : {len(reports)}")
        print(f"messages compacted   : {sum(r.compacted_messages for r in reports)}")
        print(f"raw rows still stored: {counts['stored']} of {2 * len(INTERVIEW)}")
        print(f"live buffer messages : {counts['live']}")
        window = await vault.manager.build_context(session)
        print(f"context now          : {window.tokens}/{window.budget} tokens")
        print("rolling summary (head):")
        for line in (window.summary or "").splitlines()[:4]:
            print(f"  {line}")
        print("fact history (supersessions):")
        for change in vault.store.fact_history(USER_ID):
            print(f"  {change['predicate']}: {change['old_object']} -> {change['new_object']}")
    finally:
        await vault.aclose()


async def new_process_recall(db_path: Path, live: bool) -> None:
    print()
    print("=== new process, new session: reopening", db_path.name, "===")
    vault = build_vault(db_path, live)
    try:
        profile = vault.profile(USER_ID)
        for predicate in sorted(profile):
            print(f"  {predicate:<16} {', '.join(sorted(profile[predicate]))}")
        print("recall:")
        for query in RECALL_QUERIES:
            hits = vault.recall(USER_ID, query, k=2)
            rendered = "; ".join(f"{h.fact.predicate}={h.fact.object} ({h.score:.2f})" for h in hits) or "(nothing relevant)"
            print(f"  {query!r:<46} -> {rendered}")
        ctx = await vault.build_context(USER_ID, "session-002", "booking dinner tonight - any food allergies?")
        print("memory block injected into session-002 system prompt:")
        print("  " + ctx.render_memory_block().replace("\n", "\n  "))
    finally:
        await vault.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true", help="use Claude (claude-opus-5-5) for extraction/summaries")
    parser.add_argument("--no-drain", action="store_true", help="do not wait for compaction after each turn")
    parser.add_argument("--db", type=Path, default=None, help="SQLite file (default: a fresh temp file)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.ERROR, format="%(levelname)s %(name)s: %(message)s")

    with tempfile.TemporaryDirectory() as tmp:
        db_path = args.db or Path(tmp) / "interview.db"
        if db_path.exists():
            db_path.unlink()
        asyncio.run(run_interview(db_path, args.live, drain=not args.no_drain))
        asyncio.run(new_process_recall(db_path, args.live))


if __name__ == "__main__":
    main()
