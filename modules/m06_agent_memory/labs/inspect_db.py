"""Inspect a memory database produced by lab_interview.py --db PATH.

    python labs/inspect_db.py /tmp/m06_interview.db
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("db", type=Path)
    args = parser.parse_args()
    if not args.db.exists():
        raise SystemExit(f"{args.db} does not exist; run labs/lab_interview.py --db {args.db} first")
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)  # read-only: inspection must not mutate
    try:
        print("journal_mode :", conn.execute("PRAGMA journal_mode").fetchone()[0])
        for table in ("sessions", "messages", "summaries", "facts", "fact_history", "execution_nodes"):
            print(f"{table:<16}", conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        print("summaries (id, level, tokens, covers_through_message_id):")
        for row in conn.execute("SELECT id, level, tokens, covers_through_message_id FROM summaries ORDER BY id"):
            print("  ", row)
        print("oldest live message id:", conn.execute("SELECT MIN(id) FROM messages").fetchone()[0])
        print("facts with embeddings :", conn.execute(
            "SELECT COUNT(*) FROM facts WHERE embedding IS NOT NULL AND embedder_id = 'hashing-v1-512'"
        ).fetchone()[0])
        print("single-valued keys    :", conn.execute(
            "SELECT group_concat(predicate || '=' || object, ', ') FROM "
            "(SELECT predicate, object FROM facts WHERE cardinality = 'one' ORDER BY predicate)"
        ).fetchone()[0])
    finally:
        conn.close()


if __name__ == "__main__":
    main()
