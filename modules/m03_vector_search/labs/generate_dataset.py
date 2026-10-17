"""Generate labs/data/error_logs.jsonl (deterministic, seed=7).

Usage: python labs/generate_dataset.py [--n 400] [--seed 7] [--out PATH]
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path

from _bootstrap import DATA_DIR

from m03_vector_search.dataset import generate_error_logs, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=DATA_DIR / "error_logs.jsonl")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    records = generate_error_logs(args.n, args.seed)
    write_jsonl(records, args.out)
    levels = Counter(r.level for r in records)
    shown = args.out.relative_to(Path.cwd()) if args.out.is_relative_to(Path.cwd()) else args.out
    print(f"wrote {len(records)} records -> {shown}")
    print("levels:", ", ".join(f"{k}={levels[k]}" for k in sorted(levels)))
    print("first:", records[0].model_dump_json())


if __name__ == "__main__":
    main()
