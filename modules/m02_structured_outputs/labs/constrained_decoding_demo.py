"""Theory companion: why grammar masking guarantees syntax and logit bias does not.

Usage (from ``modules/m02_structured_outputs``)::

    python labs/constrained_decoding_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from m02_structured_outputs.constrained_decoding import run_experiment  # noqa: E402


def main() -> int:
    print("target: {\"status\":(\"ok\"|\"error\"),\"count\":<0-999>}   samples=500 seed=7")
    for strategy in ("unconstrained", "logit_bias", "grammar"):
        report = run_experiment(strategy)
        print(f"{strategy:>13}: {report.valid:3d}/{report.samples} valid ({report.validity_rate:6.1%})  e.g. {report.examples[0]!r}")
    truncated = run_experiment("grammar", max_steps=8)
    print(f"grammar, max_steps=8 (simulated max_tokens): {truncated.valid}/{truncated.samples} valid  e.g. {truncated.examples[0]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
