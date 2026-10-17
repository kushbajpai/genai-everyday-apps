"""Make ``src/`` importable when a lab is run as ``python labs/<script>.py``."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = MODULE_DIR / "labs" / "data"
POLICY_PATH = DATA_DIR / "aldermoor_travel_expense_policy.md"
PROBES_PATH = DATA_DIR / "policy_probes.json"

if str(MODULE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(MODULE_DIR / "src"))


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    # Chroma and httpx are chatty at INFO; keep the lab output readable.
    for noisy in ("chromadb", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
