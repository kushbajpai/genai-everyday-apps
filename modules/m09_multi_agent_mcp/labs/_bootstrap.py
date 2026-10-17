"""Make `m09_multi_agent_mcp` importable when a lab is run as `python labs/<lab>.py`."""

from __future__ import annotations

import sys
from pathlib import Path

LABS_DIR = Path(__file__).resolve().parent
MODULE_DIR = LABS_DIR.parent
SAMPLE_REPO = LABS_DIR / "sample_repo"
DATA_DIR = LABS_DIR / "data"

if str(MODULE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(MODULE_DIR / "src"))
sys.dont_write_bytecode = True
