"""Make ``src/`` importable when a lab is run as ``python labs/<script>.py``."""

from __future__ import annotations

import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parent.parent
SRC = MODULE_ROOT / "src"
DATA_DIR = Path(__file__).resolve().parent / "data"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
