"""Smoke-test the lab scripts exactly as students run them (offline)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

MODULE_DIR = Path(__file__).resolve().parent.parent


def run_lab(name: str, *args: str) -> str:
    proc = subprocess.run(
        [sys.executable, str(MODULE_DIR / "labs" / name), *args],
        capture_output=True,
        text=True,
        timeout=180,
        cwd=MODULE_DIR,
        env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "ANONYMIZED_TELEMETRY": "False"},
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_lab01_measured_hit_rates() -> None:
    out = run_lab("lab01_chunking_showdown.py")
    lines = {ln.split()[0]: ln.split() for ln in out.splitlines() if ln.split() and ln.split()[0] in {"fixed", "structure"} and ln.split()[1].isdigit()}
    assert lines["fixed"][1:6] == ["18", "0.375", "0.312", "0.375", "0.375"]
    assert lines["structure"][1:6] == ["17", "1.000", "0.938", "1.000", "1.000"]


def test_lab02_offline() -> None:
    pytest.importorskip("chromadb")
    out = run_lab("lab02_enterprise_pipeline.py")
    assert "REFUSED (low_relevance)" in out
    assert "For Bicycle or e-bike, Maximum per trip is $60. [1]" in out


def test_lab03_offline() -> None:
    out = run_lab("lab03_ragas_triangulation.py", "--cases", "4", "--show", "1")
    assert out.splitlines()[0].startswith("strategy")
    assert any(ln.startswith("structure") for ln in out.splitlines())
