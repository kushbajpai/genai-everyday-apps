"""Smoke-test every lab script offline and pin the lines quoted in 03_lab.md."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

LABS = Path(__file__).resolve().parents[1] / "labs"


def run_lab(name: str, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    proc = subprocess.run([sys.executable, str(LABS / name), *args], capture_output=True,
                          text=True, env=env, timeout=60, check=False)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_token_boundaries_lab() -> None:
    out = run_lab("token_boundaries.py")
    assert "backend: bpe-local-1024" in out
    assert "trailing space       7     7      2  tokens| " in out
    assert "emoji                1     4      4  <f0>|<9f>|<9a>|<80>" in out
    assert "english prose   64 chars ->  16 tokens = 4.00 chars/token" in out
    assert "'café 🚀'" in out and "['[UNK]', '[UNK]']" in out


def test_token_boundaries_custom_text() -> None:
    out = run_lab("token_boundaries.py", "--text", "max_tokens=1024")
    assert "custom 1" in out


def test_sampling_lab() -> None:
    out = run_lab("sampling_entropy.py")
    assert "   1.0   0.90    0.387        2   0.924" in out
    assert "greedy + freq 1.5  -> the cat sat on the mat ." in out


def test_stream_lab_offline() -> None:
    out = run_lab("stream_and_cost.py")
    assert "Because compute scales with the number of tokens the model processes, not with characters." in out
    assert "cost               : input $0.000124 + output $0.000340 = $0.000464" in out
    assert "TTFT               : 0.600 s" in out


@pytest.mark.parametrize("args,needle", [
    ((), "dropped 12 messages in 9 units; elision notice: False"),
    (("--pin-first",), "dropped 11 messages in 8 units; elision notice: False"),
])
def test_budget_lab(args: tuple[str, ...], needle: str) -> None:
    assert needle in run_lab("budget_demo.py", *args)
