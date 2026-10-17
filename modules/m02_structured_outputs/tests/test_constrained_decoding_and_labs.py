from __future__ import annotations

import math
import random
import runpy
import sys
from pathlib import Path

import pytest

from m02_structured_outputs.constrained_decoding import (
    EOS,
    State,
    allowed_tokens,
    generate,
    is_valid,
    run_experiment,
    sample,
    step,
)

LABS = Path(__file__).resolve().parent.parent / "labs"


def test_grammar_masking_guarantees_validity() -> None:
    report = run_experiment("grammar", samples=300, seed=1)
    assert report.valid == report.samples


def test_unconstrained_and_logit_bias_do_not() -> None:
    free = run_experiment("unconstrained")
    biased = run_experiment("logit_bias")
    assert free.valid < biased.valid < free.samples
    assert (free.valid, biased.valid) == (89, 205)  # seeded, deterministic


def test_truncation_breaks_even_constrained_output() -> None:
    assert run_experiment("grammar", max_steps=8).valid == 0


def test_grammar_rejects_leading_zero_numbers() -> None:
    assert allowed_tokens(step(State.FIRST_DIGIT, "0")) == frozenset({"}"})
    assert is_valid('{"status":"ok","count":0}') and not is_valid('{"status":"ok","count":07}')


def test_sample_never_picks_masked_tokens() -> None:
    rng = random.Random(0)
    logits = {"a": 10.0, "b": -math.inf, EOS: -math.inf}
    assert {sample(logits, rng) for _ in range(50)} == {"a"}
    with pytest.raises(ValueError):
        sample({"a": -math.inf}, rng)


def test_generate_grammar_output_is_parseable() -> None:
    assert is_valid(generate("grammar", random.Random(3)))


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        (
            "extract_invoices.py",
            [
                "documents=6 succeeded=5 healed=3 dead_lettered=1 llm_calls=10",
                "RE-88231 | Müller Präzisionstechnik GmbH | 2025-03-03 -> 2025-03-17 | EUR 1431.57",
                "invoices[1].tax_total: tax computed per rate group is 49.88, but tax_total is 49.87",
                "attempt 2: ok (stop_reason=end_turn, max_tokens=8192)",
                "DEAD LETTER [business_rule_violation] retryable=False",
            ],
        ),
        (
            "run_resilient_extractor.py",
            [
                "OK FAC-Q2-2025 (quarterly_statement) USD 9652.72 across 2 sections, healed=True",
                "report_03_reimbursement_claim: attempts=4 kinds=['invalid_json', 'schema_violation', "
                "'business_rule_violation', 'schema_violation']",
            ],
        ),
        ("constrained_decoding_demo.py", ["grammar: 500/500 valid (100.0%)"]),
    ],
)
def test_lab_scripts_run_offline(
    script: str, expected: list[str], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    argv = [script] + (["--dlq", str(tmp_path / "dlq.jsonl")] if script == "run_resilient_extractor.py" else [])
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(LABS / script), run_name="__main__")
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    for line in expected:
        assert line in out
