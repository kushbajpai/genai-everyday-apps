"""Dataset generator determinism and the shipped lab data file."""

from __future__ import annotations

from pathlib import Path

import pytest

from m03_vector_search.dataset import ANCHORS, generate_error_logs, iter_jsonl, load_documents, write_jsonl


def test_deterministic_and_contains_anchors() -> None:
    a, b = generate_error_logs(200, seed=3), generate_error_logs(200, seed=3)
    assert a == b and len(a) == 200
    messages = {r.message for r in a}
    assert all(anchor[2] in messages for anchor in ANCHORS)
    assert len({r.id for r in a}) == 200


def test_roundtrip_and_malformed(tmp_path: Path) -> None:
    recs = generate_error_logs(20)
    path = tmp_path / "logs.jsonl"
    write_jsonl(recs, path)
    assert list(iter_jsonl(path)) == recs
    path.write_text(path.read_text() + "{not json}\n")
    with pytest.raises(ValueError, match=":21:"):
        list(iter_jsonl(path))


def test_shipped_lab_data_matches_generator(module_root: Path) -> None:
    shipped = load_documents(module_root / "labs" / "data" / "error_logs.jsonl")
    regenerated = [r.to_document() for r in generate_error_logs(400, seed=7)]
    assert shipped == regenerated
