"""Embedders: deterministic local hashing + lazily imported optional providers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from m03_vector_search import (
    Embedder,
    EmbeddingError,
    FittableEmbedder,
    HashingEmbedder,
    SentenceTransformerEmbedder,
    VoyageEmbedder,
)


def test_protocol_conformance() -> None:
    emb = HashingEmbedder(dim=64)
    assert isinstance(emb, Embedder)
    assert isinstance(emb, FittableEmbedder)


def test_shape_dtype_and_unit_norm() -> None:
    emb = HashingEmbedder(dim=256)
    m = emb.embed_documents(["connection refused", "OOMKilled exit code 137", ""])
    assert m.shape == (3, 256) and m.dtype == np.float32
    norms = np.linalg.norm(m, axis=1)
    assert norms[0] == pytest.approx(1.0, abs=1e-5) and norms[1] == pytest.approx(1.0, abs=1e-5)
    assert norms[2] == 0.0  # empty text -> zero vector, not NaN
    assert emb.embed_query("the of and").tolist() == [0.0] * 256  # stopwords only
    assert emb.embed_documents([]).shape == (0, 256)


def test_deterministic_across_instances() -> None:
    a = HashingEmbedder(dim=128).embed_query("TLS handshake failed: x509")
    b = HashingEmbedder(dim=128).embed_query("TLS handshake failed: x509")
    np.testing.assert_array_equal(a, b)


def test_deterministic_across_processes_with_different_hash_seeds(module_root: Path) -> None:
    code = (
        "import sys, json; sys.path.insert(0, sys.argv[1]);"
        "from m03_vector_search import HashingEmbedder;"
        "v = HashingEmbedder(dim=64).embed_query('deadlock detected SQLSTATE 40P01');"
        "print(json.dumps([round(float(x), 6) for x in v]))"
    )
    outs = []
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        res = subprocess.run(
            [sys.executable, "-c", code, str(module_root / "src")], capture_output=True, text=True, env=env, check=True
        )
        outs.append(json.loads(res.stdout))
    assert outs[0] == outs[1]


def test_char_ngrams_give_typo_robustness() -> None:
    emb = HashingEmbedder(dim=1024)
    target = emb.embed_query("certificate has expired")
    typo = emb.embed_query("certficate expired")
    unrelated = emb.embed_query("kafka consumer lag rebalance")
    assert float(target @ typo) > 0.3
    assert float(target @ typo) > float(target @ unrelated) + 0.2


def test_fit_applies_idf() -> None:
    corpus = ["error connection refused", "error disk full", "error deadlock", "error timeout"]
    emb = HashingEmbedder(dim=512)
    before = emb.embed_query("error deadlock")
    emb.fit(corpus)
    assert emb.is_fitted
    after = emb.embed_query("error deadlock")
    assert not np.allclose(before, after)
    with pytest.raises(ValueError):
        emb.fit([])


def test_invalid_config() -> None:
    with pytest.raises(ValueError):
        HashingEmbedder(dim=0)
    with pytest.raises(ValueError):
        HashingEmbedder(char_ngram_range=(4, 2))


def test_sentence_transformers_missing_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(EmbeddingError, match="sentence-transformers"):
        SentenceTransformerEmbedder()


def test_voyage_requires_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    with pytest.raises(EmbeddingError, match="VOYAGE_API_KEY"):
        VoyageEmbedder()


def test_voyage_with_mock_transport_retries_then_succeeds() -> None:
    httpx = pytest.importorskip("httpx")
    calls: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(503, text="overloaded")
        data = [{"index": i, "embedding": [3.0, 4.0, 0.0, 0.0]} for i in reversed(range(len(body["input"])))]
        return httpx.Response(200, json={"data": data})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    emb = VoyageEmbedder(dim=4, api_key="test-key", client=client)
    q = emb.embed_query("disk full")
    np.testing.assert_allclose(q, [0.6, 0.8, 0.0, 0.0], rtol=1e-6)
    assert calls[-1]["input_type"] == "query"
    docs = emb.embed_documents(["a", "b"])
    assert docs.shape == (2, 4)
    assert calls[-1]["input_type"] == "document"


def test_voyage_client_error_is_not_retried() -> None:
    httpx = pytest.importorskip("httpx")
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(400, json={"detail": "bad model"})

    emb = VoyageEmbedder(dim=4, api_key="k", client=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(EmbeddingError, match="400"):
        emb.embed_query("x")
    assert attempts == 1
