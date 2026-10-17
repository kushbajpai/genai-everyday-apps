"""BM25 against hand-computed values and tokenizer behaviour."""

from __future__ import annotations

import math

import numpy as np
import pytest

from m03_vector_search import BM25Index, BM25Params, tokenize


def test_tokenizer_keeps_compound_ids_and_parts() -> None:
    assert tokenize("ORA-00942: table missing") == ["ora-00942", "ora", "00942", "table", "missing"]
    assert tokenize("txn_id=TXN-48213-QZ") == ["txn_id", "txn", "id", "txn-48213-qz", "txn", "48213", "qz"]
    assert tokenize("The pool is not healthy.") == ["pool", "not", "healthy"]
    assert tokenize("") == []
    assert tokenize("the of and") == []


def test_hand_computed_scores() -> None:
    # N=3, doc lengths 2,3,1 -> avgdl=2; df(cat)=2 -> idf = ln(1 + 1.5/2.5) = ln(1.6)
    index = BM25Index(["cat dog", "cat cat mouse", "bird"])
    idf = math.log(1.6)
    # doc0: tf=1, dl=2: 1*2.2 / (1 + 1.2*(0.25 + 0.75*1)) = 2.2/2.2 = 1
    # doc1: tf=2, dl=3: 2*2.2 / (2 + 1.2*(0.25 + 0.75*1.5)) = 4.4/3.65
    expected = np.array([idf * 1.0, idf * 4.4 / 3.65, 0.0])
    np.testing.assert_allclose(index.score("cat"), expected, rtol=1e-6)
    assert index.idf[index.vocab["bird"]] == pytest.approx(math.log(1 + 2.5 / 1.5))
    assert index.avgdl == pytest.approx(2.0)


def test_query_term_multiplicity_and_sum() -> None:
    index = BM25Index(["cat dog", "cat cat mouse", "bird"])
    np.testing.assert_allclose(index.score("cat cat"), 2 * index.score("cat"), rtol=1e-6)
    np.testing.assert_allclose(index.score("cat bird"), index.score("cat") + index.score("bird"), rtol=1e-6)


def test_b_zero_disables_length_normalization() -> None:
    index = BM25Index(["cat", "cat filler filler filler filler"], BM25Params(b=0.0))
    s = index.score("cat")
    assert s[0] == pytest.approx(s[1])
    index_b = BM25Index(["cat", "cat filler filler filler filler"], BM25Params(b=1.0))
    s_b = index_b.score("cat")
    assert s_b[0] > s_b[1]


def test_tf_saturation() -> None:
    index = BM25Index(["err", "err err", "err " * 50, "other words here"], BM25Params(b=0.0))
    s = index.score("err")
    idf = index.idf[index.vocab["err"]]
    assert s[0] < s[1] < s[2] < idf * (1.2 + 1)  # bounded by idf*(k1+1)


def test_oov_and_empty() -> None:
    index = BM25Index(["alpha beta", "gamma"])
    assert np.all(index.score("zeta") == 0)
    assert index.search("zeta") == []
    assert index.search("") == []
    empty = BM25Index([])
    assert empty.score("alpha").shape == (0,)
    assert empty.search("alpha") == []


def test_exact_identifier_ranks_first(log_documents) -> None:  # type: ignore[no-untyped-def]
    index = BM25Index([d.text for d in log_documents])
    top = index.search("TXN-48213-QZ", k=2)
    assert "TXN-48213-QZ" in log_documents[top[0][0]].text
    assert "TXN-48213-QX" in log_documents[top[1][0]].text


def test_params_validation() -> None:
    with pytest.raises(ValueError):
        BM25Params(b=1.5)
    with pytest.raises(ValueError):
        BM25Params(k1=-1)
