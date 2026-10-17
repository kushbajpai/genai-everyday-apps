"""Chunking: naive strategies break structure; the structure-aware chunker preserves it."""

from __future__ import annotations

import pytest

from m04_enterprise_rag.chunking import (
    FixedSizeChunker,
    MarkdownStructureChunker,
    RecursiveCharacterChunker,
    SemanticChunker,
)
from m04_enterprise_rag.embeddings import HashingEmbedder
from m04_enterprise_rag.models import Document
from m04_enterprise_rag.retrieval_eval import oracle_hit_rate


def test_fixed_size_windows_cover_document(policy_doc: Document) -> None:
    chunks = FixedSizeChunker(chunk_size=500).split(policy_doc)
    assert all(len(c.text) <= 500 for c in chunks)
    assert [c.position for c in chunks] == list(range(len(chunks)))
    assert len({c.id for c in chunks}) == len(chunks)


def test_fixed_size_splits_table_row_from_header(policy_doc: Document) -> None:
    chunks = FixedSizeChunker(chunk_size=500).split(policy_doc)
    holder = next(c for c in chunks if "<td>Electric car</td>" in c.text)
    assert "Rate per km" not in holder.text  # the header row lives in another chunk


def test_fixed_size_orphans_footnotes(policy_doc: Document) -> None:
    chunks = FixedSizeChunker(chunk_size=500).split(policy_doc)
    holder = next(c for c in chunks if "excludes alcoholic beverages" in c.text)
    assert "$95" not in holder.text and "Meals & incidentals" not in holder.text


def test_fixed_size_validates_arguments() -> None:
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=100, overlap=100)


def test_recursive_respects_size_and_overlap() -> None:
    text = " ".join(f"Sentence number {i} talks about lodging caps." for i in range(80))
    doc = Document(id="d", title="t", text=text)
    chunks = RecursiveCharacterChunker(chunk_size=200, overlap=100).split(doc)
    assert len(chunks) > 5
    assert all(len(c.text) <= 200 for c in chunks)
    # overlap is carried in whole pieces (sentences here) up to 100 chars
    shared = sum(1 for a, b in zip(chunks, chunks[1:], strict=False) if a.text.split(". ")[-1][:20] in b.text)
    assert shared >= len(chunks) // 2


def test_recursive_hard_splits_unbreakable_text() -> None:
    doc = Document(id="d", title="t", text="x" * 450)
    chunks = RecursiveCharacterChunker(chunk_size=100, overlap=0).split(doc)
    assert [len(c.text) for c in chunks] == [100, 100, 100, 100, 50]


def test_semantic_chunker_is_deterministic(policy_doc: Document) -> None:
    chunker = SemanticChunker(HashingEmbedder(), max_chars=800)
    first, second = chunker.split(policy_doc), chunker.split(policy_doc)
    assert [c.text for c in first] == [c.text for c in second]
    assert all(len(c.text) <= 800 + 200 for c in first)


def test_structure_keeps_tables_atomic_with_header(structure_chunks: list) -> None:
    tables = [c for c in structure_chunks if c.kind == "table"]
    assert len(tables) == 3
    per_diem = next(c for c in tables if "| Tier 1 |" in c.text)
    assert "Lodging cap G7-G9" in per_diem.text
    assert "The following nightly lodging caps" in per_diem.text  # lead-in travels with table
    mileage = next(c for c in tables if "Electric car" in c.text)
    assert "Rate per km" in mileage.text and mileage.text.rstrip().endswith("</table>")


def test_structure_attaches_footnotes_to_referencing_chunks(structure_chunks: list) -> None:
    per_diem = next(c for c in structure_chunks if "| Tier 1 |" in c.text)
    assert per_diem.footnote_ids == ("2",)
    assert "excludes alcoholic beverages" in per_diem.text
    air = next(c for c in structure_chunks if "under 6 hours" in c.text)
    assert "documented medical need" in air.text
    # definitions are removed from the body: no chunk is just a footnote dump
    assert not any(c.text.count("[^") > 6 for c in structure_chunks)


def test_structure_prefixes_breadcrumb_and_section(structure_chunks: list) -> None:
    chunk = next(c for c in structure_chunks if "Extended stays over 30 nights" in c.text)
    assert chunk.section == "3. Lodging and Per-Diem Allowances > 3.3 Extended Stays"
    assert chunk.text.startswith("[Aldermoor Industries Global Travel and Expense Policy > 3. Lodging")


def test_structure_splits_large_table_by_rows_repeating_header() -> None:
    rows = "\n".join(f"| Item {i} | ${i * 10} | Approver {i} |" for i in range(60))
    doc = Document(id="big", title="Big", text=f"# Big\n\n## Limits\n\n| Item | Cap | Approver |\n|---|---|---|\n{rows}\n")
    chunks = MarkdownStructureChunker(max_chars=400).split(doc)
    assert len(chunks) > 3
    for c in chunks:
        assert c.kind == "table"
        assert "| Item | Cap | Approver |" in c.text and "|---|---|---|" in c.text
        assert len(c.text) <= 400
    joined = "\n".join(chunks_text for chunks_text in (c.text for c in chunks))
    assert all(f"| Item {i} |" in joined for i in range(60))


def test_structure_splits_large_html_table_repeating_header() -> None:
    rows = "\n".join(f"<tr><td>Vehicle {i}</td><td>$0.{i:02d}</td></tr>" for i in range(40))
    html = f"<table>\n<tr><th>Vehicle</th><th>Rate</th></tr>\n{rows}\n</table>"
    doc = Document(id="html", title="HTML", text=f"# HTML\n\n## Rates\n\n{html}\n")
    chunks = MarkdownStructureChunker(max_chars=400).split(doc)
    assert len(chunks) > 2
    assert all("<th>Vehicle</th>" in c.text and c.text.endswith("</table>") for c in chunks)


def test_structure_warns_on_undefined_footnote(caplog: pytest.LogCaptureFixture) -> None:
    doc = Document(id="fn", title="FN", text="# FN\n\n## A\n\nSee this.[^9]\n")
    chunks = MarkdownStructureChunker().split(doc)
    assert chunks[0].footnote_ids == ()
    assert "undefined footnotes" in caplog.text


def test_oracle_upper_bound_by_strategy(policy_doc: Document, probes: list) -> None:
    fixed = oracle_hit_rate(FixedSizeChunker(500).split(policy_doc), probes)
    structure = oracle_hit_rate(MarkdownStructureChunker().split(policy_doc), probes)
    assert structure == 1.0
    assert fixed < 0.5
