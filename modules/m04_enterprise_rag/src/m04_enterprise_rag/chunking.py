"""Four chunking strategies behind one Protocol.

=====================  =====================================================
FixedSizeChunker       Sliding character window. The naive baseline.
RecursiveCharacter...  Split on the coarsest separator that fits, recurse.
SemanticChunker        Break where adjacent-sentence embedding similarity drops.
MarkdownStructure...   Parse headings, tables (Markdown + HTML) and footnotes;
                       keep tables atomic with their header row, attach
                       footnote definitions to the chunks that reference them.
=====================  =====================================================
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

import numpy as np

from .embeddings import Embedder
from .errors import ChunkingError
from .models import Chunk, ChunkKind, Document
from .text_utils import split_sentences

logger = logging.getLogger(__name__)


@runtime_checkable
class Chunker(Protocol):
    """Splits a :class:`Document` into ordered :class:`Chunk` objects."""

    @property
    def name(self) -> str: ...

    def split(self, document: Document) -> list[Chunk]: ...


def _make_chunk(
    document: Document,
    strategy: str,
    position: int,
    text: str,
    *,
    section: str = "",
    kind: ChunkKind = "text",
    footnote_ids: Sequence[str] = (),
) -> Chunk:
    return Chunk(
        id=f"{document.id}#{strategy}-{position:03d}",
        doc_id=document.id,
        text=text,
        position=position,
        strategy=strategy,
        section=section,
        kind=kind,
        footnote_ids=tuple(footnote_ids),
        metadata={"title": document.title, "source": document.source},
    )


# --------------------------------------------------------------------------------------
# 1. Fixed-size
# --------------------------------------------------------------------------------------


class FixedSizeChunker:
    """Character windows of ``chunk_size`` with ``overlap`` characters of overlap.

    Blind to every boundary - sentences, table rows, headings. That is the point:
    it is the baseline the lab proves inadequate for structured documents.
    """

    def __init__(self, chunk_size: int = 500, overlap: int = 0) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= overlap < chunk_size:
            raise ValueError("overlap must be in [0, chunk_size)")
        self.chunk_size = chunk_size
        self.overlap = overlap

    @property
    def name(self) -> str:
        return "fixed"

    def split(self, document: Document) -> list[Chunk]:
        text = document.text
        step = self.chunk_size - self.overlap
        chunks: list[Chunk] = []
        for start in range(0, len(text), step):
            window = text[start : start + self.chunk_size]
            if window.strip():
                chunks.append(_make_chunk(document, self.name, len(chunks), window.strip()))
            if start + self.chunk_size >= len(text):
                break
        return chunks


# --------------------------------------------------------------------------------------
# 2. Recursive character
# --------------------------------------------------------------------------------------


def _split_keep_separator(text: str, separator: str) -> list[str]:
    """Split so that ``''.join(result) == text`` (separator stays on the left piece)."""
    parts = text.split(separator)
    pieces = [p + separator for p in parts[:-1]] + [parts[-1]]
    return [p for p in pieces if p]


class RecursiveCharacterChunker:
    """Recursively split on paragraph -> line -> sentence -> word -> character.

    Pieces that fit are greedily merged up to ``chunk_size``; ``overlap``
    characters of trailing pieces are carried into the next chunk.
    """

    DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")

    def __init__(
        self,
        chunk_size: int = 500,
        overlap: int = 50,
        separators: Sequence[str] = DEFAULT_SEPARATORS,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= overlap < chunk_size:
            raise ValueError("overlap must be in [0, chunk_size)")
        if not separators:
            raise ValueError("at least one separator is required")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.separators = tuple(separators)

    @property
    def name(self) -> str:
        return "recursive"

    def split(self, document: Document) -> list[Chunk]:
        pieces = self._split(document.text, self.separators)
        return [
            _make_chunk(document, self.name, i, piece) for i, piece in enumerate(p for p in pieces if p.strip())
        ]

    def _split(self, text: str, separators: Sequence[str]) -> list[str]:
        separator, remaining = separators[-1], ()
        for i, candidate in enumerate(separators):
            if candidate == "" or candidate in text:
                separator, remaining = candidate, tuple(separators[i + 1 :])
                break
        splits = list(text) if separator == "" else _split_keep_separator(text, separator)
        output: list[str] = []
        fitting: list[str] = []
        for piece in splits:
            if len(piece) <= self.chunk_size:
                fitting.append(piece)
                continue
            if fitting:
                output.extend(self._merge(fitting))
                fitting = []
            if remaining:
                output.extend(self._split(piece, remaining))
            else:  # no finer separator left: hard window
                output.extend(piece[i : i + self.chunk_size] for i in range(0, len(piece), self.chunk_size))
        if fitting:
            output.extend(self._merge(fitting))
        return output

    def _merge(self, pieces: Sequence[str]) -> list[str]:
        chunks: list[str] = []
        window: list[str] = []
        length = 0
        for piece in pieces:
            if window and length + len(piece) > self.chunk_size:
                chunks.append("".join(window).strip())
                # Carry trailing pieces as overlap, never the whole window.
                while window and (length > self.overlap or length + len(piece) > self.chunk_size):
                    length -= len(window.pop(0))
            window.append(piece)
            length += len(piece)
        if window:
            chunks.append("".join(window).strip())
        return [c for c in chunks if c]


# --------------------------------------------------------------------------------------
# 3. Semantic boundary
# --------------------------------------------------------------------------------------


class SemanticChunker:
    """Split where the embedding distance between adjacent sentence windows spikes.

    For each sentence i we embed a small window (sentence i plus ``buffer``
    neighbours on each side), compute cosine distance between consecutive
    windows, and break wherever the distance exceeds the
    ``breakpoint_percentile``-th percentile of all distances. A hard
    ``max_chars`` cap prevents runaway chunks.
    """

    def __init__(
        self,
        embedder: Embedder,
        breakpoint_percentile: float = 80.0,
        buffer: int = 1,
        max_chars: int = 1200,
        min_chars: int = 120,
    ) -> None:
        if not 0.0 < breakpoint_percentile < 100.0:
            raise ValueError("breakpoint_percentile must be in (0, 100)")
        self.embedder = embedder
        self.breakpoint_percentile = breakpoint_percentile
        self.buffer = buffer
        self.max_chars = max_chars
        self.min_chars = min_chars

    @property
    def name(self) -> str:
        return "semantic"

    def split(self, document: Document) -> list[Chunk]:
        sentences = split_sentences(document.text)
        if not sentences:
            return []
        if len(sentences) == 1:
            return [_make_chunk(document, self.name, 0, sentences[0])]
        windows = [
            " ".join(sentences[max(0, i - self.buffer) : i + self.buffer + 1]) for i in range(len(sentences))
        ]
        vectors = self.embedder.embed_documents(windows)
        if vectors.shape[0] != len(sentences):
            raise ChunkingError("embedder returned the wrong number of vectors")
        similarities = np.sum(vectors[:-1] * vectors[1:], axis=1)
        distances = 1.0 - similarities
        threshold = float(np.percentile(distances, self.breakpoint_percentile))

        groups: list[list[str]] = [[sentences[0]]]
        for i, distance in enumerate(distances, start=1):
            current_len = sum(len(s) + 1 for s in groups[-1])
            semantic_break = distance > threshold and current_len >= self.min_chars
            if semantic_break or current_len + len(sentences[i]) > self.max_chars:
                groups.append([sentences[i]])
            else:
                groups[-1].append(sentences[i])
        return [_make_chunk(document, self.name, i, "\n".join(g)) for i, g in enumerate(groups)]


# --------------------------------------------------------------------------------------
# 4. Document-structure aware (Markdown + embedded HTML tables)
# --------------------------------------------------------------------------------------

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FOOTNOTE_DEF_RE = re.compile(r"^\[\^([^\]\s]+)\]:\s?(.*)$")
_FOOTNOTE_REF_RE = re.compile(r"\[\^([^\]\s]+)\](?!:)")
_TABLE_SEPARATOR_RE = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
_HTML_ROW_RE = re.compile(r"<tr\b.*?</tr>", re.IGNORECASE | re.DOTALL)

BlockType = Literal["paragraph", "table", "html_table", "code"]


@dataclass
class _Block:
    type: BlockType
    text: str
    section_path: tuple[str, ...]


@dataclass
class _Section:
    path: tuple[str, ...]
    blocks: list[_Block] = field(default_factory=list)


class MarkdownStructureChunker:
    """Structure-aware chunking for Markdown policy documents.

    Guarantees:

    1. A chunk never spans two sections; every chunk is prefixed with its
       heading breadcrumb so it is self-describing when retrieved alone.
    2. Tables (pipe tables and ``<table>`` blocks) are atomic. If a table is
       larger than ``max_chars`` it is split *by rows* and the header row (plus
       the Markdown separator row) is repeated in every piece.
    3. A one-paragraph lead-in ending with ``:`` travels with its table.
    4. Footnote definitions are removed from the body and appended to every
       chunk that references them, so the qualification is never orphaned.
    """

    def __init__(self, max_chars: int = 1500, include_breadcrumb: bool = True, attach_footnotes: bool = True) -> None:
        if max_chars < 200:
            raise ValueError("max_chars must be >= 200")
        self.max_chars = max_chars
        self.include_breadcrumb = include_breadcrumb
        self.attach_footnotes = attach_footnotes

    @property
    def name(self) -> str:
        return "structure"

    # ---- parsing ----------------------------------------------------------------------

    @staticmethod
    def extract_footnotes(text: str) -> tuple[str, dict[str, str]]:
        """Return (body without definitions, {footnote_id: definition text})."""
        body: list[str] = []
        notes: dict[str, str] = {}
        current: str | None = None
        for line in text.splitlines():
            match = _FOOTNOTE_DEF_RE.match(line)
            if match:
                current = match.group(1)
                notes[current] = match.group(2).strip()
                continue
            if current is not None and line.startswith(("    ", "\t")) and line.strip():
                notes[current] = f"{notes[current]} {line.strip()}"
                continue
            current = None
            body.append(line)
        return "\n".join(body), notes

    def _parse(self, body: str, title: str) -> list[_Section]:
        sections: list[_Section] = [_Section(path=(title,))]
        heading_stack: list[tuple[int, str]] = []
        lines = body.splitlines()
        buffer: list[str] = []
        i = 0

        def flush_paragraph() -> None:
            if buffer and any(b.strip() for b in buffer):
                sections[-1].blocks.append(_Block("paragraph", "\n".join(buffer).strip(), sections[-1].path))
            buffer.clear()

        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            heading = _HEADING_RE.match(stripped)
            if heading:
                flush_paragraph()
                level, text = len(heading.group(1)), heading.group(2)
                if level == 1 and not heading_stack and not sections[-1].blocks:
                    sections[-1] = _Section(path=(text,))  # the H1 is the document title
                    title = text
                    i += 1
                    continue
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, text))
                sections.append(_Section(path=(title, *[h for _, h in heading_stack])))
            elif stripped.startswith("```"):
                flush_paragraph()
                fence = [line]
                i += 1
                while i < len(lines) and not lines[i].strip().startswith("```"):
                    fence.append(lines[i])
                    i += 1
                if i < len(lines):
                    fence.append(lines[i])
                sections[-1].blocks.append(_Block("code", "\n".join(fence), sections[-1].path))
            elif stripped.startswith("|"):
                flush_paragraph()
                rows = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    rows.append(lines[i].rstrip())
                    i += 1
                sections[-1].blocks.append(_Block("table", "\n".join(rows), sections[-1].path))
                continue
            elif stripped.lower().startswith("<table"):
                flush_paragraph()
                html = [line]
                while "</table>" not in lines[i].lower() and i + 1 < len(lines):
                    i += 1
                    html.append(lines[i])
                sections[-1].blocks.append(_Block("html_table", "\n".join(html).strip(), sections[-1].path))
            elif not stripped:
                flush_paragraph()
            else:
                buffer.append(line)
            i += 1
        flush_paragraph()
        return [s for s in sections if s.blocks]

    # ---- table splitting --------------------------------------------------------------

    def _split_markdown_table(self, table: str, budget: int) -> list[str]:
        rows = table.splitlines()
        header_len = 2 if len(rows) > 1 and _TABLE_SEPARATOR_RE.match(rows[1].strip()) else 1
        header, body = rows[:header_len], rows[header_len:]
        return self._pack_rows(header, body, budget, joiner="\n", suffix=[])

    def _split_html_table(self, table: str, budget: int) -> list[str]:
        rows = _HTML_ROW_RE.findall(table)
        if len(rows) < 2:
            return [table]
        open_tag = table[: table.lower().find("<tr")].strip() or "<table>"
        header = [open_tag, rows[0].strip()]
        return self._pack_rows(header, [r.strip() for r in rows[1:]], budget, joiner="\n", suffix=["</table>"])

    @staticmethod
    def _pack_rows(header: list[str], body: list[str], budget: int, joiner: str, suffix: list[str]) -> list[str]:
        pieces: list[str] = []
        current: list[str] = []
        fixed = len(joiner.join(header + suffix)) + len(joiner)
        for row in body:
            size = fixed + len(joiner.join(current + [row]))
            if current and size > budget:
                pieces.append(joiner.join(header + current + suffix))
                current = []
            current.append(row)
        if current or not pieces:
            pieces.append(joiner.join(header + current + suffix))
        return pieces

    # ---- assembly ---------------------------------------------------------------------

    def split(self, document: Document) -> list[Chunk]:
        body, footnotes = self.extract_footnotes(document.text)
        sections = self._parse(body, document.title)
        chunks: list[Chunk] = []

        def emit(path: tuple[str, ...], content: str, kind: ChunkKind) -> None:
            refs = list(dict.fromkeys(_FOOTNOTE_REF_RE.findall(content)))
            attached = [r for r in refs if r in footnotes] if self.attach_footnotes else []
            missing = [r for r in refs if r not in footnotes]
            if missing:
                logger.warning("doc %s references undefined footnotes: %s", document.id, missing)
            breadcrumb = " > ".join(path)
            parts = [f"[{breadcrumb}]"] if self.include_breadcrumb else []
            parts.append(content)
            if attached:
                parts.append("Footnotes:\n" + "\n".join(f"[^{r}]: {footnotes[r]}" for r in attached))
            section_label = " > ".join(path[1:]) or path[0]
            chunks.append(
                _make_chunk(
                    document,
                    self.name,
                    len(chunks),
                    "\n\n".join(parts),
                    section=section_label,
                    kind=kind,
                    footnote_ids=attached,
                )
            )

        for section in sections:
            # Reserve room for breadcrumb + footnotes so the cap is on the final text.
            budget = max(200, self.max_chars - len(" > ".join(section.path)) - 4)
            pending: list[str] = []
            pending_len = 0

            def flush(path: tuple[str, ...] = section.path) -> None:
                nonlocal pending, pending_len
                if pending:
                    emit(path, "\n\n".join(pending), "text")
                pending, pending_len = [], 0

            for block in section.blocks:
                if block.type in ("table", "html_table"):
                    lead_in = ""
                    if pending and pending[-1].rstrip().endswith(":") and len(pending[-1]) < 400:
                        lead_in = pending.pop()
                        pending_len -= len(lead_in)
                    flush()
                    table_budget = budget - len(lead_in) - 2
                    pieces = (
                        self._split_markdown_table(block.text, table_budget)
                        if block.type == "table"
                        else self._split_html_table(block.text, table_budget)
                    )
                    for piece in pieces:
                        emit(section.path, f"{lead_in}\n\n{piece}" if lead_in else piece, "table")
                    continue
                if pending and pending_len + len(block.text) + 2 > budget:
                    flush()
                if len(block.text) > budget:
                    # A single oversized paragraph: fall back to sentence packing within the section.
                    for piece in RecursiveCharacterChunker(budget, 0, ("\n", ". ", " ", ""))._split(
                        block.text, ("\n", ". ", " ", "")
                    ):
                        emit(section.path, piece.strip(), "text")
                    continue
                pending.append(block.text)
                pending_len += len(block.text) + 2
            flush()

        if not chunks and document.text.strip():
            raise ChunkingError(f"document {document.id} produced no chunks")
        return chunks
