# Building the Pipeline: Chunking, ChromaDB, Re-Ranking and Ragas-Style Evaluation

This lesson goes through the production code in `src/m04_enterprise_rag/` block by block. Every snippet here is copied from the package, so you can open the file and read it in context. The emphasis is on *why* each block is shaped the way it is. Ninety percent of a RAG system's quality comes from decisions that look boring in a diff.

## Architecture and Package Layout

```text
src/m04_enterprise_rag/
  models.py          Document, Chunk, RetrievedChunk, Citation, VerifiedClaim, RefusalReason
  text_utils.py      tokenisation / stemming shared by every offline component
  chunking.py        Chunker protocol + Fixed, Recursive, Semantic, MarkdownStructure
  embeddings.py      Embedder protocol + HashingEmbedder (offline) + SentenceTransformerEmbedder
  vectorstore.py     VectorStore protocol + InMemoryVectorStore (tests) + ChromaVectorStore
  rerank.py          Reranker protocol + LexicalCrossScorer + CrossEncoder (BGE) + Cohere
  retrieval.py       RRF fusion + TwoStageRetriever
  ingestion.py       IngestionPipeline (chunk -> embed -> upsert, idempotent)
  query_transform.py Identity / HyDE / MultiQuery / StepBack transformers
  schemas.py         Pydantic schemas for every structured LLM output
  prompts.py         XML-tagged prompt builders
  llm.py             LLMClient protocol + AnthropicLLM + ScriptedLLM
  heuristic_llm.py   deterministic offline LLM that parses the same prompts
  judges.py          SupportJudge protocol + lexical and LLM NLI judges
  generation.py      CitedAnswerGenerator
  pipeline.py        RAGPipeline (baseline) + answer rendering
  enterprise.py      EnterpriseRAGPipeline (assignment solution, lesson 5)
  evaluation.py      RagasEvaluator, triangulate(), SyntheticTestsetGenerator
  retrieval_eval.py  hit-rate@k probes for the chunking lab
  factory.py         offline/live component wiring for the labs
```

Every external dependency (embedding model, vector DB, re-ranker, LLM) sits behind a `typing.Protocol`. That's what makes the system testable: the pytest suite swaps in a hashing embedder, a NumPy store, a lexical cross-scorer and a scripted LLM, and runs 90+ tests in about 5 seconds with no network. The same seams let you swap ChromaDB for pgvector or BGE for Cohere in production without touching pipeline logic.

## The Data Model: Chunks with Citable Identity

```python
class Chunk(BaseModel):
    """A retrievable unit of text with enough metadata to cite it."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(description="Globally unique chunk id: '<doc_id>#<strategy>-<position>'.")
    doc_id: str
    text: str = Field(description="Exactly what is embedded, re-ranked and shown to the LLM.")
    position: int = Field(ge=0, description="0-based order of the chunk inside its document.")
    strategy: str = Field(description="Name of the chunker that produced the chunk.")
    section: str = Field(default="", description="Heading breadcrumb, e.g. '3. Lodging > 3.2 Rates'.")
    kind: ChunkKind = "text"
    footnote_ids: tuple[str, ...] = Field(default=(), description="Footnotes attached to this chunk.")
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        """SHA-256 of the chunk text; used for idempotent re-ingestion."""
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()
```

Design decisions:

- **`frozen=True`**: chunks are values. A chunk that mutates after it was embedded is a chunk whose vector no longer matches its text.
- **`id` is deterministic**: `<doc_id>#<strategy>-<position>`. Re-ingesting the same document produces the same ids, so `upsert` overwrites instead of duplicating, and the ids the LLM cites stay meaningful in audit logs. `Document` rejects `#` in ids so the separator is unambiguous.
- **`text` is exactly what gets embedded, re-ranked and shown to the LLM.** In the structure-aware chunker it includes the breadcrumb and attached footnotes. Keeping a separate "display text" that differs from the embedded text is a classic source of "the retriever found it, but the model never saw the footnote" bugs.
- **`content_hash`** drives deduplication at ingestion.

The retrieval result keeps the provenance of its ranking:

```python
class RetrievedChunk(BaseModel):
    """A chunk after both retrieval stages, carrying the provenance of its rank."""

    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    vector_score: float = Field(description="Best first-stage similarity across query variants.")
    vector_rank: int = Field(ge=1, description="1-based rank after first-stage fusion.")
    rerank_score: float | None = Field(
        default=None, description="Cross-encoder relevance in [0, 1]; None if not re-ranked."
    )
    rank: int = Field(ge=1, description="Final 1-based rank.")

    @property
    def relevance(self) -> float:
        """The best available relevance signal (re-ranker beats raw cosine)."""
        return self.rerank_score if self.rerank_score is not None else max(0.0, self.vector_score)
```

`vector_rank` and `rerank_score` sit side by side, so you can see (and test) that the re-ranker promoted a chunk. `relevance` gives downstream code one signal to threshold on, preferring the calibrated cross-encoder score over raw cosine.

## Structure-Aware Chunking Implementation

All four chunkers implement one protocol:

```python
@runtime_checkable
class Chunker(Protocol):
    """Splits a :class:`Document` into ordered :class:`Chunk` objects."""

    @property
    def name(self) -> str: ...

    def split(self, document: Document) -> list[Chunk]: ...
```

The fixed-size baseline is deliberately naive:

```python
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
```

The structure-aware chunker starts by pulling footnote definitions out of the body, including indented continuation lines:

```python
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
```

Removing definitions from the body matters for two reasons. If they stay in, they form an orphan chunk at the end of the document that pollutes retrieval. And they are re-attached exactly where they're referenced, so nothing is lost.

Oversized tables are split by row, with the header repeated in every piece:

```python
def _split_markdown_table(self, table: str, budget: int) -> list[str]:
    rows = table.splitlines()
    header_len = 2 if len(rows) > 1 and _TABLE_SEPARATOR_RE.match(rows[1].strip()) else 1
    header, body = rows[:header_len], rows[header_len:]
    return self._pack_rows(header, body, budget, joiner="\n", suffix=[])
```

```python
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
```

`_pack_rows` budgets for the header *before* adding rows (`fixed`), so every piece, header included, stays under the cap. The HTML variant reuses it with `</table>` as a suffix, so each piece is well-formed HTML that a downstream renderer (or the LLM) can read.

The assembly loop is where the policy lives:

```python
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
```

Things to notice:

1. `emit` finds footnote references in the chunk content and appends their definitions. A reference to an undefined footnote is logged as a warning (it's a data-quality issue in the source document) but never fails ingestion.
2. The breadcrumb is part of the chunk text. That puts section vocabulary ("Per-Diem Rate Table") into the embedding, which is often exactly what a short query needs.
3. A pending paragraph that ends with `:` is popped and moved into the table chunk. Lead-ins like "The following ... apply:" carry the table's units and scope ("in US dollars, by city tier and employee grade band").
4. A single paragraph larger than the budget falls back to recursive splitting *within the section*. Structure first, size second.
5. A document with text but no chunks raises `ChunkingError`. `IngestionPipeline` catches it per document, records it in the report, and carries on with the rest of the batch.

## Embeddings and the ChromaDB Vector Store

The embedder protocol is small on purpose:

```python
@runtime_checkable
class Embedder(Protocol):
    """Anything that maps text to L2-normalised dense vectors."""

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> FloatMatrix: ...

    def embed_query(self, text: str) -> FloatVector: ...
```

`embed_query` and `embed_documents` are separate because real models are *asymmetric*: `SentenceTransformerEmbedder` adds the BGE query instruction only on the query side. The offline `HashingEmbedder` hashes stemmed unigrams and bigrams into signed buckets:

```python
def _vector(self, text: str) -> FloatVector:
    terms = content_terms(text)
    features: Counter[str] = Counter(terms)
    weights: dict[str, float] = {f: 1.0 for f in features}
    if self._use_bigrams:
        for a, b in bigrams(terms):
            key = f"{a}__{b}"
            features[key] += 1
            weights[key] = self._bigram_weight
    if not features:
        features["<empty>"] = 1
        weights["<empty>"] = 1.0
    vec = np.zeros(self._dimension, dtype=np.float32)
    for feature, tf in features.items():
        idx, sign = self._bucket(feature)
        vec[idx] += sign * weights[feature] * (1.0 + math.log(tf))
    return l2_normalize(vec)[0]
```

Signed hashing (+1/-1 from a second hash bit) makes collisions cancel out in expectation, so they don't inflate similarity. `1 + log(tf)` dampens repeated terms. The `<empty>` feature guarantees a non-zero vector: a zero vector makes cosine distance undefined, and Chroma would return NaN distances.

The Chroma store opens its collection like this:

```python
def _open(self) -> Any:
    try:
        return self._client.get_or_create_collection(
            name=self._name, embedding_function=None, metadata={"hnsw:space": "cosine"}
        )
    except Exception as exc:
        raise VectorStoreError(f"could not open chroma collection {self._name!r}: {exc}") from exc
```

`embedding_function=None` is the most important argument in the file. Without it, Chroma embeds documents with its default ONNX model (downloaded at runtime) while your queries come from a different embedder: two vector spaces, silently incompatible. `hnsw:space = cosine` makes `distance = 1 - cosine`, which we convert back to similarity.

```python
def query(self, embedding: NDArray[np.float32], k: int, where: Where | None = None) -> list[ScoredChunk]:
    total = self._collection.count()
    if k <= 0 or total == 0:
        return []
    query = l2_normalize(np.asarray(embedding, dtype=np.float32))[0]
    chroma_where: dict[str, Any] | None = None
    if where:
        clauses = [{field: {"$eq": value}} for field, value in where.items()]
        chroma_where = clauses[0] if len(clauses) == 1 else {"$and": clauses}
    try:
        result = self._collection.query(
            query_embeddings=[query.tolist()],
            n_results=min(k, total),
            where=chroma_where,
            include=["metadatas", "distances"],
        )
    except Exception as exc:
        raise VectorStoreError(f"chroma query failed: {exc}") from exc
    metadatas = (result.get("metadatas") or [[]])[0] or []
    distances = (result.get("distances") or [[]])[0] or []
    hits: list[ScoredChunk] = []
    for meta, distance in zip(metadatas, distances, strict=True):
        if meta is None or "_chunk" not in meta:
            raise VectorStoreError("chroma returned a record without the serialized chunk")
        chunk = Chunk.model_validate_json(str(meta["_chunk"]))
        hits.append(ScoredChunk(chunk=chunk, score=1.0 - float(distance)))
    # HNSW is approximate and tie order is unspecified; impose a deterministic order.
    hits.sort(key=lambda h: (-round(h.score, 6), h.chunk.id))
    return hits
```

The full `Chunk` is serialised into a `_chunk` metadata field, while scalar copies (`doc_id`, `section`, `kind`, `strategy`) stay filterable. Chroma metadata values must be scalars, and round-tripping the Pydantic model avoids a lossy hand-written mapping. HNSW returns an arbitrary member of a group of tied scores, so results are re-sorted with a deterministic tie-break, and the parity test against the in-memory store compares scores exactly but ids only where scores are unique. Every Chroma exception is wrapped in `VectorStoreError` so callers deal with one error family.

## Two-Stage Retrieval and Cross-Encoder Re-Ranking

The re-ranker protocol scores pairs, and one function applies it:

```python
@runtime_checkable
class Reranker(Protocol):
    """Scores (query, passage) pairs; higher is more relevant, range [0, 1]."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...
```

```python
def rerank(
    reranker: Reranker, query: str, candidates: Sequence[RetrievedChunk], top_n: int | None = None
) -> list[RetrievedChunk]:
    """Apply ``reranker`` to first-stage candidates and return them re-ordered.

    Ties are broken by the original vector rank so the output is deterministic.
    """
    if not candidates:
        return []
    scores = reranker.score(query, [c.chunk.text for c in candidates])
    if len(scores) != len(candidates):
        raise RerankError(f"reranker returned {len(scores)} scores for {len(candidates)} candidates")
    for s in scores:
        if not math.isfinite(s):
            raise RerankError("reranker returned a non-finite score")
    order = sorted(range(len(candidates)), key=lambda i: (-scores[i], candidates[i].vector_rank))
    if top_n is not None:
        order = order[:top_n]
    return [
        candidates[i].model_copy(update={"rerank_score": float(scores[i]), "rank": new_rank})
        for new_rank, i in enumerate(order, start=1)
    ]
```

The function validates the backend's output (count, finiteness), because a re-ranker returning 19 scores for 20 candidates would otherwise shift every score onto the wrong chunk without anyone noticing. Ties fall back to vector rank, which makes the order deterministic.

The real cross-encoder is imported lazily so that `sentence-transformers` (and its PyTorch dependency) is optional:

```python
def score(self, query: str, passages: Sequence[str]) -> list[float]:  # pragma: no cover - needs model
    if not passages:
        return []
    raw = self._model.predict([(query, p) for p in passages], batch_size=self._batch_size)
    values = [float(v) for v in raw]
    # Some sentence-transformers versions already apply a sigmoid for 1-label models.
    if any(v < 0.0 or v > 1.0 for v in values):
        values = [_sigmoid(v) for v in values]
    return values
```

The deterministic test double scores the pair jointly:

```python
def pair_score(self, query: str, passage: str) -> float:
    q_terms = list(dict.fromkeys(content_terms(query)))
    if not q_terms:
        return 0.0
    p_terms_list = content_terms(passage)
    p_terms = set(p_terms_list)
    weights = {t: self.number_weight if is_number(t) else 1.0 for t in q_terms}
    coverage = sum(w for t, w in weights.items() if t in p_terms) / sum(weights.values())
    q_bigrams = set(bigrams(q_terms))
    phrase = len(q_bigrams & set(bigrams(p_terms_list))) / len(q_bigrams) if q_bigrams else coverage
    return round(self.coverage_weight * coverage + (1.0 - self.coverage_weight) * phrase, 6)
```

The hosted option uses `httpx` with an injectable client, so tests exercise the real parsing and error mapping through `httpx.MockTransport`:

```python
def score(self, query: str, passages: Sequence[str]) -> list[float]:
    if not passages:
        return []
    payload: dict[str, Any] = {
        "model": self._model,
        "query": query,
        "documents": list(passages),
        "top_n": len(passages),
    }
    try:
        response = self._client.post(self.ENDPOINT, json=payload, headers=self._headers)
        response.raise_for_status()
        body = response.json()
    except httpx.HTTPStatusError as exc:
        raise RerankError(f"cohere rerank HTTP {exc.response.status_code}: {exc.response.text[:200]}") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise RerankError(f"cohere rerank request failed: {exc}") from exc
    scores = [0.0] * len(passages)
    seen: set[int] = set()
    for item in body.get("results", []):
        index = item.get("index")
        value = item.get("relevance_score")
        if not isinstance(index, int) or not 0 <= index < len(passages) or not isinstance(value, int | float):
            raise RerankError(f"malformed cohere rerank result: {item!r}")
        scores[index] = float(value)
        seen.add(index)
    if len(seen) != len(passages):
        raise RerankError(f"cohere returned {len(seen)} scores for {len(passages)} documents")
    return scores
```

The retriever ties the two stages together:

```python
def reciprocal_rank_fusion(result_lists: Sequence[Sequence[ScoredChunk]], k: int = 60) -> list[RetrievedChunk]:
    """Fuse ranked lists with RRF (Module 3): ``score(d) = sum 1 / (k + rank_i(d))``.

    ``vector_score`` on the output keeps the best cosine seen for the chunk so
    downstream code can still reason about absolute similarity.
    """
    fused: dict[str, float] = {}
    best: dict[str, ScoredChunk] = {}
    first_seen: dict[str, int] = {}
    for list_index, results in enumerate(result_lists):
        for rank, hit in enumerate(results, start=1):
            cid = hit.chunk.id
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
            if cid not in best or hit.score > best[cid].score:
                best[cid] = hit
            first_seen.setdefault(cid, list_index * 10_000 + rank)
    order = sorted(fused, key=lambda cid: (-fused[cid], first_seen[cid]))
    return [
        RetrievedChunk(chunk=best[cid].chunk, vector_score=best[cid].score, vector_rank=r, rank=r)
        for r, cid in enumerate(order, start=1)
    ]
```

```python
def retrieve(
    self,
    question: str,
    transformation: QueryTransformation | None = None,
    where: Where | None = None,
) -> RetrievalResult:
    started = time.perf_counter()
    transformation = transformation or QueryTransformation(
        original=question, strategy="identity", search_queries=[question]
    )
    result_lists = [self.store.query(v, self.first_stage_k, where) for v in self._query_vectors(transformation)]
    candidates = reciprocal_rank_fusion(result_lists, k=self.rrf_k)[: self.first_stage_k]
    stage1_ms = (time.perf_counter() - started) * 1000
    if self.reranker is None:
        reranked = candidates[: self.top_n]
    else:
        # Re-rank against the user's ORIGINAL question, never the HyDE text:
        # the hypothetical document may contain invented specifics.
        reranked = rerank(self.reranker, question, candidates, top_n=self.top_n)
    logger.debug(
        "retrieve q=%r strategy=%s candidates=%d stage1=%.1fms total=%.1fms",
        question,
        transformation.strategy,
        len(candidates),
        stage1_ms,
        (time.perf_counter() - started) * 1000,
    )
    return RetrievalResult(
        question=question, transformation=transformation, candidates=candidates, reranked=reranked
    )
```

`top_n <= first_stage_k` is enforced in the constructor. Multi-query transformations produce several query vectors that are fused with RRF (Module 3). A HyDE transformation produces one averaged vector. Either way the re-ranker sees `question`, the user's original words.

## Query Rewriting with HyDE

```python
def transform(self, question: str) -> QueryTransformation:
    try:
        out = self.llm.generate(
            system=QUERY_REWRITE_SYSTEM,
            prompt=hyde_prompt(question, self.n_documents),
            schema=HypotheticalDocuments,
            max_tokens=1024,
        )
    except LLMError as exc:
        logger.warning("HyDE failed, falling back to identity: %s", exc)
        return _identity(question, f"hyde_failed: {exc}")
    passages = [p.strip()[: self.max_chars] for p in out.passages if p.strip()][: self.n_documents]
    if not passages:
        return _identity(question, "hyde_returned_no_passages")
    return QueryTransformation(
        original=question, strategy="hyde", search_queries=[question], hypothetical_documents=passages
    )
```

The vector math lives in the retriever, which averages the question vector with the hypothetical passages:

```python
def _query_vectors(self, transformation: QueryTransformation) -> list[np.ndarray]:
    if transformation.hypothetical_documents:
        # HyDE: average the question vector with the hypothetical-answer vectors.
        # Keeping the question in the mix anchors retrieval if the fake doc drifts.
        question_vec = self.embedder.embed_query(transformation.original)
        doc_vecs = self.embedder.embed_documents(transformation.hypothetical_documents)
        stacked = np.vstack([question_vec[None, :], doc_vecs])
        return [l2_normalize(stacked.mean(axis=0))[0]]
    queries = transformation.search_queries or [transformation.original]
    return [self.embedder.embed_query(q) for q in queries]
```

The transformer returns a typed `QueryTransformation` and never raises. On an `LLMError` it records `fallback_reason` and degrades to identity, and the pipeline response carries the transformation, so a dashboard can count how often HyDE is failing. Passages are length-capped because a runaway generation would otherwise dominate the averaged vector.

## Claude Structured Outputs Behind a Protocol

Every LLM interaction goes through one method:

```python
@runtime_checkable
class LLMClient(Protocol):
    """Generate an instance of ``schema`` from a system + user prompt."""

    def generate(self, *, system: str, prompt: str, schema: type[T], max_tokens: int = 2048) -> T: ...
```

The Claude adapter:

```python
def generate(self, *, system: str, prompt: str, schema: type[T], max_tokens: int = 2048) -> T:
    kwargs: dict[str, Any] = {
        "model": self.model,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": prompt}],
        "output_format": schema,
    }
    if self.effort is not None:
        kwargs["output_config"] = {"effort": self.effort}
    if self.adaptive_thinking:
        kwargs["thinking"] = {"type": "adaptive"}
    try:
        response = self._client.messages.parse(**kwargs)
    except Exception as exc:  # anthropic.APIError and transport errors
        status = getattr(exc, "status_code", None)
        raise LLMError(f"Claude call failed ({type(exc).__name__}, status={status}): {exc}") from exc

    usage = getattr(response, "usage", None)
    if usage is not None:
        self.usage.add(int(getattr(usage, "input_tokens", 0)), int(getattr(usage, "output_tokens", 0)))
    stop_reason = getattr(response, "stop_reason", None)
    if stop_reason == "refusal":
        raise LLMError(f"Claude refused the {schema.__name__} request")
    if stop_reason == "max_tokens":
        raise LLMError(f"{schema.__name__} output truncated at max_tokens={max_tokens}; raise the limit")
    parsed = getattr(response, "parsed_output", None)
    if parsed is None:
        block_types = [getattr(b, "type", "?") for b in getattr(response, "content", [])]
        raise LLMError(f"no parsed {schema.__name__} in response (stop={stop_reason}, blocks={block_types})")
    if not isinstance(parsed, schema):
        raise LLMError(f"expected {schema.__name__}, got {type(parsed).__name__}")
    logger.debug("claude %s ok: usage=%s", schema.__name__, usage)
    return parsed
```

Design decisions, each mapped to an API fact for `claude-opus-5-5`:

- `messages.parse(output_format=Schema)` turns the Pydantic model into a JSON Schema, constrains decoding to it, and returns `response.parsed_output` as a validated instance.
- No `temperature`, `top_p` or `top_k`: this model rejects them with a 400. Reasoning depth is set through `output_config={"effort": "low"}`, and the SDK merges the schema into the same `output_config`.
- `stop_reason` is checked *before* trusting the content. `refusal` and `max_tokens` are raised as `LLMError` with an actionable message.
- Usage is accumulated and costed at $4 / $20 per million input/output tokens, so every lab run in live mode prints its cost.
- No assistant prefill, no forced `tool_choice`. Structured outputs make both unnecessary.

The answer schema is the contract between generation and verification:

```python
class CitedAnswer(BaseModel):
    """A citation-bearing answer: every claim carries the chunk ids that support it."""

    answerable: bool = Field(description="False if the sources do not contain the answer.")
    claims: list[CitedClaim] = Field(description="The answer as atomic claims, in reading order. Empty if not answerable.")
    insufficient_context_reason: str = Field(description="Why the sources are insufficient; empty if answerable.")
```

All fields are required, and "optional" is expressed as an empty string or list. That keeps the schema friendly to structured outputs, and the model never has to decide whether to omit a key. Prompts wrap all variable input in XML tags and escape closing tags in chunk text:

```python
def render_sources(sources: Sequence[SourceRef]) -> str:
    body = "\n".join(
        f'<source id="{s.id}" section="{_attr(s.section)}">\n{_escape(s.text)}\n</source>' for s in sources
    )
    return f"<sources>\n{body}\n</sources>"
```

Tags give Claude unambiguous instruction/data boundaries. They also let `HeuristicLLM` (the offline stand-in) parse the *same* prompts, so offline and live mode exercise identical pipeline code.

## The Ragas-Style Evaluator

Faithfulness is a two-call pipeline, claim extraction followed by NLI:

```python
def faithfulness(self, question: str, answer: str, contexts: Sequence[str]) -> tuple[float | None, list[ClaimSupport]]:
    if not answer.strip() or not contexts:
        return None, []
    extracted = self.llm.generate(
        system=JUDGE_SYSTEM, prompt=claim_extraction_prompt(question, answer), schema=ExtractedClaims, max_tokens=1024
    )
    claims = [c.strip() for c in extracted.claims if c.strip()]
    if not claims:
        return None, []
    verdicts = self.judge.verify(claims, "\n\n".join(contexts))
    return round(sum(v.supported for v in verdicts) / len(verdicts), 4), verdicts
```

The NLI step lives behind the `SupportJudge` protocol, so the evaluator and the enterprise pipeline's citation verifier share it. The LLM judge is conservative: a claim the judge didn't return a verdict for counts as unsupported.

```python
def verify(self, claims: Sequence[str], evidence: str) -> list[ClaimSupport]:
    if not claims:
        return []
    try:
        result = self.llm.generate(
            system=JUDGE_SYSTEM, prompt=nli_prompt(evidence, claims), schema=ClaimVerdicts, max_tokens=self.max_tokens
        )
    except LLMError:
        logger.exception("NLI judge failed; marking all %d claims unsupported", len(claims))
        return [ClaimSupport(claim=c, supported=False, score=0.0, reason="judge call failed") for c in claims]
    by_index = {v.index: v for v in result.verdicts if 0 <= v.index < len(claims)}
    out: list[ClaimSupport] = []
    for i, claim in enumerate(claims):
        verdict = by_index.get(i)
        if verdict is None:
            out.append(ClaimSupport(claim=claim, supported=False, score=0.0, reason="judge omitted this claim"))
            continue
        ok = verdict.verdict == "supported"
        out.append(ClaimSupport(claim=claim, supported=ok, score=1.0 if ok else 0.0, reason=verdict.reason))
    return out
```

Answer relevance reverse-generates questions and compares embeddings:

```python
def answer_relevance(self, question: str, answer: str) -> tuple[float | None, list[str]]:
    if not answer.strip():
        return None, []
    out = self.llm.generate(
        system=JUDGE_SYSTEM,
        prompt=question_generation_prompt(answer, self.n_questions),
        schema=GeneratedQuestions,
        max_tokens=512,
    )
    questions = [q for q in out.questions if q.strip()]
    if out.noncommittal or not questions:
        return 0.0, questions
    q_vec = self.embedder.embed_query(question)
    sims = [_cosine(q_vec, self.embedder.embed_query(g)) for g in questions]
    return round(max(0.0, fmean(sims)), 4), questions
```

Undefined is not zero: an empty answer returns `None`, and `evaluate()` never scores a refusal on faithfulness or relevance. Mixing refusals into a faithfulness average makes the number meaningless.

Triangulation maps a triad reading to the stage that's most likely failing:

```python
def triangulate(
    faithfulness: float | None,
    answer_relevance: float | None,
    context_relevance: float | None,
    thresholds: TriadThresholds | None = None,
) -> list[str]:
    """Map a triad reading to the most likely failing stage."""
    t = thresholds or TriadThresholds()
    issues: list[str] = []
    if context_relevance is not None and context_relevance < t.context_relevance:
        issues.append("retrieval: context is mostly irrelevant (check chunking, query rewriting, reranker)")
    if faithfulness is not None and faithfulness < t.faithfulness:
        if context_relevance is not None and context_relevance >= t.context_relevance:
            issues.append("generation: good context but unsupported claims (hallucination; tighten prompt/verify)")
        else:
            issues.append("grounding: unsupported claims on weak context (fix retrieval first)")
    if answer_relevance is not None and answer_relevance < t.answer_relevance:
        issues.append("answering: response does not address the question (off-target or evasive)")
    return issues or ["healthy"]
```

Finally, the synthetic test-set generator samples chunks with a seeded RNG and asks for one grounded QA pair per chunk:

```python
def generate(self, chunks: Sequence[Chunk], n: int, seed: int = 7) -> list[SyntheticCase]:
    eligible = [c for c in chunks if len(c.text) >= self.min_chunk_chars]
    rng = random.Random(seed)
    sample = rng.sample(eligible, k=min(n, len(eligible)))
    cases: list[SyntheticCase] = []
    for chunk in sorted(sample, key=lambda c: c.position):
        try:
            qa = self.llm.generate(
                system=JUDGE_SYSTEM,
                prompt=synthetic_qa_prompt(SourceRef(chunk.id, chunk.section, chunk.text)),
                schema=SyntheticQA,
                max_tokens=512,
            )
        except LLMError as exc:
            logger.warning("skipping chunk %s: %s", chunk.id, exc)
            continue
        if qa.question.strip() and qa.ground_truth.strip():
            cases.append(SyntheticCase(question=qa.question, ground_truth=qa.ground_truth, source_chunk_id=chunk.id))
    return cases
```

Seeding makes the test set reproducible, which you need if you want to compare two pipeline versions on the *same* exam. Lab 3 generates the test set from structure-aware chunks and runs both the fixed-size and the structure-aware pipelines against it.
