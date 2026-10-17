# Building the Token and API Toolkit in Python

This lesson walks through the production code in `src/m01_token_mechanics/`, block by block. Every listing is copied verbatim from the package. The goal is to understand *why* each block looks the way it does, so you can reproduce the decisions under different constraints.

## Module Layout and Design Principles

```text
src/m01_token_mechanics/
├── messages.py          Pydantic v2 models of the Messages API wire format
├── corpus.py            embedded training text for the fallback tokenizer (hash-pinned)
├── tokenizers.py        Tokenizer protocol, tiktoken adapter, byte-level BPE, WordPiece
├── sampling.py          temperature / top-k / top-p / penalties / entropy simulation
├── sse.py               incremental SSE decoder + Messages stream accumulator
├── client.py            raw httpx client: /v1/messages, streaming, count_tokens, retries
├── token_calculator.py  token estimates, exact counts, Decimal cost, TTFT & tokens/sec
├── replay.py            byte-exact synthetic SSE streams + scripted clock (offline mode)
└── budget.py            TokenBudgetManager (the assignment's benchmark solution)
```

Four principles run through every file:

1. **Inject every source of non-determinism.** The HTTP transport, clock, `sleep`, RNG and tokenizer are constructor parameters. Tests swap in `httpx.MockTransport`, a `ScriptedClock` and a seeded `random.Random`, so the suite runs offline and produces identical numbers every time.
2. **Protocols at the seams.** `Tokenizer` and `ExactTokenCounter` are `typing.Protocol`s. The budget manager does not care whether counts come from tiktoken, the local BPE or a fake that counts words.
3. **Typed boundaries, plain internals.** Data entering or leaving a component is a Pydantic model (validated, serializable). Hot inner loops use plain tuples, lists and `dataclass(slots=True)`, because validation costs microseconds per object.
4. **Fail loudly and specifically.** Every failure class has its own exception (`APIStatusError`, `RetryExhaustedError`, `StreamProtocolError`, `SystemPromptOverflowError` and so on) carrying the numbers needed to debug it.

## Typed Wire Models

The request and response shapes live in `messages.py`. Content is a **discriminated union** on the `type` field, the same way the API defines it:

```python
class TextBlock(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["text"] = "text"
    text: str


class ToolUseBlock(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["tool_use"] = "tool_use"
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    input: dict[str, Any] = Field(default_factory=dict)


class ToolResultBlock(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["tool_result"] = "tool_result"
    tool_use_id: str = Field(min_length=1)
    content: str | list[TextBlock] = ""
    is_error: bool | None = None

    def text_parts(self) -> list[str]:
        if isinstance(self.content, str):
            return [self.content]
        return [block.text for block in self.content]


ContentBlock = Annotated[
    TextBlock | ToolUseBlock | ToolResultBlock,
    Field(discriminator="type"),
]


class Message(BaseModel):
    """One conversation turn as sent in the ``messages`` array."""

    model_config = ConfigDict(frozen=True)

    role: Literal["user", "assistant"]
    content: str | list[ContentBlock]

    def blocks(self) -> list[TextBlock | ToolUseBlock | ToolResultBlock]:
        """Normalize shorthand string content to a single text block."""
        if isinstance(self.content, str):
            return [TextBlock(text=self.content)]
        return list(self.content)

    def tool_use_ids(self) -> list[str]:
        return [b.id for b in self.blocks() if isinstance(b, ToolUseBlock)]

    def tool_result_ids(self) -> list[str]:
        return [b.tool_use_id for b in self.blocks() if isinstance(b, ToolResultBlock)]
```

Design decisions:

- `frozen=True` makes messages immutable. The budget manager returns slices of the caller's list. Immutability guarantees that pruning cannot mutate the caller's history, and it makes "zero-loss system prompt" provable: the same object goes in and comes out.
- `content: str | list[ContentBlock]` mirrors the API's shorthand (`"content": "hi"`). `blocks()` normalizes it for code that wants uniform handling.
- `Field(discriminator="type")` gives O(1) dispatch during validation and precise error messages ("tool_use.id: field required") instead of "no union member matched".

Responses are more permissive, because the API may add block types at any time:

```python
ResponseBlock = Annotated[
    TextBlock | ToolUseBlock | ThinkingBlock | RedactedThinkingBlock | UnknownBlock,
    Field(union_mode="left_to_right"),
]
```

`union_mode="left_to_right"` tries the known blocks first and falls through to `UnknownBlock` (with `extra="allow"`), so a new block type in a future response does not crash parsing. `MessageResponse.text` concatenates only `TextBlock`s, which applies the contract rule *check `block.type` before reading `.text`* in one place.

## The Tokenizer Layer: tiktoken with a Self-Trained BPE Fallback

Production code calls `get_tokenizer()`. It prefers tiktoken. If the encoding file cannot be fetched (air-gapped CI, a corporate proxy blocking the CDN), it falls back to a byte-level BPE trained locally on an embedded corpus:

```python
@lru_cache(maxsize=4)
def _trained_fallback(vocab_size: int) -> ByteLevelBPE:
    return ByteLevelBPE.train(TRAINING_CORPUS, vocab_size=vocab_size, name=f"bpe-local-{vocab_size}")


#: Size of the fallback vocabulary: 256 bytes + up to 768 learned merges.
FALLBACK_VOCAB_SIZE = 1024


def get_tokenizer(
    backend: TokenizerBackend = "auto",
    encoding_name: str = "o200k_base",
) -> Tokenizer:
    """Return a tokenizer, preferring tiktoken and falling back to local BPE.

    ``backend="auto"`` honours the ``M01_TOKENIZER`` environment variable
    (``tiktoken`` or ``bpe``) so CI can pin the deterministic fallback.
    ``backend="tiktoken"`` raises :class:`TokenizerError` instead of falling back.
    """
    if backend == "auto":
        override = os.environ.get(BACKEND_ENV_VAR, "").strip().lower()
        if override in ("tiktoken", "bpe"):
            backend = override  # type: ignore[assignment]
    if backend == "bpe":
        return _trained_fallback(FALLBACK_VOCAB_SIZE)
    if backend == "tiktoken":
        return _cached_tiktoken(encoding_name)
    try:
        return _cached_tiktoken(encoding_name)
    except TokenizerError as exc:
        logger.warning("tiktoken unavailable (%s); using local byte-level BPE estimate", exc)
        return _trained_fallback(FALLBACK_VOCAB_SIZE)
```

Why it is built this way:

- **Graceful degradation with a log line, not silence.** The fallback logs a `WARNING`, because estimates from a 717-token vocabulary are coarser (pessimistic: they overcount) and operators should know which mode they are in.
- **`backend="tiktoken"` never falls back.** Callers that *require* a specific encoding get an exception instead of silently different numbers.
- **`M01_TOKENIZER` environment override.** CI pins `bpe` so token counts in tests never depend on network state.
- **`lru_cache` on the trained model.** Training runs once per process, in about 80 ms.

The pre-tokenizer is a GPT-2-style regex written for the stdlib `re` module:

```python
PRETOKENIZE_PATTERN = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d{1,3}| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""
)
```

`[^\W\d_]` is the stdlib idiom for "a Unicode letter" (word characters minus digits and underscore). The final two whitespace branches implement the "glue the last space to the next word" rule. The alternation is exhaustive, which the test suite checks with the lossless property `"".join(pretokenize(t)) == t` on emoji, combining accents, control characters and RTL text.

Training uses the **word-frequency formulation** with an incremental pair index. That is the difference between a 10-second toy and an 80 ms build:

```python
    @classmethod
    def train(cls, corpus: str, vocab_size: int, name: str = "bpe-local") -> ByteLevelBPE:
        """Learn ``vocab_size - 256`` merges from ``corpus``.

        Uses the classic word-frequency formulation: count each distinct
        pre-token once with its frequency, then keep an incremental pair-count
        table and a pair -> words index so each merge only touches the words that
        actually contain the winning pair.
        """
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256 (the byte alphabet)")
        word_freq = Counter(pretokenize(corpus))
        words: list[list[int]] = [list(w.encode("utf-8")) for w in word_freq]
        freqs: list[int] = list(word_freq.values())

        pair_counts: Counter[tuple[int, int]] = Counter()
        where: defaultdict[tuple[int, int], set[int]] = defaultdict(set)
        for idx, ids in enumerate(words):
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] += freqs[idx]
                where[pair].add(idx)

        merges: dict[tuple[int, int], int] = {}
        for new_id in range(256, vocab_size):
            if not pair_counts:
                break
            # Highest count wins; ties broken by the smallest pair so training is
            # fully deterministic regardless of dict ordering.
            best, best_count = max(
                pair_counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1])
            )
            if best_count < 2:
                break
            merges[best] = new_id
            for idx in list(where.pop(best, ())):
                old = words[idx]
                new = _merge_pair(old, best, new_id)
                if new == old:
                    continue
                f = freqs[idx]
                for pair in zip(old, old[1:]):
                    pair_counts[pair] -= f
                    if pair_counts[pair] <= 0:
                        del pair_counts[pair]
                for pair in zip(new, new[1:]):
                    pair_counts[pair] += f
                    where[pair].add(idx)
                words[idx] = new
            pair_counts.pop(best, None)
        logger.debug("trained %s with %d merges", name, len(merges))
        return cls(merges, name=name)
```

Key decisions:

- Each distinct pre-token is counted **once, with its frequency**. Natural text is Zipfian, so this collapses the corpus by orders of magnitude.
- `where[pair]` maps each pair to the words that contain it, so a merge touches only those words. A naive implementation rescans every word on every merge: O(merges × corpus).
- **Deterministic tie-breaking** `(count, -a, -b)`. Without it, two runs could learn different merges whenever counts tie, and every token count downstream would be irreproducible.
- Training stops early when the best pair occurs fewer than twice. Merging singletons only memorizes the corpus.

Encoding replays merges by **rank** (lowest id first), exactly as tiktoken does, with a per-piece memo:

```python
    def _encode_piece(self, piece: str) -> tuple[int, ...]:
        cached = self._piece_cache.get(piece)
        if cached is not None:
            return cached
        ids = list(piece.encode("utf-8"))
        merges = self.merges
        while len(ids) >= 2:
            # Find the adjacent pair with the lowest merge rank (= earliest learned).
            best_rank: int | None = None
            best_pair: tuple[int, int] | None = None
            for pair in zip(ids, ids[1:]):
                rank = merges.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_pair = rank, pair
            if best_pair is None or best_rank is None:
                break
            ids = _merge_pair(ids, best_pair, best_rank)
        result = tuple(ids)
        if len(self._piece_cache) < self._piece_cache_limit:
            self._piece_cache[piece] = result
        return result

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in pretokenize(text):
            out.extend(self._encode_piece(piece))
        return out

    def count(self, text: str) -> int:
        return sum(len(self._encode_piece(piece)) for piece in pretokenize(text))

    def token_bytes(self, token_id: int) -> bytes:
        try:
            return self.vocab[token_id]
        except KeyError as exc:
            raise TokenizerError(f"unknown token id {token_id}") from exc

    def decode(self, ids: Sequence[int]) -> str:
        # Individual tokens may hold partial UTF-8 sequences (e.g. 1 of an emoji's
        # 4 bytes); only the concatenation is guaranteed to be valid.
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors="replace")
```

`count()` sums piece lengths without building the full id list, and the piece cache makes repeated counting of chat history nearly free. `decode()` joins *bytes* before decoding UTF-8, because individual tokens may hold partial characters (an emoji split across 4 tokens).

## Simulating Decoding: Entropy and Nucleus Size

`claude-opus-5-5` rejects sampling parameters, so the math is demonstrated on a local logits vector. The softmax is numerically stable and treats `T = 0` as greedy:

```python
def softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Numerically stable softmax of ``logits / temperature``.

    Subtracting the max logit before exponentiating prevents overflow
    (``exp(1000)`` is ``inf``) without changing the result, because softmax is
    invariant to adding a constant to every logit. ``temperature == 0`` returns
    the greedy one-hot distribution (ties go to the lowest index).
    """
    if not logits:
        raise ValueError("logits must not be empty")
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if temperature == 0:
        best = max(range(len(logits)), key=lambda i: (logits[i], -i))
        return [1.0 if i == best else 0.0 for i in range(len(logits))]
    scaled = [x / temperature for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) if x != -math.inf else 0.0 for x in scaled]
    total = math.fsum(exps)
    return [e / total for e in exps]
```

Subtracting `max(scaled)` is the standard overflow guard (`exp(1000)` is `inf`), and it is mathematically free because softmax is shift-invariant. Ties at `T = 0` resolve to the lowest index, so greedy decoding is deterministic.

Nucleus size, top-p filtering and entropy:

```python
def nucleus_size(probs: Sequence[float], top_p: float) -> int:
    """Smallest number of top tokens whose cumulative probability reaches ``top_p``."""
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    cumulative = 0.0
    ordered = sorted(probs, reverse=True)
    for n, p in enumerate(ordered, start=1):
        cumulative += p
        # Small epsilon so top_p=1.0 is not defeated by float rounding.
        if cumulative >= top_p - 1e-12:
            return n
    return len(ordered)


def top_p_filter(probs: Sequence[float], top_p: float) -> list[float]:
    """Nucleus sampling: keep the smallest top set with mass >= ``top_p``, renormalize."""
    if top_p >= 1.0:
        return list(probs)
    n = nucleus_size(probs, top_p)
    keep = set(sorted(range(len(probs)), key=lambda i: (-probs[i], i))[:n])
    return _renormalize([p if i in keep else 0.0 for i, p in enumerate(probs)])


def shannon_entropy(probs: Sequence[float]) -> float:
    """H(p) = -sum p_i log2 p_i, in bits. Zero-probability terms contribute 0."""
    h = -math.fsum(p * math.log2(p) for p in probs if p > 0)
    return h if h > 0.0 else 0.0  # normalizes -0.0 for one-hot distributions


def perplexity(probs: Sequence[float]) -> float:
    """2**H: the 'effective number of equally likely choices'."""
    return 2.0 ** shannon_entropy(probs)
```

- `nucleus_size` sorts descending and stops at the first prefix whose mass reaches `p`. The `1e-12` epsilon stops `top_p = 1.0` from being defeated by float rounding (the probabilities can sum to 0.9999999999).
- `shannon_entropy` skips zero-probability terms (`0 · log 0 = 0` by convention) and normalizes `-0.0` to `0.0`, so printed tables never show `-0.000`.
- `math.fsum` gives exactly-rounded sums. On a 200K-entry vocabulary, naive summation drifts enough to break the `top_p = 1.0` edge case.

The full pipeline puts the stages in the order servers use:

```python
def decode_distribution(
    logits: Sequence[float],
    config: DecodingConfig,
    counts: Mapping[int, int] | None = None,
) -> DistributionStats:
    """Run the full decoding pipeline and describe the resulting distribution."""
    adjusted = apply_penalties(
        logits, counts or {}, config.frequency_penalty, config.presence_penalty
    )
    probs = softmax(adjusted, config.temperature)
    probs = top_k_filter(probs, config.top_k)
    probs = top_p_filter(probs, config.top_p)
    top = max(range(len(probs)), key=lambda i: (probs[i], -i))
    return DistributionStats(
        probs=probs,
        entropy_bits=shannon_entropy(probs),
        perplexity=perplexity(probs),
        support_size=sum(1 for p in probs if p > 0),
        top_token=top,
        top_prob=probs[top],
    )
```

Lab 2 calls `sweep()` over a temperature × top_p grid. Its key output: at a fixed `top_p = 0.9`, raising `T` from 0.7 to 2.0 grows the nucleus from 1 to 6 tokens and raises the post-cut entropy from 0 to 2.04 bits. The two knobs interact, which is a good reason to tune only one of them.

## Incremental SSE Parsing and Stream Accumulation

The SSE layer is split in two: a format parser that knows nothing about Anthropic, and an accumulator that knows the event grammar.

```python
class SSEDecoder:
    """Incremental SSE parser per the WHATWG HTML spec, section 9.2.6."""

    def __init__(self) -> None:
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="strict")
        self._buffer = ""
        self._event = ""
        self._data: list[str] = []
        self._id: str | None = None
        self._retry: int | None = None

    def feed(self, chunk: bytes) -> Iterator[ServerSentEvent]:
        """Consume a chunk; yield every event completed by it."""
        self._buffer += self._utf8.decode(chunk)
        while True:
            line, sep, rest = self._split_line(self._buffer)
            if not sep:
                return
            self._buffer = rest
            event = self._process_line(line)
            if event is not None:
                yield event

    def flush(self) -> Iterator[ServerSentEvent]:
        """Call at end of stream: dispatch a final event lacking its blank line."""
        self._buffer += self._utf8.decode(b"", final=True)
        if self._buffer:
            event = self._process_line(self._buffer)
            self._buffer = ""
            if event is not None:
                yield event
        event = self._process_line("")
        if event is not None:
            yield event

    @staticmethod
    def _split_line(buffer: str) -> tuple[str, str, str]:
        # Lines may end in \r\n, \n or \r. A trailing lone \r could be the first
        # half of \r\n split across chunks, so wait for more data in that case.
        for i, ch in enumerate(buffer):
            if ch == "\n":
                return buffer[:i], "\n", buffer[i + 1 :]
            if ch == "\r":
                if i + 1 == len(buffer):
                    return buffer, "", ""
                if buffer[i + 1] == "\n":
                    return buffer[:i], "\r\n", buffer[i + 2 :]
                return buffer[:i], "\r", buffer[i + 1 :]
        return buffer, "", ""

    def _process_line(self, line: str) -> ServerSentEvent | None:
        if line == "":
            if not self._data and not self._event:
                return None
            event = ServerSentEvent(
                event=self._event or "message",
                data="\n".join(self._data),
                id=self._id,
                retry=self._retry,
            )
            self._event, self._data = "", []
            return event
        if line.startswith(":"):
            return None  # comment / keep-alive
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            self._event = value
        elif field == "data":
            self._data.append(value)
        elif field == "id":
            self._id = value
        elif field == "retry" and value.isdigit():
            self._retry = int(value)
        return None
```

Why each detail matters:

- **`codecs.getincrementaldecoder("utf-8")`** holds the first bytes of a multi-byte character until the rest arrives. Calling `chunk.decode()` per chunk raises `UnicodeDecodeError` (or, with `errors="replace"`, corrupts text) whenever a TCP read splits an emoji.
- **A lone trailing `\r` waits for more data.** It might be the first half of `\r\n` split across two reads. Treating it as a line end would produce a spurious blank line, which would dispatch an empty event.
- **Comments (`:`) are dropped.** Proxies and servers send them as keep-alives.
- **`flush()`** dispatches a final event that has no trailing blank line, which happens when a connection closes abruptly.
- The test suite feeds the same stream in chunks of 1, 2, 3, 7, 64 and 10,000 bytes and asserts identical events.

The accumulator folds events into a final `MessageResponse`:

```python
    def apply(self, event: ServerSentEvent) -> str | None:
        """Apply one event. Returns newly streamed *visible* text, if any."""
        name = event.event
        if name == "ping":
            return None
        payload = event.json_data()
        kind = payload.get("type", name)
        if kind == "error" or name == "error":
            err = payload.get("error", {})
            raise StreamError(str(err.get("type", "unknown_error")), str(err.get("message", "")))
        if kind == "message_start":
            self._message = dict(payload["message"])
            self._usage = Usage.model_validate(self._message.get("usage") or {})
            return None
        if self._message is None:
            raise StreamProtocolError(f"{kind!r} received before message_start")
        if kind == "content_block_start":
            self._blocks[int(payload["index"])] = _BlockState(block=dict(payload["content_block"]))
            return None
        if kind == "content_block_delta":
            return self._apply_delta(int(payload["index"]), payload["delta"])
        if kind == "content_block_stop":
            self._finish_block(int(payload["index"]))
            return None
        if kind == "message_delta":
            delta = payload.get("delta", {})
            self.stop_reason = delta.get("stop_reason", self.stop_reason)
            self.stop_sequence = delta.get("stop_sequence", self.stop_sequence)
            # usage in message_delta is cumulative, so overwrite rather than add.
            merged = self._usage.model_dump() | (payload.get("usage") or {})
            self._usage = Usage.model_validate(merged)
            return None
        if kind == "message_stop":
            self.done = True
            return None
        logger.debug("ignoring unknown stream event type %r", kind)
        return None
```

- It returns **only visible text**, so the caller's `on_text` callback never prints thinking or tool JSON.
- `error` events raise `StreamError` even though HTTP said 200.
- `message_delta.usage` is **cumulative**, so it is merged by overwrite, never added.
- Unknown event types are logged at `DEBUG` and ignored: forward compatibility is part of the API contract.
- `result()` refuses to produce a message if `message_stop` never arrived. A truncated stream is an error, not a short answer.

## The Raw httpx Client: Timeouts, Retries and Streaming

The request model encodes API rules as validation, so bad requests fail before any network I/O:

```python
class MessagesRequest(BaseModel):
    """Body of ``POST /v1/messages`` (and, minus ``max_tokens``, of count_tokens)."""

    model: str = DEFAULT_MODEL
    max_tokens: int = Field(default=1024, ge=1, le=128_000)
    messages: list[Message] = Field(min_length=1)
    system: str | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: dict[str, Any] | None = None
    thinking: dict[str, Any] | None = None
    output_config: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    stop_sequences: list[str] | None = None
    sampling: SamplingParams | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def _reject_unsupported_sampling(self) -> MessagesRequest:
        if self.sampling is not None and self.model in MODELS_WITHOUT_SAMPLING_PARAMS:
            # Fail fast locally instead of burning a round-trip on a guaranteed 400.
            raise ValueError(
                f"{self.model} rejects temperature/top_p/top_k; steer behaviour with "
                "the prompt and output_config.effort instead"
            )
        return self

    def to_payload(self, *, stream: bool = False, for_count: bool = False) -> dict[str, Any]:
        body = self.model_dump(mode="json", exclude_none=True)
        if self.sampling is not None:
            body.update(self.sampling.model_dump(exclude_none=True))
        if for_count:
            # count_tokens accepts the same shape minus generation-only fields.
            for key in ("max_tokens", "metadata", "stop_sequences", "temperature", "top_p", "top_k"):
                body.pop(key, None)
        elif stream:
            body["stream"] = True
        return body
```

`sampling` is `exclude=True`, so it never serializes under its own name. It is merged into the body only for models that accept it, and the validator rejects it outright for `claude-opus-5-5`. `to_payload(for_count=True)` strips generation-only fields, because `count_tokens` takes the same shape minus `max_tokens`.

Backoff policy:

```python
class RetryPolicy(BaseModel):
    """Exponential backoff with full jitter, honouring ``retry-after``."""

    model_config = ConfigDict(frozen=True)

    max_retries: int = Field(default=4, ge=0, le=10)
    base_delay_s: float = Field(default=0.5, gt=0)
    max_delay_s: float = Field(default=20.0, gt=0)
    retry_statuses: frozenset[int] = frozenset({408, 409, 429, 500, 502, 503, 504, 529})

    def delay(self, attempt: int, retry_after: float | None, rng: random.Random) -> float:
        """Seconds to wait before retry number ``attempt`` (0-based)."""
        if retry_after is not None:
            return min(max(retry_after, 0.0), self.max_delay_s)
        ceiling = min(self.max_delay_s, self.base_delay_s * (2 ** attempt))
        return rng.uniform(0.0, ceiling)
```

**Full jitter** (`uniform(0, min(cap, base·2^n))`, from the AWS Architecture Blog analysis) spreads retries from many clients so they do not reconverge on the same instant, which plain exponential backoff does. A server-supplied `retry-after` always wins (it knows when the rate-limit window resets) but is still capped, so a misbehaving header cannot stall a worker for an hour. 529 (`overloaded_error`) and 408/409 are retryable; 400/401/403/404 never are.

Client construction pins the protocol headers and phase timeouts:

```python
class AnthropicHTTPClient(AbstractContextManager["AnthropicHTTPClient"]):
    """Synchronous raw-HTTP client for the Messages and count_tokens endpoints."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout: httpx.Timeout | None = None,
        retry: RetryPolicy | None = None,
        transport: httpx.BaseTransport | None = None,
        clock: Clock = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ConfigurationError("ANTHROPIC_API_KEY is not set")
        self._retry = retry or RetryPolicy()
        self._clock = clock
        self._sleep = sleep
        self._rng = rng or random.Random()
        # Separate phase timeouts: connecting should fail fast, but a long
        # generation legitimately waits between SSE chunks while the model thinks.
        self._http = httpx.Client(
            base_url=base_url,
            timeout=timeout or httpx.Timeout(connect=5.0, read=120.0, write=10.0, pool=5.0),
            transport=transport,
            headers={
                "x-api-key": key,
                "anthropic-version": API_VERSION,
                "content-type": "application/json",
                "accept": "application/json",
            },
        )
```

A 5-second *connect* timeout fails fast on network problems. A 120-second *read* timeout is the maximum silence allowed **between chunks**, not the total duration, because a thinking model can pause between SSE events. The API key comes only from the argument or `ANTHROPIC_API_KEY` and is never logged.

The retry core is shared by all endpoints:

```python
    # -- retry core
    def _with_retries(self, op_name: str, attempt_fn: Callable[[], Any]) -> tuple[Any, int]:
        last_error: Exception | None = None
        total = self._retry.max_retries + 1
        for attempt in range(total):
            retry_after: float | None = None
            try:
                return attempt_fn(), attempt + 1
            except APIStatusError as exc:
                if exc.status_code not in self._retry.retry_statuses:
                    raise
                last_error = exc
                retry_after = exc.retry_after
            except httpx.TimeoutException as exc:
                last_error = TransportError(f"timeout during {op_name}: {exc!r}")
            except httpx.TransportError as exc:
                last_error = TransportError(f"transport failure during {op_name}: {exc!r}")
            if attempt + 1 < total:
                wait = self._retry.delay(attempt, retry_after, self._rng)
                logger.warning("%s attempt %d/%d failed (%s); retrying in %.2fs",
                               op_name, attempt + 1, total, last_error, wait)
                self._sleep(wait)
        assert last_error is not None
        raise RetryExhaustedError(total, last_error)
```

Only three failure families are retried: retryable statuses, timeouts and transport errors. Everything else propagates on the first attempt. The final exception keeps `last_error`, so the root cause survives in logs.

Streaming, and the rule that makes streaming retries safe:

```python
    def iter_events(self, request: MessagesRequest) -> Iterator[ServerSentEvent]:
        """Low-level: yield raw SSE events of one streamed request (no retries)."""
        with self._http.stream("POST", "/v1/messages", json=request.to_payload(stream=True),
                               headers={"accept": "text/event-stream"}) as response:
            if not response.is_success:
                self._raise_for_status(response, response.read())
            decoder = SSEDecoder()
            for chunk in response.iter_bytes():
                yield from decoder.feed(chunk)
            yield from decoder.flush()

    def stream_message(
        self,
        request: MessagesRequest,
        on_text: Callable[[str], None] | None = None,
    ) -> StreamResult:
        """Stream a generation, firing ``on_text`` per text delta, and time it.

        Retries cover only failures *before the first event* (connect errors,
        429/5xx status). Once tokens have been delivered to ``on_text`` a blind
        retry would duplicate output on screen, so mid-stream failures propagate.
        """
        def attempt() -> StreamResult:
            marks = TimingMarks(request_start=self._clock())
            acc = MessageAccumulator()
            count = 0
            try:
                for event in self.iter_events(request):
                    count += 1
                    now = self._clock()
                    if marks.first_byte is None:
                        marks.first_byte = now
                    text = acc.apply(event)
                    if event.event == "content_block_delta" and marks.first_token is None:
                        marks.first_token = now
                    if text and marks.first_text is None:
                        marks.first_text = now
                    if text and on_text is not None:
                        on_text(text)
            except httpx.HTTPError as exc:
                if count == 0:
                    raise  # nothing delivered yet: safe for _with_retries to retry
                # Our own TransportError is not retried by _with_retries.
                raise TransportError(f"stream broke after {count} events: {exc!r}") from exc
            marks.end = self._clock()
            return StreamResult(message=acc.result(), timing=marks, attempts=0, event_count=count)

        result, attempts = self._with_retries("stream_message", attempt)
        return result.model_copy(update={"attempts": attempts})
```

Timing marks are captured at three points: first byte (network plus queueing), first content delta (TTFT, including thinking) and first *visible* text (what the user perceives). If the transport breaks **after** events have been processed, the error is re-raised as this module's own `TransportError`, which `_with_retries` does not catch. A broken stream is surfaced instead of being silently replayed into duplicated output.

## The Token Calculator: Counts, Cost and Latency

Money is computed in `Decimal` and quantized to micro-dollars:

```python
def _usd(tokens: int, per_mtok: Decimal, multiplier: Decimal = Decimal(1)) -> Decimal:
    return (Decimal(tokens) * per_mtok * multiplier / _MILLION).quantize(_USD_QUANTUM, ROUND_HALF_UP)


def compute_cost(usage: Usage, pricing: ModelPricing) -> CostBreakdown:
    """Exact USD cost of one response's ``usage`` block.

    ``input_tokens`` from the API already *excludes* cache reads and writes,
    so the three input buckets are disjoint and simply add up.
    """
    input_usd = _usd(usage.input_tokens, pricing.input_usd_per_mtok)
    output_usd = _usd(usage.output_tokens, pricing.output_usd_per_mtok)
    write_usd = _usd(usage.cache_creation_input_tokens or 0, pricing.input_usd_per_mtok,
                     pricing.cache_write_multiplier)
    read_usd = _usd(usage.cache_read_input_tokens or 0, pricing.input_usd_per_mtok,
                    pricing.cache_read_multiplier)
    return CostBreakdown(
        input_usd=input_usd,
        output_usd=output_usd,
        cache_write_usd=write_usd,
        cache_read_usd=read_usd,
        total_usd=input_usd + output_usd + write_usd + read_usd,
    )


def compute_latency(marks: TimingMarks, output_tokens: int) -> LatencyMetrics:
    """Derive latency metrics from timestamps; raises if the request never finished."""
    if marks.end is None:
        raise ValueError("timing marks have no end timestamp")
    total = marks.end - marks.request_start
    if total < 0:
        raise ValueError("end precedes request_start; use a monotonic clock")
    ttft = None if marks.first_token is None else marks.first_token - marks.request_start
    ttfx = None if marks.first_text is None else marks.first_text - marks.request_start
    decode = None if marks.first_token is None else marks.end - marks.first_token
    # The first token arrives at TTFT; the remaining (n - 1) tokens are produced
    # during the decode window. Using n would overstate speed for short outputs.
    rate = None
    if decode is not None and decode > 0 and output_tokens > 1:
        rate = (output_tokens - 1) / decode
    e2e = output_tokens / total if total > 0 else 0.0
    return LatencyMetrics(
        ttft_s=ttft,
        time_to_first_text_s=ttfx,
        total_s=total,
        decode_s=decode,
        output_tokens_per_s=rate,
        end_to_end_tokens_per_s=e2e,
    )
```

- `Decimal("4") * 1234 / 1_000_000 = 0.004936` exactly. With floats, aggregating millions of requests drifts by visible cents, and finance will notice.
- The three input buckets (`input_tokens`, cache writes, cache reads) are **disjoint** in the API's usage block, so they add up without double counting.
- **Decode rate uses `n − 1` tokens.** The first token arrives at TTFT, so only the remaining `n − 1` are produced in the decode window. Using `n` inflates speed on short outputs.
- `end_to_end_tokens_per_s` is reported separately, because it is the number users feel on long prompts.

Exact versus estimated counting:

```python
    def message_tokens(self, message: Message) -> int:
        total = self.per_message_overhead
        for block in message.blocks():
            if isinstance(block, TextBlock):
                total += self.count_text(block.text)
            elif isinstance(block, ToolUseBlock):
                total += self.count_text(block.name) + self.count_text(canonical_json(block.input))
            elif isinstance(block, ToolResultBlock):
                total += sum(self.count_text(t) for t in block.text_parts())
        return total

    def estimate_request(self, request: MessagesRequest) -> int:
        raw = self.request_overhead
        if request.system:
            raw += self.count_text(request.system)
        if request.tools:
            raw += self.count_text(canonical_json(request.tools))
        raw += sum(self.message_tokens(m) for m in request.messages)
        return math.ceil(raw * self.estimate_multiplier)

    def count_request(self, request: MessagesRequest) -> TokenCount:
        """Exact count when possible; degrade to an estimate on any counter failure."""
        if self.exact_counter is not None:
            try:
                return TokenCount(tokens=self.exact_counter.count_tokens(request),
                                  method="exact", backend="count_tokens")
            except Exception as exc:  # the estimate is always a usable answer
                logger.warning("count_tokens failed (%s); falling back to local estimate", exc)
        return TokenCount(tokens=self.estimate_request(request), method="estimate",
                          backend=self.tokenizer.name)
```

`count_request` prefers the `count_tokens` endpoint and **degrades to an estimate on any failure**. A pre-flight check should never take down the request path. The returned `TokenCount.method` (`"exact"` or `"estimate"`) travels with the number, so dashboards can tell the two apart. Tool inputs are serialized with `canonical_json` (sorted keys, compact separators), so `{"b":1,"a":2}` and `{"a":2,"b":1}` cost the same and pruning decisions are stable.

## Naive vs Production: What Each Layer Buys You

| Concern | Naive version | This module | Failure prevented |
|---|---|---|---|
| Token counting | `len(text) // 4` | tiktoken → local BPE fallback, `count_tokens` when exact matters | CJK/emoji overflows; CI breaking without network |
| SSE parsing | `for line in resp.text.split("\n")` | incremental bytes → UTF-8 → line state machine | Split emoji, `\r\n` across chunks, buffering the whole stream |
| Retries | `time.sleep(2 ** n)` on any exception | status allow-list, full jitter, `retry-after`, capped | Retry storms; retrying 400s; hour-long sleeps |
| Streaming retries | retry the whole call | retry only before the first event | Duplicate text on the user's screen |
| Timeouts | `timeout=60` | per-phase connect/read/write/pool | Hanging forever on connect; killing long generations |
| Cost | floats | `Decimal`, quantized, cache buckets | Invoice drift; misattributed cache spend |
| Latency | total time / tokens | TTFT, first visible text, decode rate (n − 1), end-to-end | Misdiagnosing prefill problems as decode problems |
| Sampling params | send them and see | validator rejects for `claude-opus-5-5` | Guaranteed 400s in production |

Run the offline end-to-end demonstration of all these layers with:

```bash
cd modules/m01_token_mechanics
python labs/stream_and_cost.py          # offline replay, deterministic clock
python labs/stream_and_cost.py --live   # real API, needs ANTHROPIC_API_KEY
```
