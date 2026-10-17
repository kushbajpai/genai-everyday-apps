# Anatomy of Foundation Models: Tokens, Decoding and the API Wire

Every call you make to a large language model is a pipeline: text becomes integers, the model scores every possible next integer, a decoder picks one, the result goes back into the model, and an HTTP stream carries the output to you. You can ship a demo without knowing any of this. You cannot ship a reliable system without it. Cost, latency, context overflows, garbled emoji, a 400 on a sampling parameter, a stream that dies halfway: each of these comes from one specific stage of that pipeline.

This lesson goes through the pipeline in order: tokenization algorithms, the autoregressive loop, context-window arithmetic, the math of decoding parameters, why frontier APIs are removing those parameters, and what the HTTP/SSE exchange looks like on the wire. The rest of the module turns each part into production code.

## Why Tokens Are the Unit of Everything

A transformer does not see characters, words or bytes. It sees a sequence of **token ids**, integers in `[0, V)` where `V` is the vocabulary size (about 50K for GPT-2, about 100K for `cl100k_base`, about 200K for `o200k_base`; Anthropic does not publish Claude's tokenizer). Each id indexes a row of an embedding matrix `E ∈ R^{V×d}`. The model's final layer produces a vector of `V` **logits**, one unnormalized score for every possible next token.

The token is therefore the unit of every resource you pay for:

| Resource | Why it scales with tokens |
|---|---|
| **Money** | Providers bill per input and output token. For `claude-opus-5-5`: $4 per 1M input tokens, $20 per 1M output tokens. |
| **Latency** | Output is produced one token per forward pass, so a 2,000-token answer takes at least 2,000 sequential steps. |
| **Memory** | The KV cache grows linearly with sequence length; attention compute over the prompt grows quadratically in naive implementations. |
| **Capacity** | The context window (1M tokens for `claude-opus-5-5`, with up to 128K output) is a hard cap on input plus output. |

The practical consequence for an engineer: **characters are a bad proxy for cost.** English prose averages roughly 4 characters per token on modern tokenizers. Source code is denser in tokens (indentation, symbols, identifiers). CJK text and emoji can cost one token per *byte* on a tokenizer that saw little of them in training, which is 3 to 4 tokens per visible character. Lab 1 measures this directly. If you budget by `len(text) / 4`, you will overflow on exactly the inputs your international users send.

A second consequence: **exact counts come from the provider.** Since Claude's tokenizer is not public, the only exact count is `POST /v1/messages/count_tokens`. Local tokenizers (tiktoken, or the BPE you build in this module) give *estimates*. The production pattern is to estimate locally on the hot path, calibrate against the endpoint offline, and keep a safety margin for the difference.

## Byte-Pair Encoding: The Algorithm and Its Math

Byte-Pair Encoding started as a 1994 compression algorithm. Sennrich et al. adapted it for neural machine translation in 2016, and GPT-2 made the **byte-level** variant the default for decoder LLMs. It is a greedy compression procedure.

**Training.** Start with a base alphabet. Byte-level BPE uses the 256 byte values, so *any* string is representable and there is no unknown token. Then repeat:

1. Pre-tokenize the corpus into "words" with a regex (merges never cross these boundaries).
2. Count every adjacent symbol pair across all words, weighted by word frequency.
3. Pick the most frequent pair `(a, b)`, create a new symbol `ab` with the next id, and record the merge with its **rank** (the order it was learned).
4. Replace every occurrence of `(a, b)` with `ab`. Repeat until the vocabulary reaches the target size `V`.

Formally, with word frequencies `f(w)` and current segmentations `s(w) = (x_1, …, x_n)`, each step chooses

```text
(a*, b*) = argmax_{(a,b)}  Σ_w  f(w) · #{ i : s(w)_i = a, s(w)_{i+1} = b }
```

Each merge greedily cuts the total corpus length in symbols by the pair's count, so BPE is a greedy approximation to "shortest encoding of the training corpus with V symbols".

**Encoding** a new string does *not* re-run frequency counting. It replays the learned merges by rank: inside each pre-token, find the adjacent pair with the lowest merge rank, merge it, and repeat until no learned pair remains. Rank order matters. Applying merges in a different order can produce a different segmentation than the one the model was trained on, and that segmentation is out-of-distribution input.

```text
pre-token " tokens"  (bytes: 20 74 6f 6b 65 6e 73)
 rank 12: (t,o)  ->  " " "to" "k" "e" "n" "s"
 rank 40: (e,n)  ->  " " "to" "k" "en" "s"
 rank 77: (to,k) ->  " " "tok" "en" "s"
 ...                  " tokens"   (1 token when the corpus saw it often)
```

**The pre-tokenizer is half the algorithm.** GPT-2's regex splits contractions, letter runs with an optional leading space, digit runs, punctuation runs and whitespace. Three of its design choices show up in your bills:

- **Leading space is part of the word.** `" tokens"` and `"tokens"` are different tokens. This is why a trailing space at the end of a prompt (`"Answer: "`) costs an extra token and can shift what the model predicts next: the space that normally starts the next word has already been consumed.
- **Digits are chunked.** `cl100k`/`o200k` split numbers into groups of at most 3 digits, so `1234567` becomes `123|456|7`. Numbers are never single semantic units, which is one reason arithmetic on long numbers is fragile.
- **Whitespace runs are kept together** except for the last space, which attaches to the following word. Four-space indentation is cheap; mixed tabs and spaces are not.

Because the base alphabet is bytes, a token can hold an **incomplete UTF-8 sequence**. The rocket emoji is 4 bytes (`f0 9f 9a 80`). On a tokenizer that never merged them, it is 4 tokens, and none of them decodes to valid text alone. Streaming clients that decode token by token, rather than buffering bytes, print replacement characters (`�`). The SSE decoder you build uses an incremental UTF-8 decoder for exactly this reason.

## WordPiece and SentencePiece: Contrasting Designs

**WordPiece** (Schuster & Nakajima 2012; popularized by BERT with a 30,522-token vocabulary) differs from BPE in two places:

1. **Merge criterion.** Instead of raw pair frequency, it merges the pair that most increases training-data likelihood under a unigram model. In practice that is the score `count(ab) / (count(a) · count(b))`, which favors pairs whose parts rarely appear apart over pairs that are merely common.
2. **Inference.** Encoding is **greedy longest-match-first** over a vocabulary of word-initial pieces and `##`-prefixed continuation pieces. It does not replay merges by rank. If any position in a word cannot be matched, the **whole word** becomes `[UNK]`.

```text
WordPiece:  "unbelievable" -> un | ##believ | ##able
            "café"         -> [UNK]        (no piece for "é" in the vocab)
Byte BPE:   "café"         -> c | a | f | <c3> | <a9>   (never unknown)
```

That `[UNK]` behavior is acceptable for a classifier like BERT, which only needs a representation. It is unacceptable for a generator, which must be able to *emit* any string, including code, URLs and names it has never seen.

**SentencePiece** (Kudo & Richardson 2018) is a framework more than an algorithm. Its contributions:

- **No pre-tokenizer assumption.** It treats input as a raw Unicode stream and encodes whitespace as the visible meta-symbol `▁` (U+2581), so `"Hello world"` becomes `▁Hello ▁world`. Detokenization is lossless and language-agnostic, which matters for Japanese, Chinese and Thai, where spaces do not delimit words.
- **Two model types:** BPE, or the **Unigram language model** (Kudo 2018). Unigram starts from a large candidate vocabulary and *prunes* the pieces whose removal least reduces corpus likelihood, using EM to fit piece probabilities. At inference it picks the most likely segmentation with Viterbi, and it can *sample* segmentations for training regularization.
- **Byte fallback.** Characters outside the vocabulary decompose to `<0xNN>` byte tokens instead of `<unk>`.

| Property | Byte-level BPE (GPT, tiktoken) | WordPiece (BERT) | SentencePiece Unigram (T5, many multilingual models) |
|---|---|---|---|
| Base units | 256 bytes | characters | Unicode characters (+ optional byte fallback) |
| Training | bottom-up greedy merges by frequency | bottom-up merges by likelihood gain | top-down pruning by likelihood loss (EM) |
| Inference | replay merges by rank | greedy longest match | Viterbi best segmentation |
| Unknown tokens | impossible | `[UNK]` per word | `<unk>`, or bytes with fallback |
| Whitespace | leading space glued to word | discarded by pre-split | `▁` meta-symbol, lossless |

For an AI engineer, the takeaway is not which algorithm is best. Every tokenizer has a training-distribution bias, and that bias decides your cost per language, your effective context length per language, and which strings are "weird" to the model.

## The Autoregressive Generation Loop

A decoder-only transformer models `P(x_t | x_{<t})`. Generation is a loop:

```text
            ┌───────────────────────────────────────────────────────────┐
            │                                                           │
 prompt ──► tokenize ──► [x_1 … x_n] ──► transformer ──► logits z ∈ R^V │
                              ▲                              │          │
                              │                    penalties / T / top-k / top-p
                              │                              │          │
                              │                        softmax → p      │
                              │                              │          │
                              │                       sample x_{n+1}    │
                              │                              │          │
                              └──── append ◄── stop? ── no ──┘          │
                                                 │ yes                  │
                                                 ▼                      │
                                   detokenize → stream to client ───────┘
```

Two phases with very different performance profiles:

- **Prefill.** All `n` prompt tokens go through the network in one parallel pass, which fills the **KV cache** (the per-layer key/value tensors of every position). Prefill is compute-bound and roughly linear in prompt length (quadratic attention terms appear at long contexts). It dominates **time to first token (TTFT)**, together with queueing and network time.
- **Decode.** Each new token needs one forward pass over a single position that attends to the cached keys and values. Decode is memory-bandwidth-bound, because the whole weight matrix and the growing cache are read for each token. It sets the **output rate** in tokens per second.

That is why the module measures TTFT and decode speed separately. A 200K-token prompt with a 50-token answer is a prefill problem: cache the prompt prefix, or shrink it. A short prompt with a 4,000-token answer is a decode problem: ask for less output, use a lower `effort`, or stream it so the user sees progress.

The loop stops when the model emits an end-of-turn token (`stop_reason: "end_turn"`), hits a caller-supplied stop sequence (`"stop_sequence"`), reaches `max_tokens` (`"max_tokens"`, with the output truncated mid-thought), calls a tool (`"tool_use"`), or declines (`"refusal"`). **Always branch on `stop_reason` before trusting the content.** A JSON answer with `stop_reason == "max_tokens"` is almost certainly cut off and invalid.

## Context Window Limits and Budget Arithmetic

The context window `W` bounds everything the model attends to in one request:

```text
W  ≥  system + tools + Σ messages + thinking + output
       └──────── input tokens ─────────┘  └─ generated ─┘
```

For `claude-opus-5-5`, `W = 1,000,000` and output is capped at 128K per request. Treat `input + max_tokens > W` as a hard error that you must prevent client-side. Never count on the server to shorten `max_tokens` for you.

The budget equation the module's `TokenBudgetManager` enforces:

```text
history_budget = W − max_output − json_overhead − ⌈W · margin⌉ − system − tools
```

- `max_output` is reserved because the generated tokens share the window.
- `json_overhead` reserves room for structured-output scaffolding (schema, envelope).
- `margin` absorbs estimator error. Local tokenizers can be wrong by 10 to 30% on some inputs, and the error is worse on code and non-Latin text.
- `system` and `tools` are **fixed costs**. They define the agent's behavior and must never be truncated silently. If they do not fit, the request is mis-designed, and the correct response is a loud error.

Two traps. First, **bigger windows do not mean free context**: cost and prefill latency scale with input, and long-context recall degrades for facts buried in the middle. Budgeting is a quality tool as well as an overflow guard. Second, **pruning must respect conversation grammar**. An assistant `tool_use` block without its matching user `tool_result` gets a 400 from the API. Pruning has to operate on atomic units, never on individual messages.

## Decoding Parameters: Temperature, Top-k, Top-p and Penalties

Given logits `z ∈ R^V`, the decoder builds a distribution and samples from it. The canonical order used by most inference servers is: **penalties → temperature → softmax → top-k → top-p → sample**.

**Temperature** divides the logits before the softmax:

```text
p_i(T) = exp(z_i / T) / Σ_j exp(z_j / T)
```

- `T → 0`: the distribution collapses onto `argmax z` (greedy decoding).
- `T = 1`: the model's native distribution.
- `T → ∞`: the distribution approaches uniform over all `V` tokens.

Temperature preserves the *ranking* of tokens and changes only how sharp the distribution is. A useful identity: the softmax is invariant to adding a constant `c` to every logit, so an implementation subtracts `max(z)` before exponentiating to avoid overflow without changing the result.

**Shannon entropy** measures how uncertain the sampler is:

```text
H(p) = − Σ_i p_i log₂ p_i      (bits);    perplexity = 2^H
```

`H = 0` means deterministic. `H = log₂ V` means uniform. Perplexity `2^H` is the "effective number of equally likely choices". For non-constant logits, `H(p(T))` is monotonically increasing in `T`: as temperature rises, mass flows from the head to the tail.

**Top-k** keeps the `k` highest-probability tokens and renormalizes. It is a fixed-width cut, so it is too permissive when the model is confident and too strict when it is uncertain.

**Top-p (nucleus sampling)**, from Holtzman et al. 2019, keeps the **smallest** set `S` of top tokens whose cumulative probability reaches `p`, then renormalizes:

```text
S = argmin_{|S|} { S ⊂ top tokens : Σ_{i∈S} p_i ≥ p }
p'_i = p_i / Σ_{j∈S} p_j   for i ∈ S, else 0
```

The **nucleus size** `|S|` adapts automatically: it is 1 or 2 tokens when the model is sure and dozens when it is not. Because top-p acts *after* temperature, the two compound. Raising `T` flattens the distribution, which *grows* the nucleus for the same `p`. Lab 2's sweep shows this on a 10-token vocabulary: at `top_p = 0.9`, the nucleus grows from 1 token at `T = 0.7` to 2 at `T = 1.0`, 5 at `T = 1.5` and 6 at `T = 2.0`.

**Frequency and presence penalties** (OpenAI-style) operate on the raw logits using counts `c_j` of each token generated so far:

```text
z'_j = z_j − c_j · α_freq − 1[c_j > 0] · α_presence
```

Frequency scales with repetition and suppresses loops. Presence is a flat, one-time tax that nudges the model toward new topics. Both are crude: they penalize *tokens*, not *ideas*, so they also punish legitimate repetition such as variable names in code or required JSON keys. Some open-weights servers implement a *multiplicative* repetition penalty instead (divide positive logits by `θ`); know which one your stack uses.

**Common misconception.** `T = 0` is not a determinism guarantee on hosted APIs. Batched inference changes floating-point reduction order between requests, so near-tied logits can flip. Design for semantic stability (schemas, validation, retries), not bitwise reproducibility.

## Why Frontier APIs Are Removing Sampling Knobs

On `claude-opus-5-5`, sending `temperature`, `top_p` or `top_k` returns **HTTP 400**. Older models and many other providers still accept them, which is why the module simulates the math locally. The plausible engineering reasons behind the removal:

1. **Reasoning models are calibrated end to end.** Models trained with reinforcement learning to reason produce their best results at the sampling settings they were trained and evaluated with. Users' "creative" settings mostly degrade multi-step reasoning, and the resulting quality reports get blamed on the model.
2. **Thinking and answering share one sampler.** With adaptive thinking, the same decode loop produces internal reasoning and the visible answer. A temperature that suits a poem is wrong for a proof, and one knob cannot serve both.
3. **Better control surfaces exist.** Depth of reasoning is controlled with `output_config={"effort": "low" | "medium" | "high" | "xhigh" | "max"}`. Output *shape* is controlled with structured outputs (`output_config.format` with a JSON schema) and `strict: true` tool definitions. Variety comes from the prompt ("give three distinct options"), not from raising `T`.
4. **Determinism was never really on offer.** As noted above, `T = 0` on a batched server is not reproducible, so removing the knob removes a false promise.

Engineering implication: **validate requests client-side.** The module's `MessagesRequest` raises locally if you attach `SamplingParams` to a model that rejects them, so you do not spend a network round trip on a guaranteed 400. Keep the decoding math in your head anyway. You will tune it for open-weights deployments, and it explains why outputs vary.

## The HTTP and SSE Payload Lifecycle

A streamed Messages API call, end to end:

```text
CLIENT                                                         API EDGE / MODEL SERVER
  │ 1. build JSON body                                                     │
  │    {"model":"claude-opus-5-5","max_tokens":1024,                       │
  │     "system":"...","messages":[{"role":"user","content":"..."}],       │
  │     "stream":true}                                                     │
  │                                                                        │
  │ 2. TCP + TLS handshake           (connect timeout: ~5 s)               │
  │──────────────────────────────────────────────────────────────────────►│
  │ 3. POST /v1/messages HTTP/1.1                                          │
  │    x-api-key: $ANTHROPIC_API_KEY                                       │
  │    anthropic-version: 2023-06-01                                       │
  │    content-type: application/json                                      │
  │──────────────────────────────────────────────────────────────────────►│
  │                                       4. auth, validate, rate-limit    │
  │                                          ├─ 400 invalid_request_error  │
  │                                          ├─ 401/403 auth / permission  │
  │                                          ├─ 429 rate_limit_error       │
  │                                          │     + retry-after header    │
  │                                          └─ 529 overloaded_error       │
  │                                       5. queue → tokenize → PREFILL    │
  │ 6. HTTP/1.1 200 OK                                                     │
  │    content-type: text/event-stream   request-id: req_...               │
  │◄──────────────────────────────────────────────────────────────────────│
  │ event: message_start          ← usage.input_tokens known here          │
  │ data: {"type":"message_start","message":{...,"usage":{...}}}           │
  │                                                                        │
  │ event: content_block_start    ← index 0, type text / thinking / tool_use
  │ event: ping                                                            │
  │ event: content_block_delta    ← FIRST TOKEN  (TTFT measured here)      │
  │ data: {"type":"content_block_delta","index":0,                         │
  │        "delta":{"type":"text_delta","text":"Because"}}                 │
  │ event: content_block_delta    ← DECODE loop, one event per few tokens  │
  │   ... (input_json_delta for tool_use, thinking_delta for thinking)     │
  │ event: content_block_stop                                              │
  │ event: message_delta          ← stop_reason + cumulative output_tokens │
  │ data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},      │
  │        "usage":{"output_tokens":17}}                                   │
  │ event: message_stop                                                    │
  │◄──────────────────────────────────────────────────────────────────────│
  │ 7. close connection; compute cost, TTFT, tokens/sec, log request-id    │
```

Wire details that matter:

- **SSE framing.** Each event is a set of `field: value` lines (`event:`, `data:`, optionally `id:`, `retry:`) ended by a **blank line**. Lines starting with `:` are comments or keep-alives. A TCP read can end anywhere: mid-line, mid-event, even inside a multi-byte UTF-8 character. A correct parser buffers bytes and decodes incrementally.
- **Errors can arrive inside a 200.** Once streaming has started, the status line is already sent. An overload mid-generation arrives as `event: error` with `{"type":"error","error":{"type":"overloaded_error",...}}`. Treat it as a failure even though the HTTP status was 200.
- **Usage is split.** `message_start` carries the input-token count; `message_delta` carries the **cumulative** output count. Overwrite rather than add.
- **Tool arguments stream as partial JSON** (`input_json_delta.partial_json`). The fragments are not valid JSON individually. Concatenate them and parse at `content_block_stop`.
- **New event types may appear** at any time. Unknown events should be logged and ignored, not raise.
- **Retry semantics.** Retrying is safe *before* the first event: a connect error, 429, 5xx or 529. After text has reached the user, a blind retry duplicates output. Surface the error, or resume deliberately with the partial output as context.
- **Timeouts per phase.** Use a short connect timeout and a long *read* timeout (the gap between chunks can be long while the model thinks), plus an overall deadline enforced by your application.

## Pitfalls and Production Heuristics

| Pitfall | Symptom | Fix |
|---|---|---|
| Budgeting by characters | Overflows on CJK/emoji/code users | Count tokens; add a margin; calibrate per language |
| Trusting a local tokenizer as exact | Off-by-thousands at 1M scale | `count_tokens` for exactness; local estimate × calibrated multiplier |
| Decoding each token's bytes as UTF-8 | `�` in streamed output | Incremental UTF-8 decoder over the byte stream |
| Retrying after partial output | Duplicated text on screen | Retry only before the first event |
| Ignoring `stop_reason` | Truncated JSON parsed as "valid" | Branch on `end_turn` / `max_tokens` / `tool_use` / `refusal` |
| Sending `temperature` to `claude-opus-5-5` | HTTP 400 | Validate locally; steer with prompt + `effort` |
| Pruning messages individually | 400 on orphan `tool_result` | Prune atomic tool_use/tool_result units |
| Truncating the system prompt to fit | Agent silently changes behavior | Zero-loss system prompt; fail loudly |
| Float math for cost | Pennies drift in invoices | `Decimal` with explicit quantization |
| Measuring tokens/sec over total time | Fast models look slow on long prompts | Separate TTFT (prefill) from decode rate |

Rules of thumb to carry into Module 2:

1. Every request has a token budget. Compute it before sending, record the real usage after.
2. Latency has two numbers, TTFT and decode rate, and each one has different fixes.
3. Treat the stream as a protocol with a grammar. Parse it with a state machine, not with string splitting.
4. When a model removes a knob, control moves to the prompt, the schema and the `effort` setting. Module 2 is about using those controls well.
