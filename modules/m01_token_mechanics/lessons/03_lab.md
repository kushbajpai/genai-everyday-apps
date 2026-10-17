# Lab: Measuring Token Boundaries, Decoding and Streaming in the Terminal

In this lab you measure, instead of guess, how text turns into tokens. You probe the edge cases that break naive budgets (trailing spaces, numbers, code indentation, whitespace runs, accented letters, emoji, flags and CJK), then look at decoding and streaming through the same quantitative lens. Every step runs offline and deterministically. Optional steps use your `ANTHROPIC_API_KEY` to compare against Claude's real counts.

## Lab Setup and Goals

```bash
cd modules/m01_token_mechanics
pip install -r requirements.txt
python -m pytest tests -q            # everything should pass offline
```

By the end you will be able to:

1. Predict, within a token or two, what a string costs and *why*.
2. Explain the cost asymmetry between English, code, CJK and emoji with numbers.
3. Read a temperature/top-p table and predict the sampler's behavior.
4. Measure TTFT and decode throughput from an SSE stream.

The lab scripts default to the **local byte-level BPE** (`bpe-local-1024`, 717 tokens: 256 bytes plus 461 merges), so your output matches the expected output below byte for byte. With `--backend tiktoken` (or `auto`), they use `o200k_base` when it can be downloaded. The *patterns* stay the same, but the absolute counts are lower, because a 200K vocabulary has merged far more.

## Step 1: Baseline Token Boundary Table

```bash
python labs/token_boundaries.py
```

Expected output (the table and the chars/token summary):

```text
backend: bpe-local-1024
case             chars bytes tokens  pieces
------------------------------------------------------------------------------
english             34    34     10  The| model| re|a|ds| tokens|,| not| words|.
rare word           28    28     18  A|n|t|id|ise|st|ab|li|s|h|m|ent|ar|i|an|i|s|m
leading space        7     7      1   tokens
no space             6     6      1  tokens
trailing space       7     7      2  tokens| 
capitalized          6     6      3  T|oken|s
number 7 digits      7     7      6  1|2|3|4|56|7
number grouped       9     9      8  1|,|2|3|4|,|56|7
float                7     7      7  3|.|1|4|1|5|9
year                 4     4      3  2|02|6
code                31    31     13  def| buil|d|_|payload|(|p|ro|mpt|:| str|)|:
indent 4 spaces     12    12      4     | return| |x
indent tab           9     9      5  \t|re|turn| |x
whitespace run      10    10      3  a|       | b
newlines             5     5      4  a|\n\n|\n|b
json                18    18     10  {"|user|_|id|":| 12|3|4|5|}
accented            10    12     10  c|a|f|<c3>|<a9>| n|a|<c3>|<af>|ve
emoji                1     4      4  <f0>|<9f>|<9a>|<80>
emoji zwj            3    11     11  <f0>|<9f>|<91>|<a9>|<e2>|<80>|<8d>|<f0>|<9f>|<92>|<bb>
flag                 2     8      8  <f0>|<9f>|<87>|<af>|<f0>|<9f>|<87>|<b5>
cjk                  5    15     15  <e6>|<9d>|<b1>|<e4>|<ba>|<ac>|<e3>|<81>|<af>|<e6>|<99>|<b4>|<e3>|<82>|<8c>
arabic               5    10     10  <d9>|<85>|<d8>|<b1>|<d8>|<ad>|<d8>|<a8>|<d8>|<a7>

chars/token by category (higher = cheaper):
  english prose   64 chars ->  16 tokens = 4.00 chars/token
  python code     76 chars ->  32 tokens = 2.38 chars/token
  cjk             27 chars ->  81 tokens = 0.33 chars/token
  emoji            5 chars ->  19 tokens = 0.26 chars/token
```

How to read it: `|` separates tokens. A token whose bytes are not valid UTF-8 on their own appears as `<hex>`. The script asserts `decode(encode(x)) == x` for every row, so a crash here means a broken tokenizer, not a display problem.

The headline numbers: English prose costs **4.00 chars/token**, Python code **2.38**, CJK **0.33** and emoji **0.26**. On this tokenizer, a Japanese user pays about **12 times** more per character than an English user. Production tokenizers narrow the gap but do not close it.

## Step 2: Whitespace and Trailing Spaces

Find these rows in the table:

```text
leading space        7     7      1   tokens
no space             6     6      1  tokens
trailing space       7     7      2  tokens| 
```

Observations:

- `" tokens"` (leading space) is **one** token. The space is part of the word, because the pre-tokenizer glues a single leading space to the following letters.
- `"tokens "` (trailing space) is **two** tokens: the word plus a lone space. A prompt that ends with `"Answer: "` therefore ends on an unusual token. The model has to predict the next word *without* its usual leading space, which slightly shifts the output distribution. **Strip trailing whitespace from prompts.**
- `whitespace run` (`"a        b"`, 8 spaces) is 3 tokens: `a`, a 7-space run, and `" b"`. The last space of the run attaches to the next word.
- `indent 4 spaces` → `   | return| |x` (4 tokens), while `indent tab` → `\t|re|turn| |x` (5 tokens). The tab breaks the `" return"` merge, because the space-prefixed form is what the corpus contained.

Try your own strings:

```bash
python labs/token_boundaries.py --text "max_tokens=1024" --text "Answer: "
```

The custom rows appear after the 22 built-in cases:

```text
custom 1            15    15      7  max|_|tokens|=|1|02|4
custom 2             8     8      6  A|n|sw|er|:| 
```

## Step 3: Numbers and Code

```text
number 7 digits      7     7      6  1|2|3|4|56|7
number grouped       9     9      8  1|,|2|3|4|,|56|7
float                7     7      7  3|.|1|4|1|5|9
year                 4     4      3  2|02|6
```

- The pre-tokenizer cuts digit runs into chunks of **at most 3 digits** (`123|456|7`) before BPE runs, so a merge can never span a chunk boundary. Digits are never one semantic unit. This is part of why LLM arithmetic on long numbers is brittle, and why you should give a model numbers as structured data (or a calculator tool) rather than asking it to do digit-level math.
- Thousands separators **add** tokens (8 vs 6). Strip formatting from numeric payloads you send for analysis.
- In code, `def build_payload(prompt: str):` costs 13 tokens: identifiers split at `_`, and rare sub-words (`p|ro|mpt`) fragment. Code typically costs 1.5 to 2 times more tokens per character than prose.
- `json` (`{"user_id": 12345}`) costs 10 tokens for 18 characters. JSON keys are paid on every record, so in bulk payloads, short keys and arrays of arrays matter.

## Step 4: Unicode, Emoji and CJK

```text
accented            10    12     10  c|a|f|<c3>|<a9>| n|a|<c3>|<af>|ve
emoji                1     4      4  <f0>|<9f>|<9a>|<80>
emoji zwj            3    11     11  <f0>|<9f>|<91>|<a9>|<e2>|<80>|<8d>|<f0>|<9f>|<92>|<bb>
flag                 2     8      8  <f0>|<9f>|<87>|<af>|<f0>|<9f>|<87>|<b5>
cjk                  5    15     15  <e6>|<9d>|<b1>|<e4>|<ba>|<ac>|<e3>|<81>|<af>|<e6>|<99>|<b4>|<e3>|<82>|<8c>
```

- **Three different "lengths".** `👩‍💻` is 1 visible glyph (grapheme cluster), 3 Python `str` code points (woman + ZWJ U+200D + laptop), 11 UTF-8 bytes, and here 11 tokens. `len(text)` measures none of the things you pay for.
- **Flags are pairs of regional-indicator code points** (`🇯` + `🇵`): 2 code points, 8 bytes.
- **Tokens split characters.** `é` is two tokens (`<c3>|<a9>`), and neither half is valid UTF-8. A streaming client that decodes each token, or each network chunk, independently prints `�`. That is why `SSEDecoder` uses an incremental UTF-8 decoder.
- On a tokenizer with no CJK merges, every character costs 3 tokens (one per UTF-8 byte). Production tokenizers include common CJK characters as single tokens, but rare ones still fall back to bytes.

## Step 5: Contrast with WordPiece and Real Tokenizers

The last section of the output runs greedy longest-match WordPiece with a tiny vocabulary:

```text
WordPiece (BERT-style) on the same words, tiny vocab:
  'tokens'                               -> ['token', '##s']
  'tokenizer'                            -> ['token', '##izer']
  'unbelievable'                         -> ['un', '##believ', '##able']
  'The model reads tokens, not words.'   -> ['the', 'model', 'reads', 'token', '##s', ',', 'not', 'words', '.']
  'café 🚀'                               -> ['[UNK]', '[UNK]']
```

- `##` marks a continuation piece. The split `tokenizer` → `token` + `##izer` comes from longest-match lookup, not from a learned merge order.
- WordPiece lowercases (BERT-uncased style) and **gives up on the whole word** when one character is missing: `café` → `[UNK]`. A generator can never accept that. Byte-level BPE always has a byte fallback.

Now compare against production tokenizers if you have network access or a key:

```bash
python labs/token_boundaries.py --backend tiktoken     # o200k_base; needs the tiktoken CDN
export ANTHROPIC_API_KEY=sk-ant-...                    # optional
python labs/token_boundaries.py --exact                # Claude's counts via count_tokens
```

`--exact` calls `POST /v1/messages/count_tokens` once per case and subtracts the count for a one-character baseline message. That removes the fixed framing tokens and isolates the content cost (approximately: the baseline character itself is counted as one token). Record the ratio `claude / local` per category. That ratio is the `estimate_multiplier` you would set in `TokenCalculator` or `BudgetConfig` for that traffic mix.

## Step 6: Decoding Parameters on a Local Logits Vector

```bash
python labs/sampling_entropy.py
```

The logits model the next token after `"The capital of France is"`. Expected output (step 1, the `T = 1.0` rows of the 24-row sweep, then steps 3 and 4):

```text
Step 1 - raw softmax (T=1.0):
  ' Paris'       0.8365 ##########################################
  ' a'           0.0687 ###
  ' the'         0.0416 ##
  ' located'     0.0253 #
  ' known'       0.0153 #
  ' Lyon'        0.0056 
  ' not'         0.0034 
  ' one'         0.0021 
  ' beautiful'   0.0013 
  ' France'      0.0003 
```

```text
Step 2 - temperature x top_p sweep (entropy in bits, after the top_p cut):
     T  top_p  H(bits)  nucleus  p(top)
   ...
   1.0   1.00    1.002       10   0.836
   1.0   0.95    0.788        4   0.861
   1.0   0.90    0.387        2   0.924
   1.0   0.50    0.000        1   1.000
```

```text
Step 3 - frequency/presence penalties (token ' Paris' already used 3 times):
  freq=0.0 pres=0.0  p(' Paris')=0.8365  top=' Paris'  H=1.002 bits
  freq=0.0 pres=1.0  p(' Paris')=0.6530  top=' Paris'  H=1.694 bits
  freq=0.5 pres=0.0  p(' Paris')=0.5330  top=' Paris'  H=2.023 bits
  freq=1.0 pres=1.0  p(' Paris')=0.0856  top=' a'  H=2.432 bits

Step 4 - autoregressive loop on a toy bigram model (seed=1):
  greedy (T=0)       -> the cat sat on the cat sat on the cat sat on the cat sat on
  T=0.7, top_p=0.9   -> the dog ran on the cat sat on the cat sat on the cat sat on
  T=1.5              -> the dog ran on the cat sat on the cat ran on the the cat and
  greedy + freq 1.5  -> the cat sat on the mat .
```

What to notice:

- At `T = 1.0`, the model is confident (`p(Paris) = 0.84`, `H ≈ 1.0` bits). `top_p = 0.9` keeps only 2 tokens, and `top_p = 0.5` is effectively greedy.
- In the full sweep, raising `T` to 2.0 grows the 0.9-nucleus to 6 tokens. Temperature and top_p compound.
- Penalties can **flip the argmax**: with `freq = 1.0, pres = 1.0` after three uses, `' Paris'` drops from 0.84 to 0.09 and `' a'` wins. That is why penalties are dangerous for factual answers that legitimately repeat a term.
- Step 4: greedy decoding loops forever on `the cat sat on`. High temperature produces incoherence (`on the the cat`). A frequency penalty breaks the loop and lets the model reach `.` and stop.

Change the seed (`--seed 2`, `--seed 3`) and confirm that only the sampled rows change; greedy rows never do.

## Step 7: Measuring a Streamed Request End to End

```bash
python labs/stream_and_cost.py
```

Offline mode replays a byte-exact SSE stream through the real client, using a scripted clock and 37-byte chunks that deliberately split lines and events:

```text
== preflight ==
input tokens: 65 (estimate, bpe-local-1024)
worst-case cost (input + max_tokens output): $0.005380

== streamed text ==
Because compute scales with the number of tokens the model processes, not with characters.

== report ==
stop_reason        : end_turn
events / attempts  : 22 / 1
usage              : input=31 output=17
cost               : input $0.000124 + output $0.000340 = $0.000464
TTFT               : 0.600 s
total latency      : 1.360 s
decode speed       : 21.1 tok/s (excludes first token)
end-to-end speed   : 12.5 tok/s
```

Interpretation:

- **Preflight is an estimate** (65 tokens from the local BPE), while the server's `usage.input_tokens` is the truth (31 in this replay). The small fallback vocabulary over-counts by about 2 times. That is safe for budgeting (pessimistic) but too wasteful to bill by. Calibrate it, or use `count_tokens`.
- `TTFT 0.600 s`: time from request start to the first `content_block_delta`. `decode speed` counts `n − 1 = 16` tokens over `0.76 s`, so 21.1 tok/s. `end-to-end` divides all 17 tokens by the full 1.36 s, so 12.5 tok/s.
- `cost`: 31 × $4/M + 17 × $20/M = $0.000124 + $0.000340. Output tokens dominate even though there are fewer of them.

With a key, `--live` runs the same pipeline against the real API and uses `count_tokens` for the preflight:

```bash
python labs/stream_and_cost.py --live --prompt "Explain BPE in 3 sentences."
```

Live numbers vary run to run. Expect TTFT in the hundreds of milliseconds to a few seconds (thinking adds to it) and `input` exactly equal to the preflight's exact count.

## Debugging Notes: When Counts or Streams Go Wrong

| Symptom | Likely cause | What to do |
|---|---|---|
| `WARNING ... tiktoken unavailable ... using local byte-level BPE estimate` | Encoding file blocked (proxy/air gap) | Expected offline. To use tiktoken, pre-seed `TIKTOKEN_CACHE_DIR` with the `.tiktoken` file from a machine with access. |
| Your counts differ from the expected output | Different backend, or `M01_TOKENIZER` set | Run with `--backend bpe`; check `echo $M01_TOKENIZER`. The first output line names the backend. |
| `AssertionError: round-trip failed` | Pre-tokenizer regex edited, so the alternation is no longer exhaustive | `pytest tests -k lossless`; every character class must be covered. |
| Emoji/flags render as boxes or split glyphs | The terminal font lacks the glyph or ZWJ support | Cosmetic only; trust the byte and token columns. |
| `--exact` prints nothing | `ANTHROPIC_API_KEY` not exported in this shell | `export` it; the script never reads `.env` files. |
| `HTTP 400 invalid_request_error` mentioning temperature | Sampling params sent to `claude-opus-5-5` | Remove them. The local `MessagesRequest` validator catches this before sending. |
| `HTTP 401 authentication_error` | Wrong or expired key | Check the key; never paste it into code or logs. |
| `RetryExhaustedError ... 429` | Rate limit sustained across all retries | Lower concurrency; respect `retry-after`; request higher limits. |
| `StreamError: overloaded_error` after some text | Server overloaded mid-stream (arrives inside an HTTP 200) | Do not blind-retry (the text was already shown); retry the whole turn deliberately, or show a resumable error. |
| `StreamProtocolError: stream ended before message_stop` | Proxy or load balancer cut an idle stream | Raise idle timeouts on intermediaries; the SSE `ping` events help keep connections alive. |
| Live answer cut off mid-sentence | `stop_reason == "max_tokens"` | Raise `max_tokens`, or ask for shorter output; never parse truncated JSON. |
| Live TTFT is much larger than expected | Long prompt prefill, queueing, or adaptive thinking | Compare `first_byte` vs `first_token` vs `first_text` in `TimingMarks` to locate the delay. |
