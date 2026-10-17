"""Embedded training corpus for the self-contained byte-level BPE fallback tokenizer.

The corpus is deliberately small (a few KB) and mixes the three kinds of text an
AI engineer feeds an LLM all day: technical English prose, Python source and
JSON. It contains almost no non-Latin script, which is exactly why the trained
tokenizer later spends several tokens per emoji or CJK character -- the same
effect, in miniature, that you see with production tokenizers trained on
English-heavy web data.

Changing this text changes the learned merges and therefore every token count
the fallback produces. Treat it like a versioned artifact: tests pin its hash.
"""

from __future__ import annotations

import hashlib

__all__ = ["TRAINING_CORPUS", "corpus_sha256"]

_PROSE = """\
A large language model does not read characters or words. It reads tokens, which are
integer identifiers produced by a tokenizer that was trained before the model itself.
The tokenizer decides how text is cut into pieces, and the model only ever sees the
sequence of piece identifiers. When you send a request to the model, the server first
converts the prompt into tokens, then runs the network once per generated token. Each
step produces a probability distribution over the whole vocabulary, the server picks one
token from that distribution, appends it to the sequence, and repeats the process until
the model emits a stop token or reaches the maximum number of output tokens.

Byte pair encoding starts from the 256 possible byte values and repeatedly merges the
most frequent adjacent pair of symbols into a new symbol. After thousands of merges the
common words of the training data become single tokens, while rare words are split into
several smaller pieces. Because the base alphabet is bytes, any string can be encoded,
including emoji, accented letters, and text in languages the tokenizer has rarely seen.
The price is that rare text costs many more tokens than common English text.

The context window is the maximum number of tokens the model can attend to in a single
request. It includes the system prompt, the tool definitions, every message in the
conversation, and the tokens the model will generate in its response. If the request is
larger than the context window, the API rejects it. Production systems therefore count
tokens before they send a request, reserve space for the response, and remove older
conversation turns when the history grows too long.

Latency has two parts that matter to users. The time to first token measures how long
the user waits before anything appears on the screen. The output rate, measured in
tokens per second, measures how fast the rest of the answer streams in. Streaming the
response with server sent events lets the client render text as soon as each delta
arrives, which makes a slow model feel responsive. The client should still set timeouts,
retry rate limited requests with exponential backoff, and record usage for every call.

Cost is computed from the usage block that the server returns with every response. The
input tokens and the output tokens are billed at different prices, and output tokens
are usually several times more expensive than input tokens. A careful engineer logs the
token counts, the cost, the time to first token, and the total latency of each request,
and builds dashboards that show the cost per user, the cost per feature, and the tail
latency of the service over time.
"""

_CODE = '''\
import json
import logging
import time
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str = "https://api.anthropic.com"
    timeout_seconds: float = 60.0
    max_retries: int = 3


def build_payload(prompt: str, max_tokens: int = 1024) -> dict[str, object]:
    return {
        "model": "claude-opus-5-5",
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }


def send_request(settings: Settings, payload: dict[str, object]) -> dict[str, object]:
    headers = {
        "x-api-key": settings.api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    for attempt in range(settings.max_retries + 1):
        try:
            response = httpx.post(
                f"{settings.base_url}/v1/messages",
                headers=headers,
                json=payload,
                timeout=settings.timeout_seconds,
            )
        except httpx.TimeoutException:
            logger.warning("request timed out on attempt %d", attempt)
            continue
        if response.status_code == 429 or response.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError("request failed after all retries")


def count_words(text: str) -> int:
    return len(text.split())


class TokenCounter:
    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer
        self.cache: dict[str, int] = {}

    def count(self, text: str) -> int:
        if text not in self.cache:
            self.cache[text] = len(self.tokenizer.encode(text))
        return self.cache[text]
'''

_JSON = """\
{"id": "msg_01", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
 "content": [{"type": "text", "text": "The answer is 42."}],
 "stop_reason": "end_turn", "usage": {"input_tokens": 1024, "output_tokens": 256}}
{"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}}
{"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 128}}
{"error": {"type": "rate_limit_error", "message": "Number of requests has exceeded your rate limit"}}
{"user_id": 12345, "order_id": 67890, "total": 199.99, "currency": "USD", "items": 3}
"""

TRAINING_CORPUS: str = _PROSE + "\n" + _CODE + "\n" + _JSON


def corpus_sha256() -> str:
    """Fingerprint of the training corpus (pin it in tests to detect accidental edits)."""
    return hashlib.sha256(TRAINING_CORPUS.encode("utf-8")).hexdigest()
