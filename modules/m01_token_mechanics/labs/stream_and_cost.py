"""Lab 3: one request end-to-end -- payload, SSE wire format, usage, cost, TTFT.

Usage:
    python labs/stream_and_cost.py              # offline replay, deterministic clock
    python labs/stream_and_cost.py --live       # real API (needs ANTHROPIC_API_KEY)
    python labs/stream_and_cost.py --live --prompt "Explain BPE in 3 sentences."
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m01_token_mechanics.client import AnthropicHTTPClient, MessagesRequest  # noqa: E402
from m01_token_mechanics.messages import Message  # noqa: E402
from m01_token_mechanics.replay import ScriptedClock, build_sse_stream, streaming_transport  # noqa: E402
from m01_token_mechanics.token_calculator import TokenCalculator  # noqa: E402
from m01_token_mechanics.tokenizers import get_tokenizer  # noqa: E402

DEFAULT_PROMPT = "In one sentence: why do LLM APIs bill by token rather than by character?"
OFFLINE_CHUNKS = [
    "Because", " compute", " scales", " with", " the", " number", " of", " tokens",
    " the", " model", " processes", ",", " not", " with", " characters", ".",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    request = MessagesRequest(
        max_tokens=args.max_tokens,
        system="You are a concise senior engineer.",
        messages=[Message(role="user", content=args.prompt)],
    )
    print("== request payload (POST /v1/messages) ==")
    print(json.dumps(request.to_payload(stream=True), indent=2))

    if args.live:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print("--live requires ANTHROPIC_API_KEY", file=sys.stderr)
            return 2
        client = AnthropicHTTPClient()
    else:
        body = build_sse_stream(OFFLINE_CHUNKS, input_tokens=31, output_tokens=17)
        print("\n== first 3 SSE events on the wire (offline replay) ==")
        print("\n".join(body.decode().split("\n")[:8]))
        client = AnthropicHTTPClient(
            api_key="offline-replay",
            transport=streaming_transport(body, chunk_size=37),
            clock=ScriptedClock(steps=[0.45, 0.15, 0.0, 0.0, 0.04]),
        )

    calc = TokenCalculator(get_tokenizer("bpe" if not args.live else "auto"),
                           exact_counter=client if args.live else None)
    with client:
        pre = calc.preflight(request)
        print("\n== preflight ==")
        print(f"input tokens: {pre.input.tokens} ({pre.input.method}, {pre.input.backend})")
        print(f"worst-case cost (input + max_tokens output): ${pre.worst_case_cost.total_usd}")

        print("\n== streamed text ==")
        result = client.stream_message(request, on_text=lambda t: print(t, end="", flush=True))
        print()

    msg = result.message
    report = calc.report(msg.usage, result.timing)
    lat = report.latency
    assert lat is not None
    print("\n== report ==")
    print(f"stop_reason        : {msg.stop_reason}")
    print(f"events / attempts  : {result.event_count} / {result.attempts}")
    print(f"usage              : input={msg.usage.input_tokens} output={msg.usage.output_tokens}")
    print(f"cost               : input ${report.cost.input_usd} + output ${report.cost.output_usd}"
          f" = ${report.cost.total_usd}")
    print(f"TTFT               : {lat.ttft_s:.3f} s")
    print(f"total latency      : {lat.total_s:.3f} s")
    rate = f"{lat.output_tokens_per_s:.1f}" if lat.output_tokens_per_s else "n/a"
    print(f"decode speed       : {rate} tok/s (excludes first token)")
    print(f"end-to-end speed   : {lat.end_to_end_tokens_per_s:.1f} tok/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
