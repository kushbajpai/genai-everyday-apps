"""Lab 4: watch TokenBudgetManager prune a tool-using conversation.

Usage:
    python labs/budget_demo.py
    python labs/budget_demo.py --window 1500 --max-output 300
    python labs/budget_demo.py --pin-first
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m01_token_mechanics.budget import (  # noqa: E402
    BudgetConfig,
    BudgetError,
    BudgetRequest,
    TokenBudgetManager,
)
from m01_token_mechanics.messages import Message, TextBlock, ToolResultBlock, ToolUseBlock  # noqa: E402
from m01_token_mechanics.tokenizers import get_tokenizer  # noqa: E402

SYSTEM = ("You are an order-support agent. Always answer with a JSON object "
          '{"answer": str, "order_ids": [int]}. Never invent order ids.')


def conversation() -> list[Message]:
    msgs: list[Message] = []
    for i in range(1, 7):
        msgs.append(Message(role="user", content=f"Turn {i}: where is order {1000 + i}? "
                            "I placed it last week and the tracking page has not updated since."))
        msgs.append(Message(role="assistant", content=[
            TextBlock(text="Let me look that up."),
            ToolUseBlock(id=f"toolu_{i:02d}", name="lookup_order", input={"order_id": 1000 + i}),
        ]))
        msgs.append(Message(role="user", content=[
            ToolResultBlock(tool_use_id=f"toolu_{i:02d}",
                            content=f'{{"order_id": {1000 + i}, "status": "in_transit", "eta_days": {i}}}'),
        ]))
        msgs.append(Message(role="assistant", content=f'{{"answer": "Order {1000 + i} is in transit, '
                            f'arriving in {i} days.", "order_ids": [{1000 + i}]}}'))
    msgs.append(Message(role="user", content="Summarize the status of every order we discussed."))
    return msgs


def describe(m: Message) -> str:
    if isinstance(m.content, str):
        return f"{m.role:<9} text: {m.content[:52]}"
    kinds = ",".join(b.type for b in m.content)
    return f"{m.role:<9} [{kinds}]"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--window", type=int, default=1200)
    parser.add_argument("--max-output", type=int, default=300)
    parser.add_argument("--json-overhead", type=int, default=64)
    parser.add_argument("--pin-first", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    cfg = BudgetConfig(context_window=args.window, max_output_tokens=args.max_output,
                       json_overhead_tokens=args.json_overhead, safety_margin_ratio=0.05,
                       pin_first_user_turn=args.pin_first)
    manager = TokenBudgetManager(get_tokenizer("bpe"), cfg)
    msgs = conversation()
    try:
        result = manager.fit(BudgetRequest(system=SYSTEM, messages=msgs))
    except BudgetError as exc:
        print(f"budget error: {type(exc).__name__}: {exc}")
        return 1

    led = result.ledger
    print(f"window {led.context_window} = output {led.reserved_output} + json {led.reserved_json}"
          f" + margin {led.safety_margin} + system {led.system_tokens} + history budget {led.history_budget}")
    print(f"history: {led.history_tokens_before} -> {led.history_tokens_after} tokens"
          f" (headroom {led.headroom})")
    print(f"dropped {result.dropped_messages} messages in {result.dropped_units} units;"
          f" elision notice: {result.elision_inserted}")
    print(f"system prompt preserved verbatim: {result.system == SYSTEM}")
    print("\nkept messages:")
    for m in result.messages:
        print("  " + describe(m))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
