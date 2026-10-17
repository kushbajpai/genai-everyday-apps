"""Lab 5.1 -- connect the scratch ReAct agent to three live tool systems.

Offline (default): a scripted backend replays a realistic tool-calling session.
Live: ``--live`` sends the same task to claude-opus-5-5 with native tool calling.

    python modules/m05_react_tool_calling/labs/lab_react_tools.py
    python modules/m05_react_tool_calling/labs/lab_react_tools.py --live
"""

from __future__ import annotations

import argparse
import json
import logging

from _lab_common import SANDBOX_ROOT, live_backend_or_exit, print_trace

from m05_react_tool_calling import (
    LLMBackend,
    ModelRequest,
    ModelTurn,
    ReActAgent,
    ReActConfig,
    ScriptedBackend,
    configure_logging,
    thought,
    tool_call,
    turn,
)
from m05_react_tool_calling.backends import last_tool_results
from m05_react_tool_calling.tools import build_lab_registry

TASK = (
    "Dana left a purchase request in notes/purchase_request.md. Using the procurement policy in "
    "policies/procurement_policy.md and live catalogue prices, compute the order total including "
    "sales tax and tell me whether it needs Director approval."
)


def _final_answer(request: ModelRequest) -> ModelTurn:
    """Reactive scripted step: build the answer from the calculator's actual output."""
    content, is_error = last_tool_results(request)[0]
    if is_error:
        return turn("I could not compute the total: " + content)
    total = json.loads(content)["result"]
    verdict = "exceeds" if total > 1000 else "does not exceed"
    return turn(
        f"Order total for PR-2291 is ${total:,.2f} including 8.25% sales tax "
        f"(subtotal $926.98). This {verdict} the $1,000.00 threshold, so "
        f"{'Director approval is required' if total > 1000 else 'no Director approval is needed'}."
    )


def scripted_backend() -> ScriptedBackend:
    return ScriptedBackend(
        [
            turn(
                thought("I need the request contents and the tax/approval rules; both files are independent."),
                tool_call("read_file", {"path": "notes/purchase_request.md"}),
                tool_call("read_file", {"path": "policies/procurement_policy.md"}),
            ),
            turn(
                thought(
                    "Request: 3x SKU-1001, 2x SKU-1002. Policy: 8.25% tax, approval above $1,000. "
                    "Fetch live prices."
                ),
                tool_call("get_product", {"sku": "SKU-1001"}),
                tool_call("get_product", {"sku": "SKU-1002"}),
            ),
            turn(
                thought("Prices are 89.00 and 329.99 USD. Compute (3*89.00 + 2*329.99) * 1.0825 with the calculator."),
                tool_call("calculate", {"expression": "(3 * 89.00 + 2 * 329.99) * 1.0825"}),
            ),
            _final_answer,
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true", help="use claude-opus-5-5 instead of the scripted backend")
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--no-fallback", action="store_true", help="disable server-side refusal fallback")
    parser.add_argument("--log-level", default="WARNING", help="JSON logs go to stderr (INFO shows every cycle)")
    args = parser.parse_args()

    configure_logging(args.log_level)
    backend: LLMBackend = (
        live_backend_or_exit(args.effort, not args.no_fallback) if args.live else scripted_backend()
    )
    with build_lab_registry(SANDBOX_ROOT) as registry:
        agent = ReActAgent(backend, registry, ReActConfig(max_steps=10))
        result = agent.run(args.task)
    print_trace(result, f"ReAct trace ({'claude-opus-5-5' if args.live else 'scripted backend'})")


if __name__ == "__main__":
    logging.captureWarnings(True)
    main()
