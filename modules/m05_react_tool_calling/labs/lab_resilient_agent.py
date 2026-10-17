"""Lab 5.2 -- break the agent on purpose and watch ResilientToolAgent recover or stop.

Scenarios (scripted, offline):
  recovery  rate limit -> hallucinated tool -> malformed args -> runtime traceback -> self-correction
  loop      the model repeats an identical failing call -> warning -> LOOP_DETECTED
  budget    the model never stops calling tools -> final-step notice -> MAX_STEPS

    python modules/m05_react_tool_calling/labs/lab_resilient_agent.py --scenario all
    python modules/m05_react_tool_calling/labs/lab_resilient_agent.py --live
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable

from _lab_common import SANDBOX_ROOT, live_backend_or_exit, print_trace

from m05_react_tool_calling import (
    LLMBackend,
    RateLimitedError,
    ResilientConfig,
    ResilientToolAgent,
    ScriptedBackend,
    ToolRegistry,
    configure_logging,
    thought,
    tool_call,
    turn,
)
from m05_react_tool_calling.tools import build_lab_registry

# A "legacy" helper you inherited: it trusts its input and indexes a dict directly,
# so a lowercase currency code raises a bare KeyError deep inside the function.
_USD_RATES: dict[str, float] = {"USD": 1.0, "EUR": 0.92, "GBP": 0.79, "JPY": 151.3}


def register_legacy_fx(registry: ToolRegistry) -> None:
    @registry.tool
    def convert_currency(amount: float, currency: str) -> dict[str, float | str]:
        """Convert a USD amount into another currency using the finance team's daily rate table.

        Args:
            amount: Amount in USD.
            currency: ISO 4217 code of the target currency.
        """
        rate = _USD_RATES[currency]
        return {"amount_usd": amount, "currency": currency, "converted": round(amount * rate, 2), "rate": rate}


RECOVERY_TASK = "What does one SKU-1001 keyboard cost in euros?"
LOOP_TASK = "Is product SKU-9999 in stock?"
BUDGET_TASK = "Compute the compound growth of 1000 USD at 5% for years 1 through 10, one year at a time."


def recovery_script() -> ScriptedBackend:
    return ScriptedBackend(
        [
            RateLimitedError("429 rate_limit_error", retry_after_s=0.05),
            turn(thought("I'll look up the price first."), tool_call("lookup_price", {"sku": "SKU-1001"})),
            turn(
                thought("lookup_price does not exist; get_product is the right tool."),
                tool_call("get_product", {"product_id": "SKU-1001"}),
            ),
            turn(
                thought("The argument is called sku. I'll also convert in parallel."),
                tool_call("get_product", {"sku": "SKU-1001"}),
                tool_call("convert_currency", {"amount": 89.0, "currency": "eur"}),
            ),
            turn(
                thought("KeyError: 'eur' -- the rate table keys are uppercase ISO codes. Retry with EUR."),
                tool_call("convert_currency", {"amount": 89.0, "currency": "EUR"}),
            ),
            turn("One SKU-1001 Ergonomic Keyboard costs 89.00 USD, which is 81.88 EUR at today's rate (0.92)."),
        ]
    )


def loop_script() -> ScriptedBackend:
    stuck = turn(thought("Let me check the product."), tool_call("get_product", {"sku": "SKU-9999"}))
    return ScriptedBackend([stuck, stuck.model_copy(), stuck.model_copy()])


def budget_script() -> ScriptedBackend:
    steps = [
        turn(tool_call("calculate", {"expression": f"1000 * 1.05 ** {year}"}))
        for year in range(1, 11)
    ]
    return ScriptedBackend(steps)


SCENARIOS: dict[str, tuple[str, Callable[[], ScriptedBackend]]] = {
    "recovery": (RECOVERY_TASK, recovery_script),
    "loop": (LOOP_TASK, loop_script),
    "budget": (BUDGET_TASK, budget_script),
}


def run_scenario(name: str, task: str, backend: LLMBackend, delays: list[float]) -> None:
    with build_lab_registry(SANDBOX_ROOT) as registry:
        register_legacy_fx(registry)
        agent = ResilientToolAgent(
            backend,
            registry,
            ResilientConfig(max_steps=8),
            sleep=lambda s: delays.append(s),
            run_id_factory=lambda: f"lab-{name}",
        )
        result = agent.run(task)
    print_trace(result, f"scenario: {name}", full_errors=True)
    if delays:
        print(f"backoff     : slept {json.dumps([round(d, 2) for d in delays])} s before retrying")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", default="all", choices=["all", *SCENARIOS])
    parser.add_argument("--live", action="store_true", help="run the recovery task against claude-opus-5-5")
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--no-fallback", action="store_true")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args()
    configure_logging(args.log_level)

    if args.live:
        backend = live_backend_or_exit(args.effort, not args.no_fallback)
        delays: list[float] = []
        run_scenario("live", RECOVERY_TASK + " Use the convert_currency tool.", backend, delays)
        return
    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    for name in names:
        task, factory = SCENARIOS[name]
        run_scenario(name, task, factory(), [])


if __name__ == "__main__":
    main()
