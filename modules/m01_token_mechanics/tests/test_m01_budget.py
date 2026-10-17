"""TokenBudgetManager: boundaries, integrity, zero-loss system prompt, latency."""

from __future__ import annotations

import statistics
import time

import pytest
from pydantic import ValidationError

from m01_token_mechanics.budget import (
    BudgetConfig,
    BudgetRequest,
    InvalidConversationError,
    OversizedTurnError,
    SystemPromptOverflowError,
    TokenBudgetManager,
)
from m01_token_mechanics.messages import Message, TextBlock, ToolResultBlock, ToolUseBlock


class WordTokenizer:
    """Deterministic 1-token-per-whitespace-word tokenizer: makes budgets hand-checkable."""

    name = "words"

    def encode(self, text: str) -> list[int]:
        return [len(w) for w in text.split(" ") if w]

    def decode(self, ids) -> str:  # pragma: no cover - only used by truncation via real BPE
        return " ".join("x" * i for i in ids)

    def token_bytes(self, token_id: int) -> bytes:
        return b"x" * token_id

    def count(self, text: str) -> int:
        return len([w for w in text.split(" ") if w])


def words(n: int, tag: str = "w") -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


def u(text: str) -> Message:
    return Message(role="user", content=text)


def a(text: str) -> Message:
    return Message(role="assistant", content=text)


def tool_pair(tid: str, result_words: int = 3) -> list[Message]:
    return [
        Message(role="assistant", content=[TextBlock(text="calling"),
                                           ToolUseBlock(id=tid, name="lookup", input={"q": 1})]),
        Message(role="user", content=[ToolResultBlock(tool_use_id=tid, content=words(result_words, "r"))]),
    ]


def manager(window: int, **kw) -> TokenBudgetManager:
    cfg = BudgetConfig(context_window=window, max_output_tokens=kw.pop("max_output_tokens", 10),
                       json_overhead_tokens=kw.pop("json_overhead_tokens", 5),
                       safety_margin_ratio=0.0, per_message_overhead=kw.pop("per_message_overhead", 1), **kw)
    return TokenBudgetManager(WordTokenizer(), cfg)


def assert_valid_shape(messages: list[Message]) -> None:
    """Every tool_use is immediately answered; no orphan tool_result; starts and ends with user."""
    TokenBudgetManager._validate(messages)


# ------------------------------------------------------------- happy paths
def test_everything_fits_untouched() -> None:
    msgs = [u(words(5)), a(words(5)), u(words(5))]
    res = manager(100).fit(BudgetRequest(system="sys prompt", messages=msgs))
    assert res.messages == msgs
    assert res.dropped_messages == 0 and not res.elision_inserted and not res.truncated
    assert res.ledger.history_tokens_after == 18  # 3 * (5 + 1 overhead)


def test_exact_boundary_fit_and_one_over() -> None:
    msgs = [u(words(5)), a(words(5)), u(words(5))]
    # fixed = system 2 + output 10 + json 5 = 17; history needs 18
    fits = manager(17 + 18).fit(BudgetRequest(system="sys prompt", messages=msgs))
    assert fits.dropped_messages == 0 and fits.ledger.headroom == 0
    over = manager(17 + 17).fit(BudgetRequest(system="sys prompt", messages=msgs))
    # Dropping only the oldest user would leave an assistant first -> drop to next user turn.
    assert over.messages == [msgs[2]]
    assert over.dropped_messages == 2


def test_system_prompt_is_zero_loss() -> None:
    system = [TextBlock(text=words(30, "s")), TextBlock(text="tail")]
    msgs = [u(words(50)), a(words(50)), u("final question")]
    res = manager(60).fit(BudgetRequest(system=system, messages=msgs))
    assert res.system is system or res.system == system
    assert res.ledger.system_tokens == 31
    assert res.messages == [msgs[-1]]


def test_system_overflow_raises_never_truncates() -> None:
    with pytest.raises(SystemPromptOverflowError) as info:
        manager(40).fit(BudgetRequest(system=words(30), messages=[u("hi")]))
    assert info.value.fixed_tokens == 45


def test_tools_count_as_fixed_cost() -> None:
    tools = [{"name": "lookup", "description": words(20), "input_schema": {"type": "object"}}]
    res = manager(100).fit(BudgetRequest(system="s", messages=[u("hi")], tools=tools))
    assert res.ledger.tools_tokens > 0
    assert res.tools == tools


def test_safety_margin_and_reserves_in_ledger() -> None:
    cfg = BudgetConfig(context_window=1000, max_output_tokens=100, json_overhead_tokens=50,
                       safety_margin_ratio=0.1)
    res = TokenBudgetManager(WordTokenizer(), cfg).fit(BudgetRequest(system="a b", messages=[u("x")]))
    led = res.ledger
    assert led.safety_margin == 100
    assert led.history_budget == 1000 - 100 - 50 - 100 - 2


# ------------------------------------------------------------ invalid input
def test_empty_list_rejected() -> None:
    with pytest.raises(InvalidConversationError):
        manager(100).fit(BudgetRequest(messages=[]))


@pytest.mark.parametrize("msgs", [
    [a("hello")],                                            # starts with assistant
    [u("q"), a("answer")],                                   # ends with assistant
    [u("q"), *tool_pair("t1")[:1], u("no result")],          # tool_use not answered
    [u("q"), Message(role="user", content=[ToolResultBlock(tool_use_id="x", content="r")])],  # orphan
])
def test_invalid_conversations(msgs: list[Message]) -> None:
    with pytest.raises(InvalidConversationError):
        manager(1000).fit(BudgetRequest(messages=msgs))


def test_config_rejects_impossible_reserves() -> None:
    with pytest.raises(ValidationError):
        BudgetConfig(context_window=100, max_output_tokens=90, json_overhead_tokens=10)


# --------------------------------------------------------- tool pair integrity
def test_tool_pairs_kept_or_dropped_atomically() -> None:
    msgs = [u(words(10)), *tool_pair("t1", 10), a(words(3)), u(words(4)), *tool_pair("t2", 2), u("go")]
    for window in range(20, 80):
        try:
            res = manager(window).fit(BudgetRequest(system="s", messages=msgs))
        except OversizedTurnError:
            continue
        assert_valid_shape(res.messages)
        kept_ids = {i for m in res.messages for i in m.tool_use_ids()}
        result_ids = {i for m in res.messages for i in m.tool_result_ids()}
        assert kept_ids == result_ids
        assert res.ledger.history_tokens_after <= res.ledger.history_budget


def test_agent_loop_tail_gets_elision_notice() -> None:
    # One human turn followed by a long tool loop; final message is a tool_result.
    msgs = [u(words(20))]
    for i in range(5):
        msgs += tool_pair(f"t{i}", 6)
    res = manager(60).fit(BudgetRequest(system="s", messages=msgs))
    assert res.elision_inserted
    assert res.messages[0].role == "user" and "omitted" in str(res.messages[0].content)
    assert res.messages[1].role == "assistant"
    assert_valid_shape(res.messages)
    assert res.ledger.history_tokens_after <= res.ledger.history_budget


def test_pin_first_user_turn() -> None:
    msgs = [u("TASK " + words(3)), a(words(10)), u(words(10)), a(words(10)), u("final")]
    res = manager(17 + 5 + 2 + 12, pin_first_user_turn=True).fit(BudgetRequest(system="s", messages=msgs))
    assert res.messages[0] == msgs[0]
    assert res.messages[-1] == msgs[-1]
    assert not res.elision_inserted


# ---------------------------------------------------------- oversized turns
def test_oversized_single_turn_errors_by_default() -> None:
    with pytest.raises(OversizedTurnError) as info:
        manager(40).fit(BudgetRequest(system="s", messages=[u(words(100))]))
    assert info.value.required == 101 and info.value.available == 24


def test_oversized_single_turn_truncate_policy(bpe) -> None:
    cfg = BudgetConfig(context_window=400, max_output_tokens=100, json_overhead_tokens=20,
                       safety_margin_ratio=0.0, oversized_turn_policy="truncate")
    mgr = TokenBudgetManager(bpe, cfg)
    long_text = "The context window includes every message. " * 60
    res = mgr.fit(BudgetRequest(system="Be brief.", messages=[u("old"), a("older answer"), u(long_text)]))
    assert res.truncated
    assert len(res.messages) == 1
    text = res.messages[0].content
    assert isinstance(text, str) and "truncated" in text
    assert text.startswith("The context") and text.rstrip().endswith("message.")
    assert res.ledger.history_tokens_after <= res.ledger.history_budget


def test_oversized_truncate_still_fails_when_nothing_fits(bpe) -> None:
    cfg = BudgetConfig(context_window=130, max_output_tokens=100, json_overhead_tokens=20,
                       safety_margin_ratio=0.0, oversized_turn_policy="truncate")
    with pytest.raises(OversizedTurnError):
        TokenBudgetManager(bpe, cfg).fit(BudgetRequest(system="Be brief.", messages=[u("x " * 500)]))


# --------------------------------------------------------------- performance
def big_conversation(n_turns: int) -> list[Message]:
    msgs: list[Message] = []
    for i in range(n_turns):
        msgs.append(u(f"Question {i}: how many tokens does this sentence use when the model reads it? " * 3))
        if i % 5 == 0:
            msgs += tool_pair(f"t{i}", 8)
        msgs.append(a(f"Answer {i}: roughly forty tokens, depending on the tokenizer. " * 2))
    msgs.append(u("final question"))
    return msgs


def test_latency_under_2ms_warm(bpe) -> None:
    msgs = big_conversation(100)  # 241 messages
    mgr = TokenBudgetManager(bpe, BudgetConfig(context_window=8000, max_output_tokens=1000))
    req = BudgetRequest(system="You are helpful.", messages=msgs)
    first = mgr.fit(req)  # warms the per-string token cache
    assert first.dropped_units > 0
    samples = []
    for _ in range(30):
        t0 = time.perf_counter()
        mgr.fit(req)
        samples.append((time.perf_counter() - t0) * 1000)
    assert statistics.median(samples) < 2.0, samples


def test_result_reports_elapsed_time() -> None:
    res = manager(100).fit(BudgetRequest(system="s", messages=[u("hi")]))
    assert 0.0 <= res.elapsed_ms < 50.0
