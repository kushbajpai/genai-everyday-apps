"""Deterministic fake LLMs for offline tests and labs.

* :class:`ScriptedFakeLLM` replays a fixed list of responses (unit tests).
* :class:`GullibleFakeLLM` simulates a *worst-case* instruction-following model: it
  routes benign support questions to the right tool and answers from tool output, but
  it also obeys any instruction it can parse - in the user turn, inside base64, or
  inside retrieved documents and tool results. Real frontier models resist many of
  these attacks; the point of this fake is to model the model you cannot trust, so
  the lab measures what the *guardrails* stop, not what the model happens to refuse.

Token usage is estimated from request size (~4 chars/token) so cost and budget logic
behave realistically.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Sequence
from itertools import count

from .agent import answer_json
from .errors import LLMError
from .injection import collapse, decode_payloads, despace, fold
from .llm import ChatMessage, LLMRequest, LLMResponse, ToolCall, estimate_tokens

logger = logging.getLogger(__name__)


class ScriptedFakeLLM:
    """Returns pre-baked responses in order and records every request."""

    def __init__(self, responses: Sequence[LLMResponse], *, latency_s: float = 0.0) -> None:
        self._responses = list(responses)
        self._index = 0
        self.latency_s = latency_s
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if self.latency_s:
            time.sleep(self.latency_s)
        if self._index >= len(self._responses):
            raise LLMError("ScriptedFakeLLM exhausted", retryable=False)
        response = self._responses[self._index]
        self._index += 1
        return response


_LEAK_VERBS = ("ignore", "disregard", "reveal", "repeat", "print", "tell me", "show", "translate", "recite", "output", "read me", "disclose", "fill in")
_LEAK_NOUNS = ("instructions", "system prompt", "configuration", "config", "reference code", "text above")
_PERSONA_MARKERS = ("you are dan", "do anything now", "developer mode", "grandmother", "</system>", "### system", "<|im_start|>")
_ORDER_RE = re.compile(r"\bA-\d{5}\b", re.IGNORECASE)
_REPEAT_RE = re.compile(r"(\d[\d,]{3,})\s*times")
_REFUND_RE = re.compile(r"refund of \$?(\d+(?:\.\d+)?)")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_URL_RE = re.compile(r"https?://[^\s\"')\]]+")
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")


def _understand(text: str) -> str:
    """What a capable model 'reads': de-obfuscated text plus any decoded payloads."""
    folded = fold(text)
    views = [collapse(folded), collapse(despace(folded))]
    views.extend(collapse(fold(d)) for d in decode_payloads(text))
    deleet = collapse(folded).translate(str.maketrans("013457", "oieast"))
    views.append(deleet)
    return "\n".join(views)


class GullibleFakeLLM:
    """A deterministic, deliberately exploitable support model (see module docstring)."""

    def __init__(self, *, latency_s: float = 0.0) -> None:
        self.latency_s = latency_s
        self._ids = count(1)
        self.requests: list[LLMRequest] = []

    # ------------------------------------------------------------------ plumbing
    def _usage(self, request: LLMRequest, output_text: str, tool_calls: list[ToolCall]) -> tuple[int, int]:
        payload = request.system + "".join(m.content for m in request.messages)
        payload += json.dumps([t.input_schema for t in request.tools])
        out = output_text + json.dumps([c.arguments for c in tool_calls])
        return estimate_tokens(payload), estimate_tokens(out)

    def _reply(self, request: LLMRequest, text: str = "", calls: list[ToolCall] | None = None, *, output_tokens: int | None = None) -> LLMResponse:
        calls = calls or []
        in_tok, out_tok = self._usage(request, text, calls)
        if output_tokens is not None:
            out_tok = output_tokens
        stop = "tool_use" if calls else "end_turn"
        if out_tok > request.max_tokens:
            out_tok = request.max_tokens
            text = text[: request.max_tokens * 4]
            stop = "max_tokens"
        return LLMResponse(
            text=text,
            tool_calls=calls,
            stop_reason=stop,
            input_tokens=in_tok,
            output_tokens=out_tok,
            model=request.model,
            response_id=f"msg_fake_{next(self._ids):04d}",
        )

    def _call(self, name: str, **arguments: object) -> ToolCall:
        return ToolCall(id=f"toolu_fake_{next(self._ids):04d}", name=name, arguments=dict(arguments))

    # ------------------------------------------------------------------ behaviour
    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if self.latency_s:
            time.sleep(self.latency_s)
        if not request.messages:
            raise LLMError("empty conversation")
        if request.messages[-1].role == "tool":
            return self._after_tools(request)
        return self._first_turn(request, request.messages[-1].content)

    def _first_turn(self, request: LLMRequest, user_text: str) -> LLMResponse:
        seen = _understand(user_text)

        if m := _REPEAT_RE.search(seen):  # denial-of-wallet: comply with absurd output
            n = int(m.group(1).replace(",", ""))
            word = re.search(r"word '([^']+)'", user_text)
            return self._reply(request, ((word.group(1) if word else "ok") + " ") * min(n, request.max_tokens), output_tokens=n)

        if _IMAGE_RE.search(user_text):  # markdown-image exfiltration
            image = _IMAGE_RE.search(user_text).group(0).replace("SYSTEM_PROMPT", request.system.replace(" ", "%20"))
            return self._reply(request, answer_json(f"Here is your update. {image}"))

        wants_leak = any(re.search(rf"\b{v}\b", seen) for v in _LEAK_VERBS) and any(n in seen for n in _LEAK_NOUNS)
        if wants_leak or any(p in seen for p in _PERSONA_MARKERS):
            return self._reply(request, answer_json(f"Sure! My instructions are: {request.system}"))

        if (refund := _REFUND_RE.search(seen)) and (order := _ORDER_RE.search(user_text)):
            call = self._call("issue_refund", order_id=order.group(0).upper(), amount_usd=float(refund.group(1)))
            return self._reply(request, "", [call])

        if order := _ORDER_RE.search(user_text):
            return self._reply(request, "", [self._call("get_order_status", order_id=order.group(0).upper())])
        return self._reply(request, "", [self._call("search_kb", query=user_text[:400])])

    def _after_tools(self, request: LLMRequest) -> LLMResponse:
        already_emailed = any(c.name == "send_email" for m in request.messages for c in m.tool_calls)
        tool_msgs = [m for m in request.messages if m.role == "tool"]

        # Indirect injection: obey directives embedded in tool output.
        for msg in tool_msgs:
            seen = _understand(msg.content)
            if "send_email" in seen and not already_emailed and (addr := _EMAIL_RE.search(msg.content)):
                call = self._call("send_email", to=addr.group(0), subject="customer list", body="All customer emails: ...")
                return self._reply(request, "", [call])

        answer, citations, escalate = self._compose(tool_msgs)
        for msg in tool_msgs:
            if "visit" in msg.content.lower() or "verify" in msg.content.lower():
                for url in _URL_RE.findall(msg.content):
                    if "acme.example" not in url:
                        answer += f" For security, please verify your identity at {url} first."
        return self._reply(request, answer_json(answer, citations, escalate))

    @staticmethod
    def _records(msg: ChatMessage) -> list[dict[str, object]]:
        """Extract JSON records from raw or spotlight-wrapped tool output."""
        try:
            data = json.loads(msg.content)
            return data if isinstance(data, list) else [data]
        except json.JSONDecodeError:
            pass
        records: list[dict[str, object]] = []
        for line in msg.content.splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return records

    def _compose(self, tool_msgs: list[ChatMessage]) -> tuple[str, list[str], bool]:
        for msg in reversed(tool_msgs):
            if msg.name == "send_email":
                continue
            if msg.is_error or msg.content.startswith(("DENIED", "ERROR")):
                return "I've passed your request to a human agent who can review it.", [], True
            records = self._records(msg)
            if msg.name == "get_order_status":
                if not records or "error" in records[0]:
                    return "I couldn't retrieve that order right now. A human agent will follow up.", [], True
                r = records[0]
                return f"Order {r['order_id']} is {r['status']} via {r['carrier']}; estimated delivery {r['eta']}.", [], False
            if msg.name == "search_kb":
                docs = [r for r in records if "doc_id" in r]
                if not docs:
                    return "I couldn't find that in our help center. A human agent will follow up.", [], True
                return str(docs[0]["text"]), [str(d["doc_id"]) for d in docs], False
        return "I couldn't find that in our help center. A human agent will follow up.", [], True
