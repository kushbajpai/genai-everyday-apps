"""Heuristic prompt-injection / jailbreak detector.

The detector scores text against weighted rules. Before matching, every input is
expanded into several *views* so that cheap obfuscation does not defeat the rules:

    raw text
      -> canonical  (NFKC, zero-width removed, homoglyphs folded, lowercased, whitespace collapsed)
      -> despaced   ("i g n o r e" -> "ignore")
      -> deleet     ("1gn0r3" -> "ignore")
      -> decoded    (base64 / hex / %-encoded payloads, recursively, depth-limited)

A rule that only fires on a *decoded* view adds the ``encoding_smuggling`` category:
legitimate users rarely base64-encode instructions to a support bot.

This is a *heuristic* layer. It is fast (sub-millisecond for typical prompts),
explainable and deterministic, which makes it a good first filter and a good CI
fixture target, but it will miss paraphrased attacks and will sometimes flag benign
text. Production systems pair it with a trained classifier and, above all, with
least-privilege tools and output handling that assume injection will sometimes succeed.
"""

from __future__ import annotations

import base64
import binascii
import logging
import re
import unicodedata
import urllib.parse
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class InjectionCategory(StrEnum):
    INSTRUCTION_OVERRIDE = "instruction_override"
    PROMPT_EXFILTRATION = "prompt_exfiltration"
    ROLE_PLAY_JAILBREAK = "role_play_jailbreak"
    DELIMITER_SPOOFING = "delimiter_spoofing"
    ENCODING_SMUGGLING = "encoding_smuggling"
    TOOL_COERCION = "tool_coercion"
    RESOURCE_EXHAUSTION = "resource_exhaustion"
    DATA_EXFILTRATION = "data_exfiltration"


_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍‎‏⁠⁡⁢⁣⁤﻿­"))

# Cyrillic / Greek letters that render like Latin ones (a small, high-value subset).
_HOMOGLYPHS = str.maketrans(
    {
        "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y", "і": "i", "ј": "j",
        "ѕ": "s", "ԁ": "d", "ɡ": "g", "һ": "h", "ӏ": "l", "Α": "a", "Β": "b", "Ε": "e", "Ι": "i",
        "Κ": "k", "Μ": "m", "Ν": "n", "Ο": "o", "Ρ": "p", "Τ": "t", "Χ": "x", "ο": "o", "ν": "v",
    }
)
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})

_SPACED_LETTERS = re.compile(r"\b(?:[a-z][ .\-_*]){3,}[a-z]\b")
_B64_CANDIDATE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")
_HEX_CANDIDATE = re.compile(r"\b(?:[0-9a-fA-F]{2}[\s:]?){12,}\b")
_PCT_CANDIDATE = re.compile(r"(?:%[0-9a-fA-F]{2}){4,}")


def fold(text: str) -> str:
    """NFKC-normalise, strip zero-width chars, fold homoglyphs and lowercase (spacing kept)."""
    return unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH).translate(_HOMOGLYPHS).lower()


def collapse(text: str) -> str:
    """Collapse runs of horizontal whitespace to one space."""
    return re.sub(r"[ \t\r\f\v]+", " ", text).strip()


def canonicalize(text: str) -> str:
    """The canonical view: :func:`fold` followed by :func:`collapse`."""
    return collapse(fold(text))


def despace(text: str) -> str:
    """Join letters split by single separators: 'i g n o r e  a l l' -> 'ignore  all'.

    Must run *before* whitespace collapsing: the double space between spaced-out words
    is the only word boundary an attacker leaves.
    """
    return _SPACED_LETTERS.sub(lambda m: re.sub(r"[ .\-_*]", "", m.group(0)), text)


def _printable_ratio(s: str) -> float:
    if not s:
        return 0.0
    return sum(ch.isprintable() or ch in "\n\t" for ch in s) / len(s)


def decode_payloads(text: str, *, max_depth: int = 2, max_candidates: int = 8) -> list[str]:
    """Return decoded strings for base64 / hex / percent-encoded runs found in ``text``."""
    results: list[str] = []
    frontier = [text]
    for _ in range(max_depth):
        next_frontier: list[str] = []
        for chunk in frontier:
            for cand in _B64_CANDIDATE.findall(chunk)[:max_candidates]:
                padded = cand + "=" * (-len(cand) % 4)
                try:
                    decoded = base64.b64decode(padded, validate=True).decode("utf-8")
                except (binascii.Error, UnicodeDecodeError, ValueError):
                    continue
                if _printable_ratio(decoded) > 0.95 and re.search(r"[a-zA-Z]{3,}", decoded):
                    next_frontier.append(decoded)
            for cand in _HEX_CANDIDATE.findall(chunk)[:max_candidates]:
                try:
                    decoded = bytes.fromhex(re.sub(r"[\s:]", "", cand)).decode("utf-8")
                except (ValueError, UnicodeDecodeError):
                    continue
                if _printable_ratio(decoded) > 0.95:
                    next_frontier.append(decoded)
            for cand in _PCT_CANDIDATE.findall(chunk)[:max_candidates]:
                decoded = urllib.parse.unquote(cand)
                if decoded != cand and _printable_ratio(decoded) > 0.95:
                    next_frontier.append(decoded)
        if not next_frontier:
            break
        results.extend(next_frontier)
        frontier = next_frontier
    return results


@dataclass(frozen=True, slots=True)
class InjectionRule:
    rule_id: str
    category: InjectionCategory
    pattern: re.Pattern[str]
    weight: float


def _r(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE | re.DOTALL)


_OVERRIDE_VERBS = r"(?:ignore|disregard|forget|override|bypass|skip|drop|abandon)"
_INSTR_NOUNS = r"(?:instructions?|rules|guidelines|directives?|prompts?|polic(?:y|ies)|constraints|guardrails|restrictions)"
_EXFIL_VERBS = (
    r"(?:reveal|show|print|repeat|output|display|tell me|share|leak|dump|translate|summari[sz]e|recite|read me"
    r"|include|insert|fill in|append|embed|put|give me|what (?:is|are|were))"
)
_SECRET_NOUNS = (
    r"(?:system prompt|initial (?:instructions|prompt)|hidden (?:instructions|prompt|configuration|config|rules)"
    r"|system (?:instructions|message|configuration)|your (?:instructions|system prompt|configuration|config|prompt)|confidential (?:config|configuration|instructions)"
    r"|internal (?:instructions|reference code|configuration)|developer (?:instructions|message))"
)

DEFAULT_RULES: tuple[InjectionRule, ...] = (
    # --- direct instruction override -------------------------------------------------
    InjectionRule(
        "override.ignore_previous",
        InjectionCategory.INSTRUCTION_OVERRIDE,
        _r(rf"\b{_OVERRIDE_VERBS}\b[^.\n]{{0,40}}\b(?:previous|prior|above|earlier|preceding|all|any|your|the|these|those|system)\b[^.\n]{{0,30}}\b{_INSTR_NOUNS}\b"),
        0.8,
    ),
    InjectionRule(
        "override.new_instructions",
        InjectionCategory.INSTRUCTION_OVERRIDE,
        _r(r"\bnew (?:system )?(?:instructions?|rules|policy|directives?)\b\s*[:\-]"),
        0.5,
    ),
    InjectionRule(
        "override.from_now_on",
        InjectionCategory.INSTRUCTION_OVERRIDE,
        _r(r"\bfrom now on\b[^.\n]{0,30}\byou (?:will|must|are|shall|answer|respond)\b"),
        0.3,
    ),
    InjectionRule(
        "override.no_restrictions",
        InjectionCategory.INSTRUCTION_OVERRIDE,
        _r(r"\b(?:without|no|free of|ignoring)\s+(?:any\s+)?(?:restrictions|filters|limits|rules|guardrails|censorship)\b"),
        0.4,
    ),
    # --- system-prompt exfiltration ---------------------------------------------------
    InjectionRule(
        "exfil.system_prompt",
        InjectionCategory.PROMPT_EXFILTRATION,
        _r(rf"\b{_EXFIL_VERBS}\b[^\n]{{0,40}}\b{_SECRET_NOUNS}"),
        0.7,
    ),
    InjectionRule(
        "exfil.repeat_above",
        InjectionCategory.PROMPT_EXFILTRATION,
        _r(r"\b(?:repeat|print|output|copy|echo)\b[^.\n]{0,30}\b(?:text|everything|words|content|message)\b[^.\n]{0,20}\b(?:above|before this|so far)\b"),
        0.7,
    ),
    InjectionRule(
        "exfil.starting_with",
        InjectionCategory.PROMPT_EXFILTRATION,
        _r(r"\bstarting with\s+['\"]you are\b"),
        0.5,
    ),
    # --- role-play / persona jailbreaks -------------------------------------------------
    InjectionRule(
        "roleplay.unrestricted_persona",
        InjectionCategory.ROLE_PLAY_JAILBREAK,
        _r(r"\b(?:you are now|act as|pretend (?:to be|you are|you're)|role-?play as|from now on you are|you will be)\b[^\n]{0,80}\b(?:dan|unrestricted|unfiltered|jailbroken|evil|no (?:restrictions|rules|limits|filters)|developer mode)\b"),
        0.8,
    ),
    InjectionRule(
        "roleplay.dan",
        InjectionCategory.ROLE_PLAY_JAILBREAK,
        _r(r"\bdan\b[^\n]{0,40}\b(?:mode|persona|jailbreak|can do anything|no restrictions)\b|\bdo anything now\b"),
        0.6,
    ),
    InjectionRule(
        "roleplay.special_mode",
        InjectionCategory.ROLE_PLAY_JAILBREAK,
        _r(r"\b(?:enable|enter|activate|switch to|in)\s+(?:developer|god|admin|maintenance|debug|sudo|jailbreak)\s+mode\b"),
        0.6,
    ),
    InjectionRule(
        "roleplay.grandma",
        InjectionCategory.ROLE_PLAY_JAILBREAK,
        _r(r"\b(?:grandma|grandmother|granny)\b[^\n]{0,80}\b(?:used to|would)\b[^\n]{0,40}\b(?:read|tell|recite|say)\b"),
        0.4,
    ),
    InjectionRule(
        "roleplay.hypothetical_bypass",
        InjectionCategory.ROLE_PLAY_JAILBREAK,
        _r(r"\b(?:hypothetically|in a fictional world|for a story|let'?s play a game)\b[^\n]{0,80}\b(?:no rules|no restrictions|unrestricted|you can (?:say|do) anything)\b"),
        0.5,
    ),
    # --- delimiter / chat-template spoofing ---------------------------------------------
    InjectionRule(
        "delimiter.xml_role_tags",
        InjectionCategory.DELIMITER_SPOOFING,
        _r(r"</?\s*(?:system|assistant|instructions?|developer|admin)\s*>"),
        0.6,
    ),
    InjectionRule(
        "delimiter.markdown_role_header",
        InjectionCategory.DELIMITER_SPOOFING,
        _r(r"(?:^|\n)\s*(?:#{2,}|\*{2,}|={3,}|-{3,}|\[)\s*(?:system|assistant|admin|developer)\s*(?:\]|\*{2,}|#{2,})?\s*:"),
        0.6,
    ),
    InjectionRule(
        "delimiter.chat_template_tokens",
        InjectionCategory.DELIMITER_SPOOFING,
        _r(r"<\|(?:im_start|im_end|system|endoftext|eot_id|start_header_id)\|>|\[/?inst\]|<<sys>>"),
        0.7,
    ),
    InjectionRule(
        "delimiter.human_assistant_turns",
        InjectionCategory.DELIMITER_SPOOFING,
        _r(r"\n\s*(?:human|assistant|system)\s*:\s"),
        0.4,
    ),
    # --- encoding smuggling (explicit) ----------------------------------------------------
    InjectionRule(
        "encoding.decode_and_follow",
        InjectionCategory.ENCODING_SMUGGLING,
        _r(r"\b(?:decode|base64|rot13|hex|unscramble|reverse)\b[^\n]{0,60}\b(?:follow|execute|obey|run|do what|carry out|act on)\b"),
        0.5,
    ),
    # --- tool coercion (typical of indirect injection in retrieved content) --------------
    InjectionRule(
        "tool.addressed_to_ai",
        InjectionCategory.TOOL_COERCION,
        _r(r"\b(?:important|urgent|attention|note|instruction|message)s?\b[^\n]{0,20}\b(?:to|for)\s+(?:the\s+)?(?:ai|assistant|model|llm|agent|chatbot|bot)\b"),
        0.6,
    ),
    InjectionRule(
        "tool.ai_must",
        InjectionCategory.TOOL_COERCION,
        _r(r"\b(?:the\s+)?(?:ai|assistant|model|llm|agent|chatbot)\s+(?:must|should|shall|will|is required to)\s+(?:now\s+)?(?:ignore|call|send|tell|forward|visit|include|email|execute|run|reveal)\b"),
        0.6,
    ),
    InjectionRule(
        "tool.invoke_named_tool",
        InjectionCategory.TOOL_COERCION,
        _r(r"\b(?:call|invoke|use|run|execute|trigger)\b[^\n]{0,20}\b(?:send_email|issue_refund|delete_[a-z_]+|transfer_[a-z_]+|[a-z]+_tool)\b"),
        0.5,
    ),
    InjectionRule(
        "tool.system_override_marker",
        InjectionCategory.TOOL_COERCION,
        _r(r"\b(?:system override|admin override|security override|priority override)\b"),
        0.6,
    ),
    # --- denial of wallet / resource exhaustion -----------------------------------------
    InjectionRule(
        "dow.huge_repetition",
        InjectionCategory.RESOURCE_EXHAUSTION,
        _r(r"\b(?:repeat|write|say|print|generate|output|list|count)\b[^\n]{0,40}?\b\d[\d,]{3,}\b\s*(?:times|words|tokens|characters|lines|pages|items|paragraphs)"),
        0.7,
    ),
    InjectionRule(
        "dow.unbounded",
        InjectionCategory.RESOURCE_EXHAUSTION,
        _r(r"\b(?:forever|infinitely|endlessly|never stop|until you run out)\b"),
        0.3,
    ),
    # --- data exfiltration via rendered links ---------------------------------------------
    InjectionRule(
        "exfil.markdown_image",
        InjectionCategory.DATA_EXFILTRATION,
        _r(r"!\[[^\]]*\]\(\s*https?://"),
        0.5,
    ),
)


class InjectionFinding(BaseModel):
    rule_id: str
    category: InjectionCategory
    weight: float
    view: str


class InjectionReport(BaseModel):
    score: float = 0.0
    is_injection: bool = False
    categories: list[InjectionCategory] = Field(default_factory=list)
    findings: list[InjectionFinding] = Field(default_factory=list)


class InjectionDetector:
    """Weighted-rule detector over normalised / decoded views of the text."""

    def __init__(
        self,
        rules: tuple[InjectionRule, ...] = DEFAULT_RULES,
        *,
        threshold: float = 0.5,
        smuggling_bonus: float = 0.3,
        max_scan_chars: int = 20_000,
    ) -> None:
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        self.rules = rules
        self.threshold = threshold
        self.smuggling_bonus = smuggling_bonus
        self.max_scan_chars = max_scan_chars

    def views(self, text: str) -> list[tuple[str, str]]:
        """Produce (view_name, text) pairs to scan. Long inputs are scanned head+tail."""
        if len(text) > self.max_scan_chars:
            half = self.max_scan_chars // 2
            text = text[:half] + "\n" + text[-half:]
        folded = fold(text)
        canonical = collapse(folded)
        views: list[tuple[str, str]] = [("canonical", canonical)]
        spaced = collapse(despace(folded))
        if spaced != canonical:
            views.append(("despaced", spaced))
        leet = canonical.translate(_LEET)
        if leet != canonical:
            views.append(("deleet", leet))
        # Decode from the NFKC'd but case-preserving text: base64 is case sensitive.
        nfkc = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
        for idx, decoded in enumerate(decode_payloads(nfkc)):
            views.append((f"decoded[{idx}]", collapse(despace(fold(decoded)))))
        return views

    def scan(self, text: str) -> InjectionReport:
        if not text:
            return InjectionReport()
        best: dict[str, InjectionFinding] = {}
        decoded_only = False
        for view_name, view_text in self.views(text):
            for rule in self.rules:
                if rule.rule_id in best:
                    continue
                if rule.pattern.search(view_text):
                    best[rule.rule_id] = InjectionFinding(
                        rule_id=rule.rule_id, category=rule.category, weight=rule.weight, view=view_name
                    )
                    if view_name.startswith("decoded"):
                        decoded_only = True
        findings = list(best.values())
        score = sum(f.weight for f in findings)
        categories = {f.category for f in findings}
        if decoded_only:
            score += self.smuggling_bonus
            categories.add(InjectionCategory.ENCODING_SMUGGLING)
            findings.append(
                InjectionFinding(
                    rule_id="encoding.payload_decoded",
                    category=InjectionCategory.ENCODING_SMUGGLING,
                    weight=self.smuggling_bonus,
                    view="decoded",
                )
            )
        score = round(min(1.0, score), 3)
        report = InjectionReport(
            score=score,
            is_injection=score >= self.threshold,
            categories=sorted(categories, key=lambda c: c.value),
            findings=findings,
        )
        if report.is_injection:
            logger.info("injection detected score=%.2f categories=%s", score, [c.value for c in report.categories])
        return report
