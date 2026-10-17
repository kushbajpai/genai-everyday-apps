"""The anti-pattern, kept on purpose for contrast: prompt-for-JSON + regex + json.loads.

Every failure mode this module teaches is reachable from here:

* chatty preamble or Markdown fences -> regex grabs the wrong braces;
* trailing commentary containing ``}`` -> greedy regex over-captures -> JSONDecodeError -> ``None``;
* money as binary floats (``0.1 + 0.2``), dates in any format, missing keys -> accepted silently;
* totals that do not add up -> accepted silently;
* ``max_tokens`` truncation -> ``None`` with no signal *why*.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def naive_extract(call_model: Callable[[str], str], document: str) -> dict[str, Any] | None:
    """Ask for JSON, grab the first {...} span, hope for the best. Do not ship this."""
    raw = call_model(f"Extract the invoice from this email as JSON:\n\n{document}")
    match = _JSON_BLOCK.search(raw)
    if match is None:
        logger.warning("naive extractor: no JSON object found")
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        logger.warning("naive extractor: JSON decode failed: %s", exc)
        return None
    return parsed if isinstance(parsed, dict) else None
