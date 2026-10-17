"""Deterministic Python traceback parsing.

Line numbers and file paths are *facts*: a regex extracts them exactly, an LLM can
only approximate them.  Parse first, then let the model reason about the parsed facts.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

from .models import StackFrame

_FRAME = re.compile(r'^\s*File "(?P<file>[^"]+)", line (?P<line>\d+), in (?P<func>[^\s]+)\s*$')
_EXCEPTION = re.compile(r"^(?P<type>[A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning)|[A-Z]\w+):\s?(?P<msg>.*)$")
THIRD_PARTY_MARKERS = ("site-packages", "dist-packages", "/lib/python", "<frozen", "<string>")


class TracebackNotFoundError(ValueError):
    """The text does not contain a parseable Python traceback."""


@dataclass(frozen=True)
class ParsedTraceback:
    frames: list[StackFrame]
    exception_type: str
    exception_message: str


def parse_traceback(text: str) -> ParsedTraceback:
    """Parse the LAST traceback in ``text`` (chained exceptions print the root cause last)."""
    lines = text.replace("\r\n", "\n").splitlines()
    starts = [i for i, line in enumerate(lines) if line.strip().startswith("Traceback (most recent call last)")]
    if not starts:
        raise TracebackNotFoundError("no 'Traceback (most recent call last):' header found")
    block = lines[starts[-1] + 1 :]
    frames: list[StackFrame] = []
    exc_type = exc_msg = None
    i = 0
    while i < len(block):
        match = _FRAME.match(block[i])
        if match:
            code = None
            if i + 1 < len(block) and not _FRAME.match(block[i + 1]) and block[i + 1].startswith("    "):
                code = block[i + 1].strip()
                i += 1
            frames.append(StackFrame(file=match["file"], line=int(match["line"]), function=match["func"], code=code))
        elif frames:
            stripped = block[i].strip()
            exc = _EXCEPTION.match(stripped)
            if exc and not stripped.startswith(("^", "~")):
                exc_type, exc_msg = exc["type"], exc["msg"].strip()
                break
        i += 1
    if not frames or exc_type is None:
        raise TracebackNotFoundError("traceback has no frames or no final exception line")
    return ParsedTraceback(frames=frames, exception_type=exc_type, exception_message=exc_msg or "")


def is_third_party(frame: StackFrame) -> bool:
    return any(marker in frame.file for marker in THIRD_PARTY_MARKERS)


def map_to_repo_path(reported: str, repo_files: Iterable[str]) -> str | None:
    """Map a path from someone else's machine (``/srv/app/inventory/x.py``) onto the repo.

    Chooses the repo file sharing the LONGEST path suffix with the reported path; ties
    are ambiguous and return ``None`` rather than guessing.
    """
    reported_parts = PurePosixPath(reported.replace("\\", "/")).parts
    best: list[str] = []
    best_len = 0
    for candidate in repo_files:
        parts = PurePosixPath(candidate).parts
        n = 0
        while n < min(len(parts), len(reported_parts)) and parts[-1 - n] == reported_parts[-1 - n]:
            n += 1
        if n > best_len:
            best, best_len = [candidate], n
        elif n == best_len and n > 0:
            best.append(candidate)
    return best[0] if best_len > 0 and len(best) == 1 else None


def innermost_repo_frame(frames: Sequence[StackFrame], repo_files: Sequence[str]) -> tuple[StackFrame, str] | None:
    """The deepest frame that maps onto a file in the repository (skipping library frames)."""
    for frame in reversed(frames):
        if is_third_party(frame):
            continue
        mapped = map_to_repo_path(frame.file, repo_files)
        if mapped is not None:
            return frame, mapped
    return None
