"""Read-only, root-confined access to a source repository.

Every path a model hands us is hostile until proven otherwise.  The reader:

* rejects absolute paths, drive letters and NUL bytes outright;
* resolves symlinks and ``..`` and then checks containment with ``Path.is_relative_to``
  (string-prefix checks are the classic bug: ``/srv/repo-evil`` starts with ``/srv/repo``);
* refuses secret-looking files (``.env``, keys) and VCS internals;
* caps bytes read and refuses binary files.
"""

from __future__ import annotations

import fnmatch
import logging
import re
from pathlib import Path, PurePosixPath

from pydantic import BaseModel

logger = logging.getLogger(__name__)

DENIED_PARTS = frozenset({".git", ".hg", ".svn", "__pycache__", ".venv", "node_modules", ".mypy_cache"})
DENIED_NAME_PATTERNS = (".env", ".env.*", "*.pem", "*.key", "id_rsa*", "*.sqlite", "*.db")


class RepoAccessError(Exception):
    """A path was outside the root, denied by policy, missing, binary or too large."""


class FileSlice(BaseModel):
    path: str
    start_line: int
    end_line: int
    total_lines: int
    content: str
    numbered: str


class FileList(BaseModel):
    files: list[str]
    truncated: bool


class SearchMatch(BaseModel):
    path: str
    line: int
    text: str


class SearchResult(BaseModel):
    pattern: str
    matches: list[SearchMatch]
    truncated: bool


class RepoReader:
    def __init__(self, root: Path, *, max_file_bytes: int = 256_000) -> None:
        resolved = Path(root).resolve()
        if not resolved.is_dir():
            raise NotADirectoryError(f"repository root is not a directory: {resolved}")
        self._root = resolved
        self._max_file_bytes = max_file_bytes

    @property
    def root(self) -> Path:
        return self._root

    def _is_denied(self, rel: PurePosixPath) -> bool:
        if any(part in DENIED_PARTS for part in rel.parts):
            return True
        return any(fnmatch.fnmatch(rel.name, pattern) for pattern in DENIED_NAME_PATTERNS)

    def resolve(self, relative_path: str) -> Path:
        """Map a model-supplied relative path to a real file inside the root, or raise."""
        if not relative_path or "\x00" in relative_path:
            raise RepoAccessError("path must be a non-empty string without NUL bytes")
        posix = PurePosixPath(relative_path.replace("\\", "/"))
        if posix.is_absolute() or re.match(r"^[A-Za-z]:", relative_path):
            raise RepoAccessError(f"absolute paths are not allowed: {relative_path!r}")
        candidate = (self._root / posix).resolve()
        if not candidate.is_relative_to(self._root):
            raise RepoAccessError(f"path escapes the repository root: {relative_path!r}")
        rel = PurePosixPath(candidate.relative_to(self._root).as_posix())
        if self._is_denied(rel):
            raise RepoAccessError(f"access to {rel.as_posix()!r} is denied by policy")
        return candidate

    def _rel(self, path: Path) -> str:
        return path.relative_to(self._root).as_posix()

    def list_files(self, pattern: str = "**/*.py", *, limit: int = 500) -> FileList:
        if pattern.startswith("/") or ".." in PurePosixPath(pattern).parts:
            raise RepoAccessError("glob pattern must be relative and must not contain '..'")
        found: list[str] = []
        truncated = False
        for path in sorted(self._root.glob(pattern)):
            if not path.is_file():
                continue
            resolved = path.resolve()
            if not resolved.is_relative_to(self._root):
                continue  # symlink pointing outside the root
            rel = PurePosixPath(self._rel(resolved))
            if self._is_denied(rel):
                continue
            if len(found) >= limit:
                truncated = True
                break
            found.append(rel.as_posix())
        return FileList(files=found, truncated=truncated)

    def _read_text(self, path: Path) -> str:
        if not path.is_file():
            raise RepoAccessError(f"no such file: {self._rel(path)!r}")
        size = path.stat().st_size
        if size > self._max_file_bytes:
            raise RepoAccessError(f"{self._rel(path)!r} is {size} bytes; limit is {self._max_file_bytes}")
        raw = path.read_bytes()
        if b"\x00" in raw:
            raise RepoAccessError(f"{self._rel(path)!r} looks binary")
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RepoAccessError(f"{self._rel(path)!r} is not valid UTF-8") from exc

    def read_file(self, relative_path: str, start_line: int = 1, end_line: int | None = None) -> FileSlice:
        path = self.resolve(relative_path)
        text = self._read_text(path)
        lines = text.splitlines()
        total = len(lines)
        if start_line < 1:
            raise RepoAccessError("start_line is 1-based and must be >= 1")
        last = total if end_line is None else min(end_line, total)
        if total and start_line > total:
            raise RepoAccessError(f"start_line {start_line} is past end of file ({total} lines)")
        if last < start_line - 1:
            raise RepoAccessError("end_line must be >= start_line")
        selected = lines[start_line - 1 : last]
        width = len(str(max(last, 1)))
        numbered = "\n".join(f"{n:>{width}} | {line}" for n, line in enumerate(selected, start=start_line))
        content = "\n".join(selected) + ("\n" if selected and (last < total or text.endswith("\n")) else "")
        return FileSlice(
            path=self._rel(path),
            start_line=start_line,
            end_line=last,
            total_lines=total,
            content=content,
            numbered=numbered,
        )

    def search(self, pattern: str, glob: str = "**/*.py", *, regex: bool = False, max_matches: int = 50) -> SearchResult:
        if not pattern or len(pattern) > 200:
            raise RepoAccessError("pattern must be 1-200 characters")
        try:
            compiled = re.compile(pattern if regex else re.escape(pattern))
        except re.error as exc:
            raise RepoAccessError(f"invalid regular expression: {exc}") from exc
        matches: list[SearchMatch] = []
        truncated = False
        for rel in self.list_files(glob).files:
            try:
                text = self._read_text(self._root / rel)
            except RepoAccessError:
                continue
            for number, line in enumerate(text.splitlines(), start=1):
                if compiled.search(line):
                    if len(matches) >= max_matches:
                        truncated = True
                        break
                    matches.append(SearchMatch(path=rel, line=number, text=line.strip()[:240]))
            if truncated:
                break
        return SearchResult(pattern=pattern, matches=matches, truncated=truncated)
