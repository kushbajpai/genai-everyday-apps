"""Read-only filesystem access confined to a root directory.

Defences, in order:
1. reject absolute paths, NUL bytes and empty paths outright, and reject paths
   that leave the root *lexically* (``..``) before touching the disk, so the
   error never reveals whether an outside file exists;
2. resolve the candidate with ``Path.resolve(strict=True)`` -- this expands
   ``..`` *and* follows every symlink -- then require the result to sit under the
   resolved root (``is_relative_to``), which defeats both ``../../etc/passwd`` and
   ``notes/link -> /etc``;
3. open with ``O_NOFOLLOW`` and re-check the *opened* descriptor with ``fstat``
   (regular file, size limit), narrowing the check-then-use race window;
4. refuse binary content and non-allow-listed extensions.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

from pydantic import BaseModel

from ..errors import SandboxViolationError, ToolError

DEFAULT_SUFFIXES: frozenset[str] = frozenset({".txt", ".md", ".json", ".csv", ".log", ".yaml", ".yml", ".toml"})


class FileContent(BaseModel):
    path: str
    size_bytes: int
    truncated: bool
    content: str


class DirectoryEntry(BaseModel):
    name: str
    kind: str  # "file" | "dir"
    size_bytes: int | None = None


class DirectoryListing(BaseModel):
    path: str
    entries: list[DirectoryEntry]


class SandboxedFileReader:
    def __init__(
        self,
        root: Path | str,
        *,
        max_bytes: int = 64 * 1024,
        allowed_suffixes: frozenset[str] = DEFAULT_SUFFIXES,
        max_entries: int = 200,
    ) -> None:
        root_path = Path(root).resolve(strict=True)
        if not root_path.is_dir():
            raise ValueError(f"sandbox root {root_path} is not a directory")
        self.root = root_path
        self.max_bytes = max_bytes
        self.allowed_suffixes = allowed_suffixes
        self.max_entries = max_entries

    def resolve(self, relative: str) -> Path:
        """Map a model-supplied path to an absolute path inside the root, or raise."""
        if not relative or not relative.strip():
            raise SandboxViolationError("path must not be empty")
        if "\x00" in relative:
            raise SandboxViolationError("path contains a NUL byte")
        candidate = Path(relative)
        if candidate.is_absolute() or candidate.drive:
            raise SandboxViolationError(
                f"absolute paths are not allowed: {relative!r}; use a path relative to the sandbox root"
            )
        # Lexical check first: "../x" is rejected whether or not x exists, so the error
        # message never becomes an oracle for probing files outside the sandbox.
        lexical = Path(os.path.normpath(self.root / candidate))
        if not lexical.is_relative_to(self.root):
            raise SandboxViolationError(f"path escapes the sandbox root: {relative!r}")
        try:
            resolved = (self.root / candidate).resolve(strict=True)
        except FileNotFoundError:
            raise ToolError(f"no such file or directory: {relative!r}") from None
        except (OSError, RuntimeError) as exc:  # RuntimeError: symlink loop on some versions
            raise SandboxViolationError(f"cannot resolve {relative!r}: {exc}") from exc
        if not resolved.is_relative_to(self.root):
            raise SandboxViolationError(f"path escapes the sandbox root: {relative!r}")
        return resolved

    def display(self, path: Path) -> str:
        rel = path.relative_to(self.root).as_posix()
        return rel or "."

    def read_text(self, relative: str) -> FileContent:
        path = self.resolve(relative)
        if path.suffix.lower() not in self.allowed_suffixes:
            raise SandboxViolationError(
                f"file type {path.suffix or '(none)'!r} is not allowed; "
                f"allowed: {', '.join(sorted(self.allowed_suffixes))}"
            )
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(path, flags)
        except OSError as exc:
            raise SandboxViolationError(f"cannot open {relative!r}: {exc.strerror}") from exc
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ToolError(f"{relative!r} is not a regular file")
            raw = handle.read(self.max_bytes + 1)
        if b"\x00" in raw[:8192]:
            raise ToolError(f"{relative!r} looks like a binary file")
        truncated = len(raw) > self.max_bytes
        text = raw[: self.max_bytes].decode("utf-8", errors="replace")
        return FileContent(path=self.display(path), size_bytes=info.st_size, truncated=truncated, content=text)

    def list_dir(self, relative: str = ".") -> DirectoryListing:
        path = self.resolve(relative)
        if not path.is_dir():
            raise ToolError(f"{relative!r} is not a directory")
        entries: list[DirectoryEntry] = []
        for child in sorted(path.iterdir(), key=lambda p: p.name):
            if child.name.startswith("."):
                continue
            # Hide symlinks that point outside the root instead of advertising them.
            try:
                target = child.resolve(strict=True)
            except (OSError, RuntimeError):
                continue
            if not target.is_relative_to(self.root):
                continue
            if target.is_dir():
                entries.append(DirectoryEntry(name=child.name, kind="dir"))
            elif target.is_file():
                entries.append(DirectoryEntry(name=child.name, kind="file", size_bytes=target.stat().st_size))
            if len(entries) >= self.max_entries:
                break
        return DirectoryListing(path=self.display(path), entries=entries)
