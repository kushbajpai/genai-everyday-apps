"""Turn an uploaded file into a Claude content block, validating type and size."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_BYTES = 20 * 1024 * 1024  # stays well under the API's 32 MB request limit after base64

IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
TEXT_SUFFIXES = {".txt", ".md", ".eml"}


class UnsupportedDocumentError(ValueError):
    """Raised for files we cannot send to the model."""


@dataclass(frozen=True)
class Document:
    """An in-memory document. Nothing is written to disk."""

    filename: str
    data: bytes

    @property
    def suffix(self) -> str:
        return Path(self.filename).suffix.lower()

    def validate(self) -> None:
        if not self.data:
            raise UnsupportedDocumentError("The file is empty.")
        if len(self.data) > MAX_BYTES:
            raise UnsupportedDocumentError(
                f"File is too large ({len(self.data) // 1024 // 1024} MB); limit is 20 MB."
            )
        if self.suffix not in {".pdf", *IMAGE_TYPES, *TEXT_SUFFIXES}:
            raise UnsupportedDocumentError(
                f"Unsupported file type '{self.suffix or '?'}'. Use PDF, an image, or text."
            )

    def text_content(self) -> str | None:
        """Decoded text for plain-text documents (used by the offline scam heuristics)."""
        if self.suffix not in TEXT_SUFFIXES:
            return None
        return self.data.decode("utf-8", errors="replace")

    def to_content_block(self, *, cache: bool = False) -> dict[str, Any]:
        """Build the Messages API block. `cache` marks it for prompt caching (follow-up Q&A)."""
        self.validate()
        b64 = base64.b64encode(self.data).decode("ascii")
        block: dict[str, Any]
        if self.suffix == ".pdf":
            block = {
                "type": "document",
                "source": {"type": "base64", "media_type": "application/pdf", "data": b64},
                "title": self.filename,
            }
        elif self.suffix in IMAGE_TYPES:
            block = {
                "type": "image",
                "source": {"type": "base64", "media_type": IMAGE_TYPES[self.suffix], "data": b64},
            }
        else:
            block = {
                "type": "document",
                "source": {
                    "type": "text",
                    "media_type": "text/plain",
                    "data": self.text_content() or "",
                },
                "title": self.filename,
            }
        if cache:
            block["cache_control"] = {"type": "ephemeral"}
        return block
