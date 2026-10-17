"""Structured JSON-lines logging for agent runs.

Every log record becomes exactly one JSON object on one line. Agent code logs
an ``event`` name plus a ``fields`` mapping (passed through ``extra``) so that
log pipelines (Loki, CloudWatch, Datadog, ``jq``) can filter on
``event == "react_cycle"`` without regex-parsing prose.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any, TextIO

_RESERVED_ATTRS: frozenset[str] = frozenset(
    vars(logging.LogRecord("", 0, "", 0, "", (), None)).keys() | {"message", "asctime"}
)


class JsonLinesFormatter(logging.Formatter):
    """Render a ``LogRecord`` as a single JSON line.

    Conventions:
    * ``record.event`` (via ``extra={"event": ...}``) names the event; it falls
      back to the formatted message.
    * ``record.fields`` (via ``extra={"fields": {...}}``) is merged into the
      top-level object. Any other non-reserved ``extra`` key is merged as well.
    * Values that are not JSON-serialisable are rendered with ``str()`` so a
      logging call can never raise inside the agent loop.
    """

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "event": getattr(record, "event", None) or record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            payload.update(fields)
        for key, value in vars(record).items():
            if key in _RESERVED_ATTRS or key in {"event", "fields"} or key.startswith("_"):
                continue
            payload.setdefault(key, value)
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(
    level: int | str = logging.INFO,
    *,
    stream: TextIO | None = None,
    logger_name: str = "m05",
) -> logging.Logger:
    """Attach a JSON-lines handler to the module's logger namespace (idempotent).

    Only the ``m05`` namespace is configured, never the root logger, so the
    module plays nicely inside a host application with its own logging setup.
    """
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    target = stream if stream is not None else sys.stderr
    for handler in list(logger.handlers):
        if getattr(handler, "_m05_json", False):
            logger.removeHandler(handler)
    handler = logging.StreamHandler(target)
    handler.setFormatter(JsonLinesFormatter())
    handler._m05_json = True  # type: ignore[attr-defined]
    logger.addHandler(handler)
    logger.propagate = True
    return logger


def log_event(logger: logging.Logger, event: str, level: int = logging.INFO, **fields: Any) -> None:
    """Emit one structured event. Thin helper so call sites stay one line."""
    logger.log(level, event, extra={"event": event, "fields": fields})
