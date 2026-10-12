"""Export deadlines as an iCalendar (.ics) file that any calendar app can import (RFC 5545)."""

from __future__ import annotations

import datetime as dt
import hashlib

from .models import LetterAnalysis


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def _fold(line: str) -> str:
    """Fold lines longer than 75 octets, as RFC 5545 section 3.1 requires."""
    out, current = [], ""
    for ch in line:
        if len((current + ch).encode()) > 75:
            out.append(current)
            current = " " + ch
        else:
            current += ch
    out.append(current)
    return "\r\n".join(out)


def to_ics(analysis: LetterAnalysis, *, now: dt.datetime | None = None) -> str:
    """One all-day event per dated deadline, with a reminder 3 days before hard deadlines."""
    stamp = (now or dt.datetime.now(dt.UTC)).strftime("%Y%m%dT%H%M%SZ")
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//LetterSense//EN",
        "CALSCALE:GREGORIAN",
    ]
    for deadline in analysis.deadlines:
        day = deadline.parsed_date()
        if day is None:
            continue
        summary = f"{analysis.document_type}: {deadline.description}"
        uid = hashlib.sha256(f"{summary}|{day}".encode()).hexdigest()[:24]
        lines += [
            "BEGIN:VEVENT",
            f"UID:{uid}@lettersense",
            f"DTSTAMP:{stamp}",
            f"DTSTART;VALUE=DATE:{day:%Y%m%d}",
            f"DTEND;VALUE=DATE:{day + dt.timedelta(days=1):%Y%m%d}",
            f"SUMMARY:{_escape(summary)}",
            f"DESCRIPTION:{_escape(analysis.plain_summary)}",
        ]
        if deadline.is_hard_deadline:
            lines += [
                "BEGIN:VALARM",
                "ACTION:DISPLAY",
                f"DESCRIPTION:{_escape(summary)}",
                "TRIGGER:-P3D",
                "END:VALARM",
            ]
        lines.append("END:VEVENT")
    lines.append("END:VCALENDAR")
    return "\r\n".join(_fold(line) for line in lines) + "\r\n"
