import datetime as dt

import pytest
from conftest import sample_analysis

from lettersense import ics, scam
from lettersense.documents import Document, UnsupportedDocumentError
from lettersense.models import Deadline, Level, ScamAssessment
from lettersense.sessions import SessionStore

# ---- documents -------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "kind", "media"),
    [
        ("a.PDF", "document", "application/pdf"),
        ("a.jpg", "image", "image/jpeg"),
        ("a.txt", "document", "text/plain"),
    ],
)
def test_content_blocks(name: str, kind: str, media: str) -> None:
    block = Document(name, b"hello").to_content_block()
    assert block["type"] == kind
    assert block["source"]["media_type"] == media
    assert "cache_control" not in block


@pytest.mark.parametrize("doc", [Document("a.exe", b"x"), Document("a.pdf", b"")])
def test_rejects_bad_files(doc: Document) -> None:
    with pytest.raises(UnsupportedDocumentError):
        doc.validate()


# ---- scam heuristics -------------------------------------------------------


def test_heuristics_benign_text_is_low() -> None:
    result = scam.heuristic_assessment("Your March bill is $84.20. Pay by April 15.")
    assert result.level is Level.LOW and result.signals == []


def test_heuristics_flag_otp_request() -> None:
    result = scam.heuristic_assessment("Share the OTP you received to stop the arrest warrant.")
    assert result.level is Level.HIGH


def test_merge_never_lowers_risk_and_dedupes() -> None:
    model = ScamAssessment(level=Level.MEDIUM, signals=["Creates extreme urgency"])
    rules = ScamAssessment(level=Level.LOW, signals=["creates extreme urgency", "Other"])
    merged = scam.merge(model, rules)
    assert merged.level is Level.MEDIUM
    assert merged.signals == ["Creates extreme urgency", "Other"]


# ---- calendar --------------------------------------------------------------


def test_ics_only_includes_dated_deadlines_with_alarm_for_hard_ones() -> None:
    out = ics.to_ics(sample_analysis(), now=dt.datetime(2026, 4, 1, tzinfo=dt.UTC))
    assert out.count("BEGIN:VEVENT") == 1
    assert "DTSTART;VALUE=DATE:20260415" in out
    assert "TRIGGER:-P3D" in out
    assert all(len(line.encode()) <= 75 for line in out.split("\r\n"))


def test_ics_escapes_and_skips_invalid_dates() -> None:
    analysis = sample_analysis(
        deadlines=[
            Deadline(description="a, b; c", date="2026-04-15", is_hard_deadline=False),
            Deadline(description="bad", date="15/04/2026", is_hard_deadline=True),
        ]
    )
    out = ics.to_ics(analysis)
    assert "a\\, b\\; c" in out
    assert out.count("BEGIN:VEVENT") == 1


# ---- sessions --------------------------------------------------------------


def test_sessions_expire_and_are_bounded() -> None:
    now = [0.0]
    store = SessionStore(ttl_seconds=10, max_sessions=2, clock=lambda: now[0])
    doc, analysis = Document("a.txt", b"x"), sample_analysis()
    first = store.create(doc, analysis)
    second = store.create(doc, analysis)
    third = store.create(doc, analysis)  # evicts the oldest
    assert store.get(first) is None and store.get(second) and store.get(third)

    now[0] = 11
    assert store.get(second) is None and len(store) == 0
