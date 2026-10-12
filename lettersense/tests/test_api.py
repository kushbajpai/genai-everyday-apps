from conftest import FakeClient
from fastapi.testclient import TestClient

from lettersense.analyzer import LetterAnalyzer, Settings
from lettersense.api import create_app


def client_for(fake: FakeClient) -> TestClient:
    analyzer = LetterAnalyzer(fake, Settings(model="test"))  # type: ignore[arg-type]
    return TestClient(create_app(analyzer))


def test_full_flow(fake_client: FakeClient) -> None:
    http = client_for(fake_client)
    assert http.get("/healthz").json() == {"status": "ok"}
    assert "LetterSense" in http.get("/").text

    r = http.post("/api/analyze", files={"file": ("bill.pdf", b"%PDF-1.4", "application/pdf")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["analysis"]["document_type"] == "Electricity bill"
    sid = body["session_id"]

    r = http.post("/api/ask", json={"session_id": sid, "question": "Can I pay later?"})
    assert r.json() == {"answer": "Yes, you can."}

    r = http.get(f"/api/calendar/{sid}")
    assert r.headers["content-type"].startswith("text/calendar")
    assert "BEGIN:VEVENT" in r.text


def test_rejects_unsupported_file(fake_client: FakeClient) -> None:
    r = client_for(fake_client).post("/api/analyze", files={"file": ("x.exe", b"MZ")})
    assert r.status_code == 415
    assert fake_client.messages.calls == []


def test_unknown_session(fake_client: FakeClient) -> None:
    http = client_for(fake_client)
    assert http.post("/api/ask", json={"session_id": "nope", "question": "hi"}).status_code == 404
    assert http.get("/api/calendar/nope").status_code == 404


def test_model_refusal_maps_to_502(fake_client: FakeClient) -> None:
    fake_client.messages.stop_reason = "refusal"
    r = client_for(fake_client).post("/api/analyze", files={"file": ("a.txt", b"hello")})
    assert r.status_code == 502
    assert "declined" in r.json()["detail"]
