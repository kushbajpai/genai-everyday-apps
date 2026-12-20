"""FastAPI web app: upload a document, get an explanation, ask follow-ups, export deadlines."""

import logging
from importlib import resources
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from . import ics
from .analyzer import AnalysisError, LetterAnalyzer
from .documents import MAX_BYTES, Document, UnsupportedDocumentError
from .models import LetterAnalysis
from .sessions import SessionStore

logging.basicConfig(level=logging.INFO)


class AnalyzeResponse(BaseModel):
    session_id: str
    analysis: LetterAnalysis


class AskRequest(BaseModel):
    session_id: str
    question: str = Field(min_length=1, max_length=1000)


class AskResponse(BaseModel):
    answer: str


def create_app(
    analyzer: LetterAnalyzer | None = None, store: SessionStore | None = None
) -> FastAPI:
    app = FastAPI(title="LetterSense", version="0.1.0")
    state: dict[str, object] = {"analyzer": analyzer, "store": store or SessionStore()}

    def get_analyzer() -> LetterAnalyzer:
        # Created lazily so the app (and its tests) can start without an API key.
        if state["analyzer"] is None:
            state["analyzer"] = LetterAnalyzer()
        return state["analyzer"]  # type: ignore[return-value]

    def get_store() -> SessionStore:
        return state["store"]  # type: ignore[return-value]

    Analyzer = Annotated[LetterAnalyzer, Depends(get_analyzer)]
    Store = Annotated[SessionStore, Depends(get_store)]

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return resources.files("lettersense").joinpath("static/index.html").read_text("utf-8")

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/analyze")
    async def analyze(file: UploadFile, analyzer: Analyzer, store: Store) -> AnalyzeResponse:
        data = await file.read(MAX_BYTES + 1)
        doc = Document(filename=file.filename or "upload", data=data)
        try:
            doc.validate()
            result = await analyzer.analyze(doc)
        except UnsupportedDocumentError as e:
            raise HTTPException(status_code=415, detail=str(e)) from e
        except AnalysisError as e:
            raise HTTPException(status_code=502, detail=str(e)) from e
        return AnalyzeResponse(session_id=store.create(doc, result), analysis=result)

    @app.post("/api/ask")
    async def ask(body: AskRequest, analyzer: Analyzer, store: Store) -> AskResponse:
        session = store.get(body.session_id)
        if session is None:
            raise HTTPException(404, "Session expired. Please upload the document again.")
        try:
            answer = await analyzer.ask(
                session.document, session.analysis, session.history, body.question
            )
        except AnalysisError as e:
            raise HTTPException(status_code=502, detail=str(e)) from e
        return AskResponse(answer=answer)

    @app.get("/api/calendar/{session_id}")
    def calendar(session_id: str, store: Store) -> Response:
        session = store.get(session_id)
        if session is None:
            raise HTTPException(404, "Session expired. Please upload the document again.")
        return Response(
            ics.to_ics(session.analysis),
            media_type="text/calendar",
            headers={"Content-Disposition": 'attachment; filename="deadlines.ics"'},
        )

    return app


app = create_app()
