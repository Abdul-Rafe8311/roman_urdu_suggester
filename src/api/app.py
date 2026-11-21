"""Local FastAPI integration boundary: POST /suggest and POST /correct.

Artifacts are loaded once at startup (never trained here). If artifacts are missing the app still starts and the
endpoints answer 503 with a clear message; /health reports the state.
Run:  uvicorn src.api.app:app --port 8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.engine.engine import Engine, MissingArtifactError

STATE: dict = {"engine": None, "error": None}


def load_engine() -> None:
    try:
        STATE["engine"] = Engine.load(with_ngram=True)  # N-gram blend used only if artifacts/models/ngram.pkl exists
        STATE["error"] = None
    except MissingArtifactError as e:
        STATE["engine"], STATE["error"] = None, str(e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_engine()
    yield


app = FastAPI(title="Roman Urdu Typing Assistant (Phase 1)", lifespan=lifespan)


class SuggestRequest(BaseModel):
    context: str = Field("", max_length=2000)
    prefix: str = Field("", max_length=50)
    top_k: int = Field(3, ge=1, le=20)
    user_style: dict[str, str] | None = None


class Suggestion(BaseModel):
    word: str
    score: float


class SuggestResponse(BaseModel):
    suggestions: list[Suggestion]


class CorrectRequest(BaseModel):
    text: str = Field("", max_length=5000)
    user_style: dict[str, str] = Field(default_factory=dict)


class Change(BaseModel):
    original: str
    suggested: str
    confidence: float


class CorrectResponse(BaseModel):
    original: str
    corrected: str
    changes: list[Change]


def _engine() -> Engine:
    if STATE["engine"] is None:
        raise HTTPException(503, STATE["error"] or "engine not loaded")
    return STATE["engine"]


@app.get("/health")
def health() -> dict:
    return {"ready": STATE["engine"] is not None, "error": STATE["error"]}


@app.post("/suggest", response_model=SuggestResponse)
def suggest(req: SuggestRequest) -> SuggestResponse:
    eng = _engine()
    if not req.context.strip() and not req.prefix.strip():
        return SuggestResponse(suggestions=[])
    out = eng.suggest(req.context, req.prefix.strip(), req.top_k, req.user_style)
    return SuggestResponse(suggestions=[Suggestion(word=w, score=round(s, 6)) for w, s in out])


@app.post("/correct", response_model=CorrectResponse)
def correct(req: CorrectRequest) -> CorrectResponse:
    eng = _engine()
    if not req.text.strip():
        return CorrectResponse(original=req.text, corrected=req.text, changes=[])
    return CorrectResponse(**eng.correct(req.text, req.user_style))
