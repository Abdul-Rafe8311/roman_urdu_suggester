"""Local FastAPI integration boundary: POST /suggest and POST /correct, plus a small browser demo at GET /demo.

Artifacts are loaded once at startup (never trained here). If artifacts are missing the app still starts and the
endpoints answer 503 with a clear message; /health reports the state.
Run:  uvicorn src.api.app:app --port 8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.engine.engine import Engine, MissingArtifactError

STATE: dict = {"engine": None, "error": None}
DEMO_HTML = Path(__file__).with_name("demo.html")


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
    """Either `context` (finished words) + `prefix` (the partly typed word), or `text`: the raw typed text, split on
    its last word -- "main ghar " (trailing space) = context "main ghar", no prefix; "main gh" = context "main",
    prefix "gh". Unknown fields are rejected (422) instead of being silently ignored."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"text": "main gh", "top_k": 3, "user_style": {}},
        {"context": "main ghar", "prefix": "", "top_k": 3, "user_style": {}},
    ]})

    context: str = Field("", max_length=2000)
    prefix: str = Field("", max_length=50)
    text: str | None = Field(None, max_length=2050)
    top_k: int = Field(3, ge=1, le=20)
    user_style: dict[str, str] | None = None

    @model_validator(mode="after")
    def split_text(self) -> "SuggestRequest":
        if self.text is None:
            return self
        if self.context or self.prefix:
            raise ValueError("send either `text` or `context`/`prefix`, not both")
        if not self.text or self.text[-1].isspace():
            self.context, self.prefix = self.text.strip(), ""
        else:
            head, _, last = self.text.rpartition(" ")
            if len(last) > 50:
                raise ValueError("the last (partly typed) word of `text` is longer than 50 characters")
            self.context, self.prefix = head.strip(), last
        return self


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


class Reading(BaseModel):
    word: str
    probability: float


class ShortFormSuggestion(BaseModel):
    """An ambiguous short form left unchanged (k = ki / ke / ka): its readings, most likely first. Never auto-applied."""
    index: int          # position of the word in `text.split()`
    original: str
    options: list[Reading]


class CorrectResponse(BaseModel):
    original: str
    corrected: str
    changes: list[Change]
    suggestions: list[ShortFormSuggestion] = []


def _engine() -> Engine:
    if STATE["engine"] is None:
        raise HTTPException(503, STATE["error"] or "engine not loaded")
    return STATE["engine"]


@app.get("/health")
def health() -> dict:
    return {"ready": STATE["engine"] is not None, "error": STATE["error"]}


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/demo")


@app.get("/demo", response_class=HTMLResponse, include_in_schema=False)
def demo() -> HTMLResponse:
    """Single static page that calls /correct and /suggest as you type."""
    return HTMLResponse(DEMO_HTML.read_text(encoding="utf-8"))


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
