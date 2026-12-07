"""HTTP API. POST /v1/ask with `Authorization: Bearer <token>` (simulated IdP token).

Status codes: 200 ok, 400 invalid request, 401 missing/invalid token, 403 account disabled,
429 per-user rate limit exceeded (with Retry-After)."""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from collections.abc import Callable

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from .config import Settings
from .index import MODES
from .pipeline import Assistant, InactiveUserError, UnknownUserError


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    mode: str = "hybrid"

    @field_validator("question")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be blank")
        return v.strip()

    @field_validator("mode")
    @classmethod
    def _known_mode(cls, v: str) -> str:
        if v not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        return v


class RateLimiter:
    """Sliding-window limiter, per user, in memory (single process; see DECISIONS for limits)."""

    def __init__(self, limit: int, window_s: float = 60.0, clock: Callable[[], float] = time.monotonic):
        self.limit, self.window_s, self.clock = limit, window_s, clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> float | None:
        """Record a hit. Returns None if allowed, else seconds until the next slot frees up."""
        now = self.clock()
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and now - q[0] >= self.window_s:
                q.popleft()
            if len(q) >= self.limit:
                return self.window_s - (now - q[0])
            q.append(now)
            return None


def _error(status: int, code: str, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}}, headers=headers)


def create_app(assistant: Assistant | None = None, settings: Settings | None = None, limiter: RateLimiter | None = None) -> FastAPI:
    settings = settings or Settings()
    state: dict[str, Assistant] = {}
    if assistant is not None:
        state["assistant"] = assistant
    limiter = limiter or RateLimiter(settings.rate_limit_per_min)

    def get_assistant() -> Assistant:
        if "assistant" not in state:
            from .llm import make_llm

            live = os.environ.get("PARAG_LIVE") == "1" and bool(os.environ.get("ANTHROPIC_API_KEY"))
            state["assistant"] = Assistant(settings, llm=make_llm(live, settings.anthropic_model) if live else None)
        return state["assistant"]

    app = FastAPI(title="Permission-aware RAG", version="0.1.0")

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        return _error(400, "invalid_request", str(first.get("msg", "invalid request body")))

    @app.exception_handler(HTTPException)
    async def _http(_: Request, exc: HTTPException) -> JSONResponse:
        code = {400: "invalid_request", 401: "unauthorized", 403: "forbidden", 429: "rate_limited"}.get(exc.status_code, "error")
        return _error(exc.status_code, code, str(exc.detail), getattr(exc, "headers", None))

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.post("/v1/ask")
    def ask(body: AskRequest, authorization: str | None = Header(default=None)) -> dict:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(401, "missing bearer token", headers={"WWW-Authenticate": "Bearer"})
        assistant = get_assistant()
        user = assistant.directory.user_for_token(authorization.removeprefix("Bearer ").strip())
        if user is None:
            raise HTTPException(401, "invalid token", headers={"WWW-Authenticate": "Bearer"})
        if not user.active:
            raise HTTPException(403, "account disabled")
        if len(body.question) > settings.max_question_chars:
            raise HTTPException(400, f"question longer than {settings.max_question_chars} characters")
        retry = limiter.check(user.id)
        if retry is not None:
            raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": str(max(1, int(retry + 0.999)))})
        try:
            result = assistant.ask(user.id, body.question, mode=body.mode)
        except UnknownUserError:
            raise HTTPException(401, "unknown user")
        except InactiveUserError:
            raise HTTPException(403, "account disabled")
        return result.to_dict()

    return app


app = create_app()  # `uvicorn parag.api:app`
