"""
Resume-JD Matcher API
FastAPI application with lifespan management.
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from resume_matcher.core.config import get_settings
from resume_matcher.models.schemas import HealthResponse
from resume_matcher.routers import candidates, match
from resume_matcher.services.cache import get_cache
from resume_matcher.services.candidate_store import get_candidate_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)
settings = get_settings()


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up Resume Matcher API…")
    os.makedirs("./data", exist_ok=True)

    store = get_candidate_store()
    await store.load()
    logger.info("Candidate store ready: %d candidates", store.total)

    cache = await get_cache()
    app.state.cache = cache

    yield

    logger.info("Shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Resume Matcher API",
    description=(
        "Deterministic candidate-to-JD matching for integration with the "
        "backend candidate platform. Backend registers candidates via "
        "/candidates/register, then calls /match with just a JD. "
        "Scoring is skills (40%), role (20%), experience (20%), interview score (20%)."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request timing middleware ─────────────────────────────────────────────────

@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    response.headers["X-Response-Time-Ms"] = str(elapsed_ms)
    return response


# ── Global error handler ──────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "type": type(exc).__name__},
    )


# ── Routers ───────────────────────────────────────────────────────────────────

app.include_router(candidates.router)
app.include_router(match.router)


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    store = get_candidate_store()
    cache = app.state.cache
    return HealthResponse(
        status="ok",
        registered_candidates=store.total,
        cache="redis:connected" if cache else "redis:unavailable",
    )


@app.get("/", include_in_schema=False)
async def root():
    return {"service": "Resume Matcher API", "docs": "/docs", "health": "/health"}


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "resume_matcher.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,
    )

