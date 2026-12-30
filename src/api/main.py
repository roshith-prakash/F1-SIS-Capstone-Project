"""
src/api/main.py
===============
FastAPI entrypoint for F1-SIS Strategy Intelligence Dashboard backend.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import os
import sys
import threading
from pathlib import Path

# Ensure src/ is on sys.path
ROOT = Path(__file__).resolve().parent.parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.engine import get_engine
from src.api.routers import race, sandbox, ws


def _background_warm_startup() -> None:
    """Preload ML/RL models and dry-race catalog in background immediately after boot."""
    try:
        race.get_available_races()
    except Exception:
        pass
    try:
        get_engine()
    except Exception:
        pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        t = threading.Thread(target=_background_warm_startup, name="f1sis-preload", daemon=True)
        t.start()
    yield


app = FastAPI(
    title="F1-SIS Pit Wall API",
    description="Real-time race strategy decision support API powered by Monte Carlo simulation.",
    version="1.0.0",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# CORS — origins are read from the CORS_ORIGINS environment variable so that:
#   • local dev:   CORS_ORIGINS is unset → allow all ("*")
#   • production:  set CORS_ORIGINS=https://your-app.vercel.app in HF Spaces
# ---------------------------------------------------------------------------
_raw_origins = os.environ.get("CORS_ORIGINS", "*").strip()
cors_origins: list[str] = (
    [o.strip() for o in _raw_origins.split(",") if o.strip()]
    if _raw_origins and _raw_origins != "*"
    else ["*"]
)
allow_creds = "*" not in cors_origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=allow_creds,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount routers
app.include_router(race.router)
app.include_router(sandbox.router)
app.include_router(ws.router)


@app.get("/api/health")
def health_check():
    return {
        "status": "online",
        "system": "F1-SIS Pit Wall Strategy Engine",
        "version": "1.0.0",
    }
