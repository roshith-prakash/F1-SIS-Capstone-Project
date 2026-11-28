"""
src/api/main.py
===============
FastAPI entrypoint for F1-SIS Strategy Intelligence Dashboard backend.
"""
from __future__ import annotations

import os
import sys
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

from src.api.routers import race, sandbox, ws

app = FastAPI(
    title="F1-SIS Pit Wall API",
    description="Real-time race strategy decision support API powered by Monte Carlo simulation.",
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# CORS — origins are read from the CORS_ORIGINS environment variable so that:
#   • local dev:   CORS_ORIGINS is unset → allow all ("*")
#   • production:  set CORS_ORIGINS=https://your-app.vercel.app in HF Spaces
# ---------------------------------------------------------------------------
_raw_origins = os.environ.get("CORS_ORIGINS", "*")
cors_origins: list[str] | str = (
    [o.strip() for o in _raw_origins.split(",")]
    if _raw_origins != "*"
    else ["*"]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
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
