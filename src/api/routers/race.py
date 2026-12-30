"""
src/api/routers/race.py
=======================
REST endpoints for race lifecycle: available races, setup, advance, history, and reset.
"""
from __future__ import annotations

from pathlib import Path
import threading
from typing import Any
import pandas as pd
from fastapi import APIRouter, HTTPException

from src.api.schemas import SetupRequest, SetupResponse, HistoryLap, OverrideRequest
from src.api.session import get_session, reset_session
from src.api.engine import evaluate_lap, reset_pipeline_state

router = APIRouter(prefix="/api/race", tags=["race"])

ROOT = Path(__file__).resolve().parent.parent.parent.parent
DATA_DIR = ROOT / "data_fastf1_v1" / "laps"
_DRY_RACES_CACHE: list[dict[str, Any]] | None = None
_RACES_CACHE_LOCK = threading.Lock()
WET_COMPOUNDS = {"INTERMEDIATE", "WET", "WETS", "INTERMEDIATES"}
ALLOWED_DRY_COMPOUNDS = {"SOFT", "MEDIUM", "HARD"}
LEGACY_DRY_COMPOUNDS = {"SUPERSOFT", "ULTRASOFT", "HYPERSOFT", "SUPERHARD"}
ALLOWED_OVERRIDE_ACTIONS = {"pit_next_lap", "pit_this_lap", "stay_out", "adopt_strategy", "clear"}
ALLOWED_PROFILES = {"balanced", "aggressive", "conservative", "defensive", "opportunistic"}


def _resolve_race_csv_path(race_file: str) -> Path:
    """Resolve race_file strictly within DATA_DIR and require a .csv file."""
    raw = str(race_file or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="race_file cannot be empty")
    if Path(raw).is_absolute():
        raise HTTPException(status_code=400, detail="Absolute race_file paths are not allowed")

    data_root = DATA_DIR.resolve()
    candidate = (data_root / raw).resolve()
    try:
        candidate.relative_to(data_root)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid race_file path")

    if candidate.suffix.lower() != ".csv":
        raise HTTPException(status_code=400, detail="race_file must point to a .csv file")

    if not candidate.exists():
        # Safe filename-only fallback restricted inside DATA_DIR
        safe_name = Path(raw).name
        matches = [m.resolve() for m in data_root.rglob(safe_name) if m.is_file() and m.suffix.lower() == ".csv"]
        if matches:
            candidate = matches[0]
        else:
            raise HTTPException(status_code=404, detail=f"Race file '{race_file}' not found")

    try:
        candidate.relative_to(data_root)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid race_file path")

    return candidate


@router.get("/available")
def get_available_races() -> list[dict[str, Any]]:
    """
    Returns available dry race CSV files from data_fastf1_v1/laps,
    with year, grand prix name, file path, and participating drivers.
    Wet races (with intermediate/wet tyres or rainfall) are filtered out in a single pass.
    """
    global _DRY_RACES_CACHE
    if _DRY_RACES_CACHE is not None:
        return _DRY_RACES_CACHE

    with _RACES_CACHE_LOCK:
        if _DRY_RACES_CACHE is not None:
            return _DRY_RACES_CACHE

        if not DATA_DIR.exists():
            return []

        races = []
        # Scan years in descending order (e.g. 2025, 2024, 2023, ...)
        for year_dir in sorted(DATA_DIR.iterdir(), reverse=True):
            if not year_dir.is_dir():
                continue
            try:
                year = int(year_dir.name)
            except ValueError:
                continue

            for csv_file in sorted(year_dir.glob("*.csv")):
                try:
                    df_meta = pd.read_csv(
                        csv_file,
                        usecols=lambda c: c in {"Compound", "Rainfall", "Driver"},
                    )
                except Exception:
                    continue

                if "Compound" in df_meta.columns:
                    compounds = set(df_meta["Compound"].dropna().astype(str).str.upper().unique())
                    if any(c in compounds for c in WET_COMPOUNDS):
                        continue
                    if any(c in compounds for c in LEGACY_DRY_COMPOUNDS):
                        continue
                if "Rainfall" in df_meta.columns:
                    if (df_meta["Rainfall"] == True).sum() >= 2:
                        continue

                gp_name = csv_file.stem.replace("_", " ")
                rel_path = f"{year_dir.name}/{csv_file.name}"

                if "Driver" in df_meta.columns:
                    drivers = sorted([
                        str(d).strip().upper()
                        for d in df_meta["Driver"].dropna().unique()
                        if str(d).strip() != "" and str(d).strip().lower() != "nan"
                    ])
                else:
                    drivers = []

                races.append({
                    "year": year,
                    "name": f"{year} {gp_name}",
                    "file": rel_path,
                    "drivers": drivers,
                })

        _DRY_RACES_CACHE = races
        return races


@router.post("/setup", response_model=SetupResponse)
def setup_race(req: SetupRequest) -> SetupResponse:
    """
    Initialises a race session with the selected CSV, driver, profile, and rollouts.
    """
    session = get_session()
    if session.eval_lock.locked():
        raise HTTPException(status_code=409, detail="Lap evaluation already in progress")

    csv_path = _resolve_race_csv_path(req.race_file)
    profile_norm = str(req.profile or "balanced").strip().lower()
    if profile_norm not in ALLOWED_PROFILES:
        raise HTTPException(status_code=400, detail=f"Invalid risk profile '{req.profile}'")

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read CSV: {e}")

    driver_norm = str(req.driver or "").strip().upper()
    if not driver_norm:
        raise HTTPException(status_code=400, detail="driver cannot be empty")
    if "Driver" in df.columns:
        available_drivers = {
            str(d).strip().upper()
            for d in df["Driver"].dropna().unique()
            if str(d).strip() != ""
        }
        if available_drivers and driver_norm not in available_drivers:
            raise HTTPException(status_code=400, detail=f"Driver '{req.driver}' not found in selected race")

    data_root = DATA_DIR.resolve()
    rel_file = str(csv_path.relative_to(data_root)).replace("\\", "/")

    session.race_file = rel_file
    session.driver = driver_norm
    session.profile = profile_norm
    session.rollouts = req.rollouts
    session.horizon_laps = req.horizon_laps
    session.df_laps = df
    session.total_laps = int(df["LapNumber"].max()) if "LapNumber" in df.columns else 50
    session.current_lap = 1
    session.lap_cache = {}
    session.active_override = None
    session.adopted_strategy_id = None
    session.ego_driver_overrides = None
    session.committed_strategy_id = None
    session.committed_strategy_family = None
    session.committed_streak = 0
    session.last_regime_signature = None
    session.last_ego_position = None
    session.is_complete = False
    session.is_running = True
    reset_pipeline_state()

    gp_name = csv_path.stem.replace("_", " ")
    return SetupResponse(
        ok=True,
        driver=driver_norm,
        total_laps=session.total_laps,
        race_name=gp_name,
    )


@router.post("/advance")
async def advance_lap() -> dict[str, Any]:
    """
    Advances race simulation by one lap. Pushes lap_start, progress, and lap_complete events.
    """
    session = get_session()
    if not session.is_initialised():
        raise HTTPException(status_code=400, detail="Race session is not initialised")

    if session.eval_lock.locked():
        raise HTTPException(status_code=409, detail="Lap evaluation already in progress")

    async with session.eval_lock:
        if session.current_lap > session.total_laps:
            session.is_complete = True
            await session.send({
                "event": "race_complete",
                "total_laps": session.total_laps,
                "message": "Race completed successfully",
            })
            return {"status": "complete", "lap": session.total_laps}

        lap = session.current_lap
        await session.send({"event": "lap_start", "lap": lap, "total": session.total_laps})

        payload = await evaluate_lap(session, lap)
        session.lap_cache[lap] = payload

        await session.send({
            "event": "lap_complete",
            "data": payload,
        })

        # Prepare for next advance
        session.current_lap += 1
        if session.current_lap > session.total_laps:
            session.is_complete = True
            await session.send({
                "event": "race_complete",
                "total_laps": session.total_laps,
                "message": "Race completed successfully",
            })

        return payload


@router.get("/history")
def get_history() -> list[dict[str, Any]]:
    """
    Returns history of evaluated laps for replay and scrubber.
    """
    session = get_session()
    history = []
    for lap_num in sorted(session.lap_cache.keys()):
        lap_data = session.lap_cache[lap_num]
        ego = lap_data.get("participants", {}).get(session.driver, {})
        rec = lap_data.get("recommendation", {})
        history.append({
            "lap": lap_num,
            "recommendation_action": rec.get("action", "STAY_OUT"),
            "recommendation_score": rec.get("score", 0.0),
            "actual_compound": ego.get("compound", "MEDIUM"),
            "actual_tyre_life": ego.get("tyre_life", 1.0),
            "actual_position": ego.get("position", 10),
            "actual_lap_time": ego.get("last_lap_time"),
            "full_data": lap_data,
        })
    return history


@router.post("/override")
async def set_override(req: OverrideRequest) -> dict[str, Any]:
    """
    Arms an alternate strategic or tactical user override (e.g. pit next lap for Mediums,
    or adopt a specific candidate strategy ID).
    """
    session = get_session()
    if not session.is_initialised():
        raise HTTPException(status_code=400, detail="Race session is not initialised")

    if req.action not in ALLOWED_OVERRIDE_ACTIONS:
        raise HTTPException(status_code=400, detail=f"Invalid override action '{req.action}'")

    if req.action == "clear":
        session.active_override = None
        session.adopted_strategy_id = None
        await session.send({
            "event": "override_updated",
            "active_override": None,
            "adopted_strategy_id": None,
        })
        return {"status": "cleared", "active_override": None, "adopted_strategy_id": None}

    if req.action == "adopt_strategy":
        if not req.strategy_id:
            raise HTTPException(status_code=400, detail="strategy_id is required for adopt_strategy")
        session.adopted_strategy_id = req.strategy_id
        await session.send({
            "event": "override_updated",
            "active_override": session.active_override,
            "adopted_strategy_id": req.strategy_id,
        })
        return {"status": "adopted", "strategy_id": req.strategy_id}

    if req.target_lap is not None:
        if req.target_lap < session.current_lap or (session.total_laps > 0 and req.target_lap > session.total_laps):
            raise HTTPException(
                status_code=400,
                detail=f"target_lap must be between {session.current_lap} and {session.total_laps}",
            )
        target_lap = req.target_lap
    else:
        target_lap = session.current_lap if req.action == "pit_this_lap" else session.current_lap + 1

    if req.action == "stay_out":
        override_compound: str | None = None
    else:
        comp = (req.compound or "MEDIUM").strip().upper()
        if comp not in ALLOWED_DRY_COMPOUNDS:
            raise HTTPException(status_code=400, detail=f"Invalid compound '{req.compound}'")
        override_compound = comp

    override_data = {
        "action": req.action,
        "compound": override_compound,
        "target_lap": target_lap,
    }
    session.active_override = override_data
    await session.send({
        "event": "override_updated",
        "active_override": override_data,
        "adopted_strategy_id": session.adopted_strategy_id,
    })
    return {"status": "armed", "active_override": override_data, "adopted_strategy_id": session.adopted_strategy_id}


@router.post("/reset")
def reset() -> dict[str, bool]:
    """Resets the current race session."""
    session = get_session()
    if session.eval_lock.locked():
        raise HTTPException(status_code=409, detail="Lap evaluation already in progress")
    reset_session()
    reset_pipeline_state()
    return {"ok": True}
