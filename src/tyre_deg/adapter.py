from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import xgboost as xgb

try:
    from race_state.models import ParticipantState, RaceState, normalize_driver
except ImportError:
    from src.race_state.models import ParticipantState, RaceState, normalize_driver

try:
    from lap_time.pace_tracker import DynamicTeamPaceTracker
except ImportError:
    try:
        from src.lap_time.pace_tracker import DynamicTeamPaceTracker
    except ImportError:
        DynamicTeamPaceTracker = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_PATHS = [
    PROJECT_ROOT / "models" / "Tyre Degradation Estimation" / "xgboost_baseline.json",
    PROJECT_ROOT / "models" / "Tyre Degradation Estimation" / "tyre_deg_model.json",
    PROJECT_ROOT / "models" / "Tyre Degradation" / "xgboost_baseline.json",
    PROJECT_ROOT / "outputs" / "models" / "xgboost_baseline.json",
    PROJECT_ROOT / "models" / "xgboost_baseline.json",
    Path("outputs") / "models" / "xgboost_baseline.json",
]

COMPOUND_MAP: dict[str, int] = {
    "SOFT": 1,
    "MEDIUM": 2,
    "HARD": 3,
    "INTERMEDIATE": -1,
    "WET": -2,
    "TEST_UNKNOWN": 0,
}

CIRCUIT_BASE_PACES: dict[str, float] = {
    "Abu_Dhabi": 88.391,
    "Australia": 80.260,
    "Austria": 67.583,
    "Azerbaijan": 103.370,
    "Bahrain": 93.996,
    "Belgium": 107.305,
    "Brazil": 72.486,
    "Canada": 74.481,
    "China": 97.810,
    "Emilia_Romagna": 78.446,
    "France": 98.088,
    "Great_Britain": 90.510,
    "Hungary": 80.504,
    "Italy": 84.030,
    "Japan": 93.706,
    "Las_Vegas": 95.490,
    "Mexico": 80.153,
    "Miami": 91.361,
    "Monaco": 74.693,
    "Netherlands": 73.652,
    "Qatar": 84.319,
    "Saudi_Arabia": 91.634,
    "Singapore": 95.867,
    "Spain": 84.108,
    "United_States": 98.139,
}

CIRCUIT_ALIASES: dict[str, str] = {
    "monza": "Italy",
    "italian": "Italy",
    "italian grand prix": "Italy",
    "italy": "Italy",
    "silverstone": "Great_Britain",
    "great britain": "Great_Britain",
    "british": "Great_Britain",
    "british grand prix": "Great_Britain",
    "spielberg": "Austria",
    "red bull ring": "Austria",
    "austria": "Austria",
    "austrian": "Austria",
    "austrian grand prix": "Austria",
    "spa": "Belgium",
    "spa-francorchamps": "Belgium",
    "belgium": "Belgium",
    "belgian": "Belgium",
    "belgian grand prix": "Belgium",
    "sakhir": "Bahrain",
    "bahrain": "Bahrain",
    "bahrain grand prix": "Bahrain",
    "yas island": "Abu_Dhabi",
    "abu dhabi": "Abu_Dhabi",
    "abu_dhabi": "Abu_Dhabi",
    "abu dhabi grand prix": "Abu_Dhabi",
    "monte carlo": "Monaco",
    "monaco": "Monaco",
    "monaco grand prix": "Monaco",
    "albert park": "Australia",
    "melbourne": "Australia",
    "australia": "Australia",
    "australian": "Australia",
    "australian grand prix": "Australia",
    "baku": "Azerbaijan",
    "azerbaijan": "Azerbaijan",
    "interlagos": "Brazil",
    "sao paulo": "Brazil",
    "brazil": "Brazil",
    "montreal": "Canada",
    "canada": "Canada",
    "shanghai": "China",
    "china": "China",
    "zandvoort": "Netherlands",
    "netherlands": "Netherlands",
    "imola": "Emilia_Romagna",
    "emilia romagna": "Emilia_Romagna",
    "hungaroring": "Hungary",
    "hungary": "Hungary",
    "suzuka": "Japan",
    "japan": "Japan",
    "las vegas": "Las_Vegas",
    "mexico": "Mexico",
    "miami": "Miami",
    "losail": "Qatar",
    "qatar": "Qatar",
    "jeddah": "Saudi_Arabia",
    "saudi arabia": "Saudi_Arabia",
    "marina bay": "Singapore",
    "singapore": "Singapore",
    "catalunya": "Spain",
    "barcelona": "Spain",
    "spain": "Spain",
    "cota": "United_States",
    "austin": "United_States",
    "united states": "United_States",
}

TEAM_PACE_PRIORS: dict[str, float] = {
    "McLaren": -0.95,
    "McLaren F1 Team": -0.95,
    "Ferrari": -0.80,
    "Scuderia Ferrari": -0.80,
    "Red Bull": -0.75,
    "Red Bull Racing": -0.75,
    "Mercedes": -0.65,
    "Mercedes-AMG": -0.65,
    "Mercedes AMG": -0.65,
    "Aston Martin": 0.10,
    "Aston Martin F1 Team": 0.10,
    "VCARB": 0.25,
    "RB": 0.25,
    "Racing Bulls": 0.25,
    "AlphaTauri": 0.25,
    "Scuderia AlphaTauri": 0.25,
    "Haas": 0.35,
    "Haas F1 Team": 0.35,
    "Alpine": 0.45,
    "Alpine F1 Team": 0.45,
    "Williams": 0.55,
    "Williams Racing": 0.55,
    "Sauber": 0.85,
    "Kick Sauber": 0.85,
    "Alfa Romeo": 0.85,
    "Alfa Romeo Racing": 0.85,
}

FEATURE_COLS = [
    "TyreAge",
    "Log_TyreAge",
    "StintLap",
    "Compound_Encoded",
    "RaceProgressFraction",
    "TrackTemp",
    "AirTemp",
    "is_safety_car",
    "is_vsc",
    "Lag1_Pace_Residual",
    "Rolling3_Degradation_Trend",
    "Team_Median_Pace_Lag1",
]

# Empirical parameters from race data analysis (101,290 laps, 92 races):
SC_TYRE_DEG_SUPPRESSION_FRACTION: float = 0.50
VSC_TYRE_DEG_SUPPRESSION_FRACTION: float = 0.70
SC_LAP_TIME_MULTIPLIER: float = 0.40   # +40% of circuit base pace
VSC_LAP_TIME_MULTIPLIER: float = 0.24  # +24% of circuit base pace
SC_LAP_TIME_DELTA_SECONDS: float = 38.0
VSC_LAP_TIME_DELTA_SECONDS: float = 19.0


class TyreDegAdapter:
    """
    Adapter bridging committed ``RaceState`` snapshots to the 12-feature
    Tyre Degradation XGBoost model trained in ``tyre_deg _model.ipynb``.
    """

    def __init__(
        self,
        model: Any | None = None,
        model_path: str | Path | None = None,
        circuit_base_pace: float | None = None,
        pace_tracker: Any | None = None,
    ) -> None:
        self.feature_cols = list(FEATURE_COLS)
        self.default_base_pace = circuit_base_pace
        self.circuit_base_pace = circuit_base_pace or 85.0
        self.pace_tracker = pace_tracker

        # In-memory stint history tracker: driver -> list of pace residuals in current stint
        self._driver_residuals: dict[str, list[float]] = {}
        self._driver_stints: dict[str, int] = {}
        self._last_recorded_lap: dict[str, int] = {}

        if model is not None:
            self.model = model
        else:
            loaded_model = None
            candidate_paths = [Path(model_path)] if model_path else DEFAULT_MODEL_PATHS
            for p in candidate_paths:
                if p and p.exists():
                    try:
                        if str(p).endswith((".joblib", ".pkl")):
                            import joblib
                            loaded_model = joblib.load(str(p))
                        else:
                            m = xgb.XGBRegressor()
                            m.load_model(str(p))
                            loaded_model = m
                        break
                    except Exception:
                        try:
                            import joblib
                            loaded_model = joblib.load(str(p))
                            break
                        except Exception:
                            continue
            self.model = loaded_model

        self._booster_owner: Any = None
        self._booster: Any = None
        self._iteration_range: tuple[int, int] | None = None

    def _predict_batch(self, rows: list[dict[str, Any]]) -> np.ndarray:
        """Predict tyre degradation for feature dicts using fast XGBoost inplace inference when available."""
        model = self.model
        if model is not self._booster_owner:
            self._booster_owner = model
            self._booster = None
            self._iteration_range = None
            if isinstance(model, xgb.XGBModel):
                try:
                    booster = model.get_booster()
                    booster.set_param({"nthread": 1})
                    best_it = getattr(model, "best_iteration", None)
                    self._booster = booster
                    self._iteration_range = (0, int(best_it) + 1) if best_it is not None else None
                except Exception:
                    self._booster = None

        if self._booster is not None:
            arr = np.asarray([[r[c] for c in self.feature_cols] for r in rows], dtype=np.float32)
            if self._iteration_range is not None:
                preds = np.asarray(
                    self._booster.inplace_predict(arr, iteration_range=self._iteration_range),
                    dtype=np.float64,
                )
            else:
                preds = np.asarray(self._booster.inplace_predict(arr), dtype=np.float64)
            return self._apply_dry_late_stint_tail(rows, preds)

        df_batch = pd.DataFrame(rows)[self.feature_cols]
        return np.asarray(model.predict(df_batch))

    # Compound_Encoded (SOFT=1, MEDIUM=2, HARD=3) -> (tail_start_age, linear_slope, accel_coeff).
    # Compensates for XGBoost leaf saturation on long dry stints past training support.
    _DRY_LATE_STINT_TAIL: dict[int, tuple[float, float, float]] = {
        1: (13.0, 0.055, 0.015),
        2: (16.0, 0.045, 0.011),
        3: (20.0, 0.042, 0.009),
    }

    @classmethod
    def _apply_dry_late_stint_tail(cls, rows: list[dict[str, Any]], preds: np.ndarray) -> np.ndarray:
        """Add progressive compound-specific late-stint degradation past tree split saturation."""
        out = np.array(preds, dtype=np.float64, copy=True)
        tail_map = cls._DRY_LATE_STINT_TAIL
        for i, row in enumerate(rows):
            params = tail_map.get(int(row.get("Compound_Encoded", 0)))
            if params is None:
                continue
            start_age, slope, accel = params
            excess = float(row.get("TyreAge", 0.0)) - start_age
            if excess > 0.0:
                out[i] += slope * excess + accel * (excess ** 1.35)
        return out

    def reset(self) -> None:
        """Reset per-race stint and residual tracking history."""
        self._driver_residuals.clear()
        self._driver_stints.clear()
        self._last_recorded_lap.clear()

    def resolve_circuit(self, state: RaceState) -> str:
        """Resolve the canonical circuit name from RaceState attributes."""
        candidates = [
            getattr(state, "location", None),
            getattr(state, "country", None),
            getattr(state, "grand_prix", None),
        ]
        for candidate in candidates:
            if not candidate:
                continue
            cleaned = str(candidate).strip()
            if cleaned in CIRCUIT_BASE_PACES:
                return cleaned
            low = cleaned.lower()
            if low in CIRCUIT_ALIASES:
                target = CIRCUIT_ALIASES[low]
                if target in CIRCUIT_BASE_PACES:
                    return target
            clean_under = cleaned.replace(" ", "_")
            if clean_under in CIRCUIT_BASE_PACES:
                return clean_under
            for circ in CIRCUIT_BASE_PACES:
                if circ.lower() in low or low in circ.lower():
                    return circ
        return "Italy"

    def get_circuit_base(self, state: RaceState) -> float:
        """Get the circuit baseline pace (seconds)."""
        if self.default_base_pace is not None:
            return self.default_base_pace
        circ = self.resolve_circuit(state)
        return CIRCUIT_BASE_PACES.get(circ, 85.0)

    def _calc_slope(self, values: list[float]) -> float:
        """Calculate linear slope across recent residuals."""
        clean = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
        if len(clean) < 3:
            return 0.0
        x = np.arange(len(clean))
        try:
            return float(np.polyfit(x, clean, 1)[0])
        except Exception:
            return 0.0

    def build_features(
        self,
        state: RaceState,
        participant: ParticipantState,
    ) -> dict[str, Any]:
        """
        Build the 12 causal features matching the tyre degradation model schema
        directly from the RaceState snapshot. This method is a pure reader and does
        not mutate residual history.
        """
        # 1. Tyre age & log transform
        tl = participant.tyre_life
        tyre_age = float(tl) if tl is not None and not (isinstance(tl, float) and math.isnan(tl)) else 1.0
        tyre_age = max(1.0, tyre_age)
        log_tyre_age = float(np.log1p(tyre_age))

        # 2. Stint lap (progress within current stint)
        laps_since_pit = participant.laps_since_last_pit
        if laps_since_pit is not None and not (isinstance(laps_since_pit, float) and math.isnan(laps_since_pit)):
            stint_lap = float(laps_since_pit + 1)
        else:
            stint_lap = float(tyre_age)

        # 3. Compound ordinal encoding
        comp_str = str(participant.compound or "MEDIUM").strip().upper()
        compound_encoded = COMPOUND_MAP.get(comp_str, 2)

        # 4. Race progress fraction
        current_lap = state.current_lap or 1
        total_laps = state.total_laps_expected or 57
        if total_laps <= 0:
            total_laps = 57
        race_progress = min(1.0, max(0.0, float(current_lap / total_laps)))

        # 5. Track & Air Temperatures
        cond = state.current_conditions
        tt = cond.track_temp if cond else None
        track_temp = float(tt) if tt is not None and not (isinstance(tt, float) and math.isnan(tt)) else 30.0

        at = cond.air_temp if cond else None
        air_temp = float(at) if at is not None and not (isinstance(at, float) and math.isnan(at)) else 25.0

        # 6. Safety Car / VSC flags
        is_sc = 1 if (cond and cond.has_safety_car) else 0
        is_vsc = 1 if (cond and cond.has_vsc) else 0

        # 7. Dynamic Lag1 residual and rolling 3-lap trend tracking (pure read-only)
        driver_code = participant.driver or "UNKNOWN"
        stint_idx = int(participant.stint or 1)

        recorded_stint = self._driver_stints.get(driver_code)
        if recorded_stint is None or recorded_stint == stint_idx:
            res_history = self._driver_residuals.get(driver_code, [])
        else:
            res_history = []

        # Lag 1 residual (from previous lap in this stint, bounded to prevent outlier divergence)
        lag1_residual = float(np.clip(res_history[-1], -4.0, 6.0)) if res_history else 0.0

        # Rolling 3-lap trend (slope over t-3 to t-1)
        rolling3_trend = float(self._calc_slope(res_history[-3:])) if len(res_history) >= 3 else 0.0

        # 8. Team historical context
        team_str = str(participant.team or "Red Bull Racing").strip()
        if self.pace_tracker is not None and hasattr(self.pace_tracker, "get_team_offset"):
            team_median_lag1 = float(self.pace_tracker.get_team_offset(team_str))
        else:
            team_median_lag1 = TEAM_PACE_PRIORS.get(team_str, 0.0)

        return {
            "TyreAge": tyre_age,
            "Log_TyreAge": log_tyre_age,
            "StintLap": stint_lap,
            "Compound_Encoded": compound_encoded,
            "RaceProgressFraction": race_progress,
            "TrackTemp": track_temp,
            "AirTemp": air_temp,
            "is_safety_car": is_sc,
            "is_vsc": is_vsc,
            "Lag1_Pace_Residual": lag1_residual,
            "Rolling3_Degradation_Trend": rolling3_trend,
            "Team_Median_Pace_Lag1": team_median_lag1,
        }

    def observe_lap(self, state: RaceState) -> None:
        """
        Record pace residuals once per committed lap boundary.
        Ignores caution laps (SC/VSC), pit laps, and extreme outlier laps.
        """
        cond = state.current_conditions
        if cond and (cond.has_safety_car or cond.has_vsc or cond.has_red_flag):
            return

        current_lap = state.current_lap or 1
        total_laps = state.total_laps_expected or 57
        base_pace = self.get_circuit_base(state)
        fuel_penalty = max(0.0, (total_laps - current_lap) * 0.065)
        expected_non_tyre = base_pace + fuel_penalty

        for driver_code, participant in state.participants.items():
            if not participant.is_active:
                continue

            stint_idx = int(participant.stint or 1)
            if self._driver_stints.get(driver_code) != stint_idx:
                self._driver_stints[driver_code] = stint_idx
                self._driver_residuals[driver_code] = []
                self._last_recorded_lap[driver_code] = 0

            last_lap_time = participant.last_lap_time_seconds
            if (
                last_lap_time is None
                or (isinstance(last_lap_time, float) and math.isnan(last_lap_time))
                or participant.is_pit_in_lap
                or participant.is_pit_out_lap
            ):
                continue

            if self._last_recorded_lap.get(driver_code) == current_lap:
                continue

            # Filter out abnormal laps (> 15s off pace from incidents)
            if abs(last_lap_time - expected_non_tyre) > 15.0:
                continue

            residual = float(last_lap_time - expected_non_tyre)
            self._driver_residuals.setdefault(driver_code, []).append(residual)
            self._last_recorded_lap[driver_code] = current_lap

        if self.pace_tracker is not None and hasattr(self.pace_tracker, "update_from_race_state"):
            self.pace_tracker.update_from_race_state(state, circuit_base=base_pace)

    def predict_degradation(self, state: RaceState, driver: str) -> float | None:
        """
        Predict expected pure tyre degradation (seconds of pace loss) for a driver
        from the current RaceState snapshot.
        """
        if self.model is None:
            raise RuntimeError("Tyre degradation model is not loaded.")

        driver_code = normalize_driver(driver)
        if driver_code is None:
            return None

        participant = state.participants.get(driver_code)
        if participant is None:
            return None

        features = self.build_features(state, participant)
        pred_deg = float(self._predict_batch([features])[0])

        cond = state.current_conditions
        if cond and cond.has_safety_car:
            pred_deg *= SC_TYRE_DEG_SUPPRESSION_FRACTION
        elif cond and cond.has_vsc:
            pred_deg *= VSC_TYRE_DEG_SUPPRESSION_FRACTION

        return pred_deg

    def predict_all(self, state: RaceState) -> dict[str, float]:
        """
        Batch predict pure tyre degradation for all active participants in the race state.
        Returns {driver_code: degradation_seconds}.
        """
        if self.model is None:
            raise RuntimeError("Tyre degradation model is not loaded.")

        rows: list[dict[str, Any]] = []
        driver_codes: list[str] = []

        for driver_code, participant in state.participants.items():
            if not participant.is_active:
                continue
            features = self.build_features(state, participant)
            rows.append(features)
            driver_codes.append(driver_code)

        if not rows:
            return {}

        df_batch = pd.DataFrame(rows)[self.feature_cols]
        preds = self.model.predict(df_batch)

        cond = state.current_conditions
        mult = 1.0
        if cond and cond.has_safety_car:
            mult = SC_TYRE_DEG_SUPPRESSION_FRACTION
        elif cond and cond.has_vsc:
            mult = VSC_TYRE_DEG_SUPPRESSION_FRACTION

        return {d: float(p) * mult for d, p in zip(driver_codes, preds)}

    def predict_lap_time(self, state: RaceState, driver: str, base_pace: float | None = None) -> float | None:
        """
        Reconstruct total expected lap time:
        predicted_lap_time = base_pace + fuel_weight_penalty + predicted_degradation + caution_delta
        """
        deg = self.predict_degradation(state, driver)
        if deg is None:
            return None

        circuit_base = base_pace if base_pace is not None else self.get_circuit_base(state)
        current_lap = state.current_lap or 1
        total_laps = state.total_laps_expected or 57
        fuel_penalty = max(0.0, (total_laps - current_lap) * 0.065)

        caution_delta = 0.0
        cond = state.current_conditions
        if cond and cond.has_safety_car:
            caution_delta = circuit_base * SC_LAP_TIME_MULTIPLIER
        elif cond and cond.has_vsc:
            caution_delta = circuit_base * VSC_LAP_TIME_MULTIPLIER

        return float(circuit_base + fuel_penalty + deg + caution_delta)
