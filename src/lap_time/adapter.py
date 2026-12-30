from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Optional

import joblib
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
    from src.lap_time.pace_tracker import DynamicTeamPaceTracker


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "Lap Time Estimation" / "laptime_model.pkl"
DEFAULT_META_PATH = PROJECT_ROOT / "models" / "Lap Time Estimation" / "laptime_metadata.pkl"

CIRCUIT_ALIASES: dict[str, str] = {
    "silverstone": "Great_Britain",
    "great britain": "Great_Britain",
    "great_britain": "Great_Britain",
    "british": "Great_Britain",
    "british grand prix": "Great_Britain",
    "monza": "Italy",
    "italian": "Italy",
    "italian grand prix": "Italy",
    "italy": "Italy",
    "imola": "Emilia_Romagna",
    "emilia romagna": "Emilia_Romagna",
    "emilia_romagna": "Emilia_Romagna",
    "emilia romagna grand prix": "Emilia_Romagna",
    "yas island": "Abu_Dhabi",
    "abu dhabi": "Abu_Dhabi",
    "abu_dhabi": "Abu_Dhabi",
    "abu dhabi grand prix": "Abu_Dhabi",
    "red bull ring": "Austria",
    "spielberg": "Austria",
    "austria": "Austria",
    "austrian": "Austria",
    "austrian grand prix": "Austria",
    "albert park": "Australia",
    "melbourne": "Australia",
    "australia": "Australia",
    "australian": "Australia",
    "australian grand prix": "Australia",
    "baku": "Azerbaijan",
    "azerbaijan": "Azerbaijan",
    "azerbaijan grand prix": "Azerbaijan",
    "sakhir": "Bahrain",
    "bahrain": "Bahrain",
    "bahrain grand prix": "Bahrain",
    "spa": "Belgium",
    "spa-francorchamps": "Belgium",
    "belgium": "Belgium",
    "belgian": "Belgium",
    "belgian grand prix": "Belgium",
    "interlagos": "Brazil",
    "sao paulo": "Brazil",
    "são paulo": "Brazil",
    "brazil": "Brazil",
    "sao paulo grand prix": "Brazil",
    "montreal": "Canada",
    "circuit gilles villeneuve": "Canada",
    "canada": "Canada",
    "canadian": "Canada",
    "canadian grand prix": "Canada",
    "shanghai": "China",
    "china": "China",
    "chinese": "China",
    "chinese grand prix": "China",
    "hungaroring": "Hungary",
    "budapest": "Hungary",
    "hungary": "Hungary",
    "hungarian": "Hungary",
    "hungarian grand prix": "Hungary",
    "suzuka": "Japan",
    "japan": "Japan",
    "japanese": "Japan",
    "japanese grand prix": "Japan",
    "las vegas": "Las_Vegas",
    "las_vegas": "Las_Vegas",
    "las vegas grand prix": "Las_Vegas",
    "rodriguez": "Mexico",
    "mexico city": "Mexico",
    "mexico": "Mexico",
    "mexico city grand prix": "Mexico",
    "miami": "Miami",
    "miami grand prix": "Miami",
    "monaco": "Monaco",
    "monte carlo": "Monaco",
    "monaco grand prix": "Monaco",
    "zandvoort": "Netherlands",
    "netherlands": "Netherlands",
    "dutch": "Netherlands",
    "dutch grand prix": "Netherlands",
    "losail": "Qatar",
    "lusail": "Qatar",
    "qatar": "Qatar",
    "qatar grand prix": "Qatar",
    "jeddah": "Saudi_Arabia",
    "saudi arabia": "Saudi_Arabia",
    "saudi_arabia": "Saudi_Arabia",
    "saudi arabian grand prix": "Saudi_Arabia",
    "marina bay": "Singapore",
    "singapore": "Singapore",
    "singapore grand prix": "Singapore",
    "catalunya": "Spain",
    "barcelona": "Spain",
    "spain": "Spain",
    "spanish": "Spain",
    "spanish grand prix": "Spain",
    "cota": "United_States",
    "austin": "United_States",
    "united states": "United_States",
    "united_states": "United_States",
    "united states grand prix": "United_States",
    "usa": "United_States",
}

TEAM_ALIASES: dict[str, str] = {
    "red bull": "Red Bull Racing",
    "red bull racing": "Red Bull Racing",
    "ferrari": "Ferrari",
    "scuderia ferrari": "Ferrari",
    "mclaren": "McLaren",
    "mclaren f1 team": "McLaren",
    "mercedes": "Mercedes",
    "mercedes amg": "Mercedes",
    "mercedes-amg": "Mercedes",
    "aston martin": "Aston Martin",
    "aston martin f1 team": "Aston Martin",
    "alpine": "Alpine",
    "alpine f1 team": "Alpine",
    "williams": "Williams",
    "williams racing": "Williams",
    "haas": "Haas F1 Team",
    "haas f1 team": "Haas F1 Team",
    "alfa romeo": "Alfa Romeo",
    "alfa romeo racing": "Alfa Romeo",
    "sauber": "Kick Sauber",
    "kick sauber": "Kick Sauber",
    "alphatauri": "AlphaTauri",
    "scuderia alphatauri": "AlphaTauri",
    "rb": "RB",
    "racing bulls": "Racing Bulls",
}


class LapTimeAdapter:
    """
    Adapter bridging ``RaceState`` runtime snapshots to the dry-lap relative pace
    prediction model trained in ``Lap_Time_Prediction.ipynb``.
    """

    def __init__(
        self,
        model: Any | None = None,
        meta: dict[str, Any] | None = None,
        model_path: str | Path | None = None,
        meta_path: str | Path | None = None,
        pace_tracker: DynamicTeamPaceTracker | None = None,
        use_pace_tracker: bool = True,
    ) -> None:
        if model is not None and meta is not None:
            self.model = model
            self.meta = meta
        else:
            mod_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
            m_path = Path(meta_path) if meta_path else DEFAULT_META_PATH
            if not mod_path.exists():
                # Fallback to local relative path
                mod_path = Path("models") / "Lap Time Estimation" / "laptime_model.pkl"
            if not m_path.exists():
                m_path = Path("models") / "Lap Time Estimation" / "laptime_metadata.pkl"

            if not mod_path.exists():
                raise FileNotFoundError(f"Lap time model not found at {mod_path}")
            if not m_path.exists():
                raise FileNotFoundError(f"Lap time metadata not found at {m_path}")
            self.model = joblib.load(mod_path)
            self.meta = joblib.load(m_path)

        self.circuits_set = set(self.meta["circuits"])
        self.teams_set = set(self.meta["teams"])
        self.dry_compounds = set(self.meta.get("dry_compounds", ["SOFT", "MEDIUM", "HARD"]))
        self.feature_cols = list(self.meta["feature_cols"])
        self.auto_calibrate: bool = True
        self.calibrated_bases: dict[str, float] = {}
        self.implied_history: dict[str, list[float]] = {}
        self._calibrated_laps: dict[str, set[int]] = {}
        self._booster_owner: Any = None
        self._booster: Any = None
        self._iteration_range: tuple[int, int] | None = None
        if pace_tracker is not None:
            self.pace_tracker = pace_tracker
        else:
            # LapTimeAdapter's model already has Team_encoded in its trees.
            # DynamicTeamPaceTracker therefore tracks residual drift relative to the model,
            # initialized at 0.0s so initial predictions match the base model.
            self.pace_tracker = DynamicTeamPaceTracker(priors={t: 0.0 for t in self.teams_set})
        self.use_pace_tracker: bool = use_pace_tracker

    def _predict_batch(self, rows: list[dict[str, Any]]) -> np.ndarray:
        """Predict lap-time deltas for a list of feature dicts using fast XGBoost inplace inference when available."""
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
                return np.asarray(self._booster.inplace_predict(arr, iteration_range=self._iteration_range))
            return np.asarray(self._booster.inplace_predict(arr))

        df_batch = pd.DataFrame(rows)[self.feature_cols]
        return np.asarray(model.predict(df_batch))

    def reset(self) -> None:
        """Reset per-race calibration and residual pace tracker state."""
        self.calibrated_bases.clear()
        self.implied_history.clear()
        self._calibrated_laps.clear()
        if self.pace_tracker is not None and hasattr(self.pace_tracker, "reset"):
            self.pace_tracker.reset()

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
            if cleaned in self.circuits_set:
                return cleaned
            low = cleaned.lower()
            if low in CIRCUIT_ALIASES:
                target = CIRCUIT_ALIASES[low]
                if target in self.circuits_set:
                    return target
            clean_under = cleaned.replace(" ", "_")
            if clean_under in self.circuits_set:
                return clean_under
            for circ in self.circuits_set:
                if circ.lower() in low or low in circ.lower():
                    return circ

        # Fallback: first circuit in metadata
        return self.meta["circuits"][0]

    def resolve_team(self, team_name: str | None) -> str:
        """Resolve the canonical constructor team name."""
        if not team_name:
            return "Red Bull Racing"
        cleaned = str(team_name).strip()
        if cleaned in self.teams_set:
            return cleaned
        low = cleaned.lower()
        if low in TEAM_ALIASES:
            target = TEAM_ALIASES[low]
            if target in self.teams_set:
                return target
        for t in self.teams_set:
            if t.lower() in low or low in t.lower():
                return t
        return "Red Bull Racing"

    def calibrate_from_state(self, state: RaceState) -> float | None:
        """
        Calibrate the track dry baseline dynamically from clean green-flag laps
        in the current RaceState snapshot without requiring practice/qualifying data.
        Returns the calibrated base in seconds, or None if not enough samples yet.
        """
        cond = state.current_conditions
        circuit = self.resolve_circuit(state)
        # Do not calibrate during full-course caution periods
        if cond.has_safety_car or cond.has_vsc or cond.has_red_flag:
            return self.calibrated_bases.get(circuit)

        static_base = float(self.meta["circuit_dry_bases"].get(circuit, 85.0))
        history = self.implied_history.setdefault(circuit, [])
        seen_laps = self._calibrated_laps.setdefault(circuit, set())
        current_lap = int(state.current_lap or 0)

        if current_lap not in seen_laps:
            calib_rows: list[dict[str, Any]] = []
            calib_lts: list[float] = []
            for driver_code, participant in state.participants.items():
                if not participant.is_active or participant.position is None or participant.position > 10:
                    continue
                lt = participant.last_lap_time_seconds
                if lt is None or participant.is_pit_in_lap or participant.is_pit_out_lap:
                    continue
                # Validate lap time is a realistic racing lap (within 15% of expected baseline)
                if not (static_base * 0.85 <= lt <= static_base * 1.25):
                    continue

                feats = self.build_features(state, participant, use_calibrated=False)
                if feats is None:
                    continue
                calib_rows.append(feats)
                calib_lts.append(float(lt))

            if calib_rows:
                deltas = self._predict_batch(calib_rows)
                for lt, delta in zip(calib_lts, deltas):
                    history.append(lt - float(delta))
            seen_laps.add(current_lap)

            if len(history) >= 5:
                # 15th percentile of implied base across clean top-half laps locks onto true dry base
                est_base = float(np.percentile(history, 15))
                self.calibrated_bases[circuit] = est_base
                if self.use_pace_tracker and self.pace_tracker is not None:
                    pred_rows: list[dict[str, Any]] = []
                    pred_drivers: list[str] = []
                    for d_code, p in state.participants.items():
                        if not p.is_active:
                            continue
                        f = self.build_features(state, p, use_calibrated=True)
                        if f is not None:
                            pred_rows.append(f)
                            pred_drivers.append(d_code)
                    preds: dict[str, float] = {}
                    if pred_rows:
                        pred_deltas = self._predict_batch(pred_rows)
                        for d_code, p_delta in zip(pred_drivers, pred_deltas):
                            preds[d_code] = float(est_base + float(p_delta))
                    self.pace_tracker.update_from_race_state(state, predicted_lap_times=preds, circuit_base=est_base)
                return est_base

        return self.calibrated_bases.get(circuit)

    def build_features(
        self, state: RaceState, participant: ParticipantState, use_calibrated: bool = True
    ) -> dict[str, Any] | None:
        """
        Build the 15-feature dictionary for a specific participant on the current lap.
        Returns None if compound is not a dry slick (SOFT, MEDIUM, HARD).
        """
        compound = str(participant.compound or "MEDIUM").strip().upper()
        if compound not in self.dry_compounds:
            return None

        circuit = self.resolve_circuit(state)
        team = self.resolve_team(participant.team)

        lap_number = state.current_lap or 1
        total_laps = state.total_laps_expected or self.meta["race_laps"].get(circuit, 57)
        if total_laps is None or total_laps <= 0:
            total_laps = 57

        tl = participant.tyre_life
        tyre_life = float(tl) if tl is not None and not (isinstance(tl, float) and math.isnan(tl)) else 1.0

        pos = participant.position
        position = int(pos) if pos is not None and not (isinstance(pos, float) and math.isnan(pos)) else 10

        st = participant.stint
        stint_number = int(st) if st is not None and not (isinstance(st, float) and math.isnan(st)) else 1

        is_fresh_tyre = int(participant.fresh_tyre if participant.fresh_tyre is not None else (tyre_life <= 1))

        if use_calibrated and circuit in self.calibrated_bases:
            event_dry_base = self.calibrated_bases[circuit]
        else:
            event_dry_base = float(self.meta["circuit_dry_bases"].get(circuit, 85.0))

        progress_ratio = min(1.0, max(0.0, lap_number / total_laps))
        fuel_load = 110.0 * (1.0 - progress_ratio)
        race_progress_pct = progress_ratio * 100.0
        fuel_tyre_interaction = (fuel_load / 110.0) * tyre_life
        tyre_age_squared = tyre_life ** 2

        try:
            track_encoded = int(self.meta["le_track"].transform([circuit])[0])
        except (ValueError, KeyError):
            track_encoded = 0

        try:
            team_encoded = int(self.meta["le_team"].transform([team])[0])
        except (ValueError, KeyError):
            team_encoded = 0

        return {
            "Track_encoded": track_encoded,
            "Team_encoded": team_encoded,
            "LapNumber": lap_number,
            "TyreLife": tyre_life,
            "tyre_age_squared": tyre_age_squared,
            "Compound_HARD": int(compound == "HARD"),
            "Compound_MEDIUM": int(compound == "MEDIUM"),
            "Compound_SOFT": int(compound == "SOFT"),
            "fuel_load": fuel_load,
            "race_progress_pct": race_progress_pct,
            "stint_number": stint_number,
            "is_fresh_tyre": is_fresh_tyre,
            "Position": position,
            "fuel_tyre_interaction": fuel_tyre_interaction,
            "Event_Dry_Base": event_dry_base,
        }

    def predict_lap_time(self, state: RaceState, driver: str) -> float | None:
        """
        Predict expected dry lap time (seconds) for a driver given the current RaceState snapshot.
        Returns None if driver is inactive, unclassified, or running wet/intermediate tyres.
        """
        if self.auto_calibrate:
            self.calibrate_from_state(state)

        driver_code = normalize_driver(driver)
        if driver_code is None:
            return None

        participant = state.participants.get(driver_code)
        if participant is None:
            return None

        features = self.build_features(state, participant)
        if features is None:
            return None

        event_dry_base = features["Event_Dry_Base"]
        predicted_delta = float(self._predict_batch([features])[0])
        team_offset = (
            self.pace_tracker.get_team_offset(participant.team)
            if self.use_pace_tracker and self.pace_tracker is not None
            else 0.0
        )
        return float(event_dry_base + predicted_delta + team_offset)

    def predict_all(self, state: RaceState) -> dict[str, float]:
        """
        Predict expected dry lap times for all active participants in the current race state.
        Batches predictions for maximum vectorization and performance.
        Returns {driver_code: predicted_lap_time_seconds}.
        """
        if self.auto_calibrate:
            self.calibrate_from_state(state)

        rows: list[dict[str, Any]] = []
        driver_codes: list[str] = []
        bases: list[float] = []
        teams: list[str] = []

        for driver_code, participant in state.participants.items():
            if not participant.is_active:
                continue
            features = self.build_features(state, participant)
            if features is not None:
                rows.append(features)
                driver_codes.append(driver_code)
                bases.append(features["Event_Dry_Base"])
                teams.append(participant.team or "Red Bull Racing")

        if not rows:
            return {}

        deltas = self._predict_batch(rows)

        predictions: dict[str, float] = {}
        for driver_code, base, delta, p_team in zip(driver_codes, bases, deltas, teams):
            team_offset = (
                self.pace_tracker.get_team_offset(p_team)
                if self.use_pace_tracker and self.pace_tracker is not None
                else 0.0
            )
            predictions[driver_code] = float(base + delta + team_offset)

        return predictions
