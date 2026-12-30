"""
src/overtake/adapter.py
=======================
Production OvertakeAdapter interface class (Phase 5).

Serves calibrated per-lap overtake probabilities and data-derived dirty air penalties
for any trailing/leading driver pair during race simulation and analysis.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from .features import (
    DEFAULT_CIRCUIT_DIFFICULTY,
    DRS_TRAIN_DIRTY_AIR_MULTIPLIER,
    DRS_TRAIN_PROB_DAMPENING,
    DRS_TRAIN_TYRE_WEAR_MULTIPLIER,
    FEATURES_MODEL_C,
    compute_overtake_features,
    load_circuit_overtake_difficulty,
    resolve_circuit_name,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "Overtake Model"


class OvertakeAdapter:
    """
    Production adapter providing P(overtake | state) and dirty air wake penalties.
    Directly interfaces with RaceScenarioSimulator.
    """

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        model: Any = None,
        calibrator: Any = None,
        feature_names: list[str] | None = None,
        circuit_difficulties: dict[str, float] | None = None,
    ):
        self.model_dir = Path(model_dir)
        self.model = model
        self.calibrator = calibrator
        self.feature_names = feature_names or FEATURES_MODEL_C
        self.circuit_difficulties = circuit_difficulties or {}

        # High-performance simulation inference caches
        self._cache: dict[tuple[Any, ...], float] = {}
        self._dirty_air_cache: dict[tuple[float, str], float] = {}
        self._prewarmed_circuits: set[str] = set()
        self._fast_owner: Any = None
        self._fast_cal_folds: list[tuple[Any, tuple[int, int] | None, np.ndarray, np.ndarray]] | None = None
        self._fast_booster: tuple[Any, tuple[int, int] | None] | None = None

        # If model/calibrator not supplied, attempt to load from disk
        if self.model is None or self.calibrator is None:
            self._load_artifacts()

    def _ensure_fast_predictor(self) -> None:
        owner = (self.calibrator, self.model)
        if owner != self._fast_owner:
            self._fast_owner = owner
            self._fast_cal_folds = None
            self._fast_booster = None

            if self.calibrator is not None and hasattr(self.calibrator, "calibrated_classifiers_"):
                folds: list[tuple[Any, tuple[int, int] | None, np.ndarray, np.ndarray]] = []
                ok = True
                for cc in getattr(self.calibrator, "calibrated_classifiers_", []):
                    est = getattr(cc, "estimator", None)
                    while hasattr(est, "estimator") and not isinstance(est, xgb.XGBModel):
                        est = est.estimator
                    cals = getattr(cc, "calibrators", None)
                    if (
                        isinstance(est, xgb.XGBModel)
                        and cals
                        and hasattr(cals[0], "X_thresholds_")
                        and hasattr(cals[0], "y_thresholds_")
                    ):
                        try:
                            b = est.get_booster()
                            b.set_param({"nthread": 1})
                            best_it = getattr(est, "best_iteration", None)
                            it = (0, int(best_it) + 1) if best_it is not None else None
                            folds.append((b, it, cals[0].X_thresholds_, cals[0].y_thresholds_))
                        except Exception:
                            ok = False
                            break
                    else:
                        ok = False
                        break
                if ok and folds:
                    self._fast_cal_folds = folds
            elif self.calibrator is None and isinstance(self.model, xgb.XGBModel):
                try:
                    b = self.model.get_booster()
                    b.set_param({"nthread": 1})
                    best_it = getattr(self.model, "best_iteration", None)
                    it = (0, int(best_it) + 1) if best_it is not None else None
                    self._fast_booster = (b, it)
                except Exception:
                    self._fast_booster = None

    def prewarm_circuit(self, circuit: str) -> None:
        """Batch-precompute common quantized overtake lookup grid once per circuit."""
        canon_circuit = resolve_circuit_name(circuit)
        if canon_circuit in self._prewarmed_circuits:
            return
        self._ensure_fast_predictor()
        if self._fast_cal_folds is None and self._fast_booster is None:
            return

        gaps = [round(i * 0.1, 1) for i in range(11)]
        paces = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
        tyre_deltas = list(range(-12, 14, 2)) + [16, 20, 24]
        compounds = ("SOFT", "MEDIUM", "HARD")

        rows: list[dict[str, Any]] = []
        keys: list[tuple[Any, ...]] = []
        drs_flags: list[bool] = []
        for g in gaps:
            for p in paces:
                for t in tyre_deltas:
                    for cb in compounds:
                        for ca in compounds:
                            for fresh in (False, True):
                                for drs in (False, True):
                                    key = (g, float(p), float(t), cb, ca, fresh, canon_circuit, False, drs)
                                    if key in self._cache:
                                        continue
                                    rows.append(
                                        compute_overtake_features(
                                            gap_seconds=g,
                                            pace_delta=float(p),
                                            tyre_age_delta=float(t),
                                            compound_behind=cb,
                                            compound_ahead=ca,
                                            is_fresh_tyre_behind=fresh,
                                            circuit=circuit,
                                            is_sc_restart=False,
                                            is_sc=False,
                                            is_vsc=False,
                                            circuit_difficulty_map=self.circuit_difficulties,
                                            is_drs_train=drs,
                                        )
                                    )
                                    keys.append(key)
                                    drs_flags.append(drs)

        if not rows:
            self._prewarmed_circuits.add(canon_circuit)
            return

        arr = np.asarray(
            [[0.0 if (v := r.get(c, 0.0)) is None else float(v) for c in self.feature_names] for r in rows],
            dtype=np.float32,
        )
        np.nan_to_num(arr, copy=False, nan=0.0)
        if self._fast_cal_folds is not None:
            probs = np.zeros(len(rows), dtype=np.float64)
            for b, it, x_t, y_t in self._fast_cal_folds:
                raw = b.inplace_predict(arr, iteration_range=it) if it is not None else b.inplace_predict(arr)
                probs += np.interp(raw, x_t, y_t)
            probs /= len(self._fast_cal_folds)
        else:
            b, it = self._fast_booster  # type: ignore[misc]
            probs = np.asarray(
                b.inplace_predict(arr, iteration_range=it) if it is not None else b.inplace_predict(arr),
                dtype=np.float64,
            )

        for key, prob_val, drs in zip(keys, probs, drs_flags):
            p_out = float(prob_val)
            if drs:
                p_out *= DRS_TRAIN_PROB_DAMPENING
            self._cache[key] = float(np.clip(p_out, 0.001, 0.999))
        self._prewarmed_circuits.add(canon_circuit)

    def _predict_single_proba(self, feat_dict: dict[str, Any]) -> float:
        """Predict overtake probability for a single feature dict using fast booster+interp when available."""
        self._ensure_fast_predictor()

        if self._fast_cal_folds is not None:
            arr = np.asarray(
                [[0.0 if (v := feat_dict.get(c, 0.0)) is None else float(v) for c in self.feature_names]],
                dtype=np.float32,
            )
            np.nan_to_num(arr, copy=False, nan=0.0)
            total = 0.0
            for b, it, x_t, y_t in self._fast_cal_folds:
                raw = float(b.inplace_predict(arr, iteration_range=it)[0]) if it is not None else float(b.inplace_predict(arr)[0])
                total += float(np.interp(raw, x_t, y_t))
            return total / len(self._fast_cal_folds)

        if self._fast_booster is not None:
            b, it = self._fast_booster
            arr = np.asarray(
                [[0.0 if (v := feat_dict.get(c, 0.0)) is None else float(v) for c in self.feature_names]],
                dtype=np.float32,
            )
            np.nan_to_num(arr, copy=False, nan=0.0)
            return float(b.inplace_predict(arr, iteration_range=it)[0]) if it is not None else float(b.inplace_predict(arr)[0])

        df_row = pd.DataFrame([feat_dict])[self.feature_names].fillna(0.0)
        if self.calibrator is not None:
            return float(self.calibrator.predict_proba(df_row)[0, 1])
        return float(self.model.predict_proba(df_row)[0, 1])

    def clear_cache(self) -> None:
        """Clear model memoization caches."""
        self._cache.clear()
        self._dirty_air_cache.clear()
        self._prewarmed_circuits.clear()

    def _load_artifacts(self) -> None:
        """Load trained XGBoost model, calibrator, metadata, and circuit difficulties."""
        if not self.model_dir.exists():
            return

        # 1. Load feature names
        feat_path = self.model_dir / "overtake_feature_names.json"
        if feat_path.exists():
            try:
                with open(feat_path, "r", encoding="utf-8") as f:
                    self.feature_names = json.load(f)
            except Exception:
                self.feature_names = FEATURES_MODEL_C

        # 2. Load circuit difficulty index
        self.circuit_difficulties = load_circuit_overtake_difficulty(self.model_dir)

        # 3. Load Calibrator
        calib_path = self.model_dir / "overtake_calibrator.joblib"
        if calib_path.exists():
            try:
                self.calibrator = joblib.load(calib_path)
            except Exception:
                self.calibrator = None

        # 4. Load base XGBoost Model
        model_path = self.model_dir / "overtake_model.json"
        if model_path.exists():
            try:
                classifier = xgb.XGBClassifier()
                classifier.load_model(str(model_path))
                self.model = classifier
            except Exception:
                self.model = None

    def predict_overtake_probability(
        self,
        gap_seconds: float,
        pace_delta: float,
        tyre_age_delta: float,
        compound_behind: str,
        compound_ahead: str,
        is_fresh_tyre_behind: bool | int,
        circuit: str,
        is_sc_restart: bool | int = False,
        is_sc: bool | int = False,
        is_vsc: bool | int = False,
        rolling_3lap_pace_delta: float | None = None,
        predicted_lap_time_behind: float | None = None,
        predicted_lap_time_ahead: float | None = None,
        predicted_deg_behind: float | None = None,
        predicted_deg_ahead: float | None = None,
        is_drs_train: bool | int = False,
        gap_ahead_to_lead: float | None = None,
    ) -> float:
        """
        Compute calibrated P(overtake) in [0.0, 1.0].

        Parameters
        ----------
        gap_seconds : float
            Current gap between trailing and leading car at lap end.
        pace_delta : float
            Positive if trailing car is faster: lap_time_ahead - lap_time_behind.
        tyre_age_delta : float
            tyre_age_ahead - tyre_age_behind (positive = trailing car fresher).
        compound_behind : str
            Compound string ("SOFT", "MEDIUM", "HARD", etc.).
        compound_ahead : str
            Compound string of car ahead.
        is_fresh_tyre_behind : bool
            True if trailing car is on lap 1 or 2 of stint.
        circuit : str
            Track name or location identifier.
        is_sc_restart : bool
            True if lap is 1 or 2 laps post Safety Car restart.
        is_sc : bool
            True if Safety Car is active.
        is_drs_train : bool
            True if defending car has DRS from a car ahead (< 1.0s gap),
            neutralizing the trailing car's straight-line speed delta.
        gap_ahead_to_lead : float, optional
            Interval from the car ahead to its predecessor. If < 1.0s and gap_seconds < 1.0s,
            automatically triggers DRS train dampening.
        """
        # Under Safety Car, overtaking is illegal
        if is_sc:
            return 0.0

        # Beyond 2.0s gap, probability of an on-track pass on the next lap is negligible
        if gap_seconds > 2.0:
            return 0.001

        # Fast pruning: if trailing car has severe pace disadvantage and no tyre advantage, pass is impossible
        if pace_delta < -0.7 and tyre_age_delta <= 0:
            return 0.001

        # Detect DRS train state
        in_drs_train = bool(is_drs_train) or (
            gap_ahead_to_lead is not None and gap_ahead_to_lead < 1.0 and gap_seconds < 1.0
        )

        canon_circuit = resolve_circuit_name(circuit)
        # Quantize inputs (and clamp plateau tails) for high-performance Monte Carlo memoization
        g_bucket = round(gap_seconds * 10) / 10.0
        p_bucket = max(-1.0, min(3.5, round(pace_delta * 2) / 2.0))
        if -12.0 <= tyre_age_delta <= 12.0:
            t_bucket = round(tyre_age_delta / 2.0) * 2.0
        elif tyre_age_delta < -12.0:
            t_bucket = -12.0
        else:
            t_bucket = min(24.0, round(tyre_age_delta / 4.0) * 4.0)

        cache_key = (
            g_bucket,
            p_bucket,
            t_bucket,
            str(compound_behind).strip().upper(),
            str(compound_ahead).strip().upper(),
            bool(is_fresh_tyre_behind),
            canon_circuit,
            bool(is_sc_restart),
            in_drs_train,
        )
        if cache_key in self._cache:
            return self._cache[cache_key]

        # Check if model or calibrator is available
        if self.calibrator is not None or self.model is not None:
            try:
                feat_dict = compute_overtake_features(
                    gap_seconds=g_bucket,
                    pace_delta=p_bucket,
                    tyre_age_delta=t_bucket,
                    compound_behind=compound_behind,
                    compound_ahead=compound_ahead,
                    is_fresh_tyre_behind=is_fresh_tyre_behind,
                    circuit=circuit,
                    is_sc_restart=is_sc_restart,
                    is_sc=is_sc,
                    is_vsc=is_vsc,
                    rolling_3lap_pace_delta=rolling_3lap_pace_delta,
                    predicted_lap_time_behind=predicted_lap_time_behind,
                    predicted_lap_time_ahead=predicted_lap_time_ahead,
                    predicted_deg_behind=predicted_deg_behind,
                    predicted_deg_ahead=predicted_deg_ahead,
                    circuit_difficulty_map=self.circuit_difficulties,
                    gap_ahead_to_lead=gap_ahead_to_lead,
                    is_drs_train=in_drs_train,
                )
                p_overtake = self._predict_single_proba(feat_dict)

                # If trapped in a DRS train, apply empirical 54.6% dampening
                if in_drs_train:
                    p_overtake *= DRS_TRAIN_PROB_DAMPENING

                prob = float(np.clip(p_overtake, 0.001, 0.999))
                self._cache[cache_key] = prob
                return prob
            except Exception:
                pass

        # Fallback heuristic: smooth logistic sigmoid on pace delta with gap modulation
        # Centred at 0.80s pace advantage threshold
        x = (p_bucket - 0.80) / 0.35
        base_p = 1.0 / (1.0 + math.exp(-max(-6.0, min(6.0, x))))
        gap_penalty = max(0.1, 1.0 - (g_bucket / 1.5))
        prob = float(np.clip(base_p * gap_penalty, 0.001, 0.95))

        if in_drs_train:
            prob = float(np.clip(prob * DRS_TRAIN_PROB_DAMPENING, 0.001, 0.95))

        self._cache[cache_key] = prob
        return prob

    def predict_dirty_air_penalty(
        self,
        gap_seconds: float,
        circuit: str,
        is_drs_train: bool = False,
    ) -> float:
        """
        Returns estimated pace penalty (seconds) suffered by the trailing car
        from dirty air turbulence when following closely without passing.

        Replaces the hardcoded constant 0.35s with a circuit-aware, proximity-modulated penalty.
        If following in a multi-car DRS train, compound wake amplifies dirty air loss (+30%).
        """
        if gap_seconds >= 1.5:
            return 0.0

        canon_circuit = resolve_circuit_name(circuit)
        g_bucket = round(gap_seconds * 10) / 10.0
        dirty_key = (g_bucket, canon_circuit, bool(is_drs_train))
        if dirty_key in self._dirty_air_cache:
            return self._dirty_air_cache[dirty_key]

        difficulty = self.circuit_difficulties.get(canon_circuit, DEFAULT_CIRCUIT_DIFFICULTY)

        # Proximity decay: highest when glued to the gearbox (< 0.5s)
        proximity_factor = float(np.clip(1.0 - (g_bucket / 1.5), 0.0, 1.0))

        # Modulated by circuit difficulty (twisty circuits incur harsher dirty air disruption)
        circuit_multiplier = 0.5 + 0.6 * difficulty
        base_penalty = 0.40 * (proximity_factor ** 0.8) * circuit_multiplier

        # Multi-car compound wake penalty in a DRS train
        if is_drs_train:
            base_penalty *= DRS_TRAIN_DIRTY_AIR_MULTIPLIER

        penalty = float(np.clip(base_penalty, 0.05, 0.85))
        self._dirty_air_cache[dirty_key] = penalty
        return penalty

    def predict_tyre_wake_multiplier(
        self,
        gap_seconds: float,
        is_drs_train: bool = False,
    ) -> float:
        """
        Returns thermal wear multiplier for the trailing car's front tyres.
        Running in turbulent dirty air causes aerodynamic front downforce loss,
        leading to understeer scrub and accelerated thermal surface degradation.

        - Clean air (gap >= 1.5s): 1.00x baseline
        - Single car dirty air (gap < 1.0s): 1.15x (+15% accelerated wear)
        - DRS Train wake (gap < 1.0s and trapped behind DRS): 1.30x (+30% accelerated wear)
        """
        if gap_seconds >= 1.5:
            return 1.0
        if is_drs_train or (gap_seconds < 1.0 and is_drs_train):
            return DRS_TRAIN_TYRE_WEAR_MULTIPLIER
        if gap_seconds < 1.0:
            return 1.15
        # Smooth linear transition between 1.0s and 1.5s
        return float(1.0 + 0.15 * (1.5 - gap_seconds) / 0.5)
