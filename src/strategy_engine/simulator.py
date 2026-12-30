"""
src/strategy_engine/simulator.py
================================
Component 2: Race Scenario Simulator (Monte Carlo Engine).

Simulates stochastic race evolution across N Monte Carlo rollouts over a
receding horizon H, conditioning on the candidate strategy and race state snapshot.

Integrates (all with graceful fallback if adapter not loaded):
- Lap Time Model (LapTimeAdapter): circuit-specific baseline dry pace
- Tyre Degradation Model (TyreDegAdapter): per-lap XGBoost degradation prediction
  accounting for TrackTemp, AirTemp, team, tyre age, rolling 3-lap trend
- Safety Car / VSC Risk Model (SCRiskAdapter): hazard-based caution sampling
- Opponent Model (OpponentModel via MonteCarloOpponentInterface): calibrated
  P(PIT|state_t) from the trained XGBoost + Bayesian updater, built from
  full opponent state vectors (tyre age, gap, pace trend, SC probability, etc.)

Strict Architectural Boundary:
- Simulates future race states forward from current lap t.
- Zero future-information leakage: never accesses ground-truth laps > t.
- Evaluates candidate plans and returns stochastic outcome distributions.
"""

from __future__ import annotations

import copy
import math
import random
from typing import Any, Optional
import numpy as np

try:
    from race_state.models import CurrentConditions, ParticipantState, RaceState, normalize_driver
except ImportError:
    from src.race_state.models import CurrentConditions, ParticipantState, RaceState, normalize_driver

try:
    from lap_time.adapter import LapTimeAdapter
except ImportError:
    LapTimeAdapter = None

try:
    from tyre_deg.adapter import TyreDegAdapter
except ImportError:
    TyreDegAdapter = None

try:
    from sc_risk.adapter import SCRiskAdapter
except ImportError:
    SCRiskAdapter = None

try:
    from opponent_model.mc_interface import MonteCarloOpponentInterface
    from opponent_model.model import OpponentModel
except ImportError:
    MonteCarloOpponentInterface = None
    OpponentModel = None

try:
    from overtake.adapter import OvertakeAdapter
except ImportError:
    try:
        from src.overtake.adapter import OvertakeAdapter
    except ImportError:
        OvertakeAdapter = None

try:
    from pitstop.adapter import PitstopAdapter
except ImportError:
    try:
        from src.pitstop.adapter import PitstopAdapter
    except ImportError:
        PitstopAdapter = None

from .types import RolloutOutcome, SimulationResult, Strategy, StrategyEngineConfig



class RaceScenarioSimulator:
    """
    Stochastic Monte Carlo Race Scenario Simulator.
    """

    def __init__(
        self,
        config: StrategyEngineConfig | None = None,
        lap_time_adapter: Any = None,
        tyre_deg_adapter: Any = None,
        sc_risk_adapter: Any = None,
        opponent_interface: Any = None,
        overtake_adapter: Any = None,
        pitstop_adapter: Any = None,
        pace_tracker: Any = None,
        default_rollouts: int = 150,
        random_seed: int | None = 42,
    ):
        self.config = config or StrategyEngineConfig()
        self.default_rollouts = default_rollouts or self.config.default_n_rollouts
        self.random_seed = random_seed

        # Upstream model integrations
        self.lap_time_adapter = lap_time_adapter
        self.tyre_deg_adapter = tyre_deg_adapter
        self.sc_risk_adapter = sc_risk_adapter
        self.opponent_interface = opponent_interface
        self.overtake_adapter = overtake_adapter
        self.pitstop_adapter = pitstop_adapter

        # Dynamic Team Pace Tracker
        # Note: LapTimeAdapter's own pace_tracker uses zero priors because its XGBoost
        # trees already include Team_encoded. Since this simulator builds pace from the
        # team-agnostic scalar circuit_base, keep a dedicated tracker with real priors
        # unless one is explicitly injected.
        if pace_tracker is not None:
            self.pace_tracker = pace_tracker
        else:
            try:
                from lap_time.pace_tracker import DynamicTeamPaceTracker
                self.pace_tracker = DynamicTeamPaceTracker()
            except Exception:
                try:
                    from src.lap_time.pace_tracker import DynamicTeamPaceTracker
                    self.pace_tracker = DynamicTeamPaceTracker()
                except Exception:
                    self.pace_tracker = None

        # Compound baseline pace offsets relative to Medium
        self._compound_pace_offset = {
            "SOFT": -0.65,    # Soft is ~0.65s faster when new
            "MEDIUM": 0.0,    # Baseline reference
            "HARD": +0.55,    # Hard is ~0.55s slower when new
        }

        # Compound degradation rate multipliers (seconds/lap wear slope)
        self._compound_deg_rate = {
            "SOFT": 0.085,
            "MEDIUM": 0.045,
            "HARD": 0.025,
        }

        # Simulation memoization caches for model predictions across rollouts
        self._deg_cache: dict[tuple[Any, ...], float | None] = {}
        self._opp_pit_cache: dict[tuple[str, str, int, int, bool, bool, bool], float | None] = {}
        self._overtake_cache: dict[tuple[Any, ...], float] = {}
        self._team_offset_cache: dict[str, float] = {}
        self._pit_loss_cache: dict[tuple[str, str], float] = {}
        self._max_age_cache: dict[str, int] = {}
        self._opp_accepts_rng: bool | None = None
        self._opp_iface_checked: Any = None

    def clear_cache(self, include_overtake: bool = True) -> None:
        """Clear model inference memoization caches."""
        self._deg_cache.clear()
        self._opp_pit_cache.clear()
        self._team_offset_cache.clear()
        self._pit_loss_cache.clear()
        self._max_age_cache.clear()
        if include_overtake:
            self._overtake_cache.clear()
            if self.overtake_adapter is not None and hasattr(self.overtake_adapter, "clear_cache"):
                self.overtake_adapter.clear_cache()

    def _get_cached_team_offset(self, team: Any) -> float:
        """Return team pace offset with per-evaluation memoization."""
        team_str = str(team or "Racing Team")
        cached = self._team_offset_cache.get(team_str)
        if cached is not None:
            return cached
        if self.pace_tracker is not None and hasattr(self.pace_tracker, "get_team_offset"):
            val = float(self.pace_tracker.get_team_offset(team_str))
        else:
            low = team_str.lower()
            val = (
                -0.45 if any(t in low for t in ("mclaren", "red bull", "ferrari", "mercedes"))
                else (0.40 if any(t in low for t in ("kick", "sauber", "haas", "williams")) else 0.0)
            )
        self._team_offset_cache[team_str] = val
        return val

    def _get_cached_pit_loss(self, state: RaceState | None, team: Any) -> float:
        """Return circuit/team mean pit loss with memoization."""
        if self.pitstop_adapter is None:
            return float(self.config.pit_loss_green_seconds)
        circuit_name = (state.location or state.grand_prix) if state is not None else None
        key = (str(circuit_name or ""), str(team or ""))
        cached = self._pit_loss_cache.get(key)
        if cached is not None:
            return cached
        val = float(self.pitstop_adapter.predict_mean_duration(circuit=circuit_name, team=team))
        self._pit_loss_cache[key] = val
        return val

    def _ensure_max_age_cache(self) -> dict[str, int]:
        """Return mapping of compound -> max tyre age, built from active config."""
        if not self._max_age_cache:
            self._max_age_cache = {
                c: self.config.get_max_tyre_age(c)
                for c in ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET")
            }
        return self._max_age_cache

    # ------------------------------------------------------------------
    # Adapter Integration Helpers
    # ------------------------------------------------------------------

    def _prewarm_tyre_deg_cache(
        self,
        state: RaceState,
        initial_cars: dict[str, dict[str, Any]],
        start_lap: int,
        end_lap: int,
        total_laps: int,
    ) -> None:
        """Batch-precompute TyreDegAdapter predictions for the simulation window in one XGBoost pass."""
        if (
            self.tyre_deg_adapter is None
            or not hasattr(self.tyre_deg_adapter, "_predict_batch")
            or not hasattr(self.tyre_deg_adapter, "build_features")
            or getattr(self.tyre_deg_adapter, "model", None) is None
        ):
            return

        current_cond = getattr(state, "current_conditions", None)
        synth_cond = CurrentConditions(
            track_temp=current_cond.track_temp if current_cond and current_cond.track_temp is not None else 30.0,
            air_temp=current_cond.air_temp if current_cond and current_cond.air_temp is not None else 25.0,
            has_safety_car=False,
            has_vsc=False,
        )
        synth_state = RaceState(
            current_lap=start_lap,
            total_laps_expected=total_laps,
            grand_prix=getattr(state, "grand_prix", None),
            location=getattr(state, "location", None),
            current_conditions=synth_cond,
        )

        lap_buckets = sorted({min(total_laps, (l // 4) * 4 + 2) for l in range(start_lap, end_lap + 1)})
        rows: list[dict[str, Any]] = []
        keys: list[tuple[Any, ...]] = []

        # 1. Initial-stint combinations (driver-specific residual history, current compound only)
        for d_code, car in initial_cars.items():
            comp = str(car.get("compound", "MEDIUM")).upper()
            init_stint = int(car.get("stint", 1))
            init_age = int(car.get("tyre_age", 1))
            max_age_limit = min(55, init_age + (end_lap - start_lap) + 4)
            p = ParticipantState(
                driver=d_code,
                team=car.get("team", "Racing Team"),
                position=int(car.get("position", 5)),
                compound=comp,
                tyre_life=float(init_age),
                stint=float(init_stint),
                pit_count=int(car.get("pit_count", 0)),
                last_lap_time_seconds=float(car.get("last_lap_time", 85.0)),
                laps_since_last_pit=init_age,
                is_active=True,
            )
            for lb in lap_buckets:
                synth_state.current_lap = lb
                max_reach = min(max_age_limit, init_age + max(2, lb - start_lap + 5))
                for age in range(init_age, max_reach + 1):
                    ck = (d_code, comp, age, lb, 1)
                    if ck in self._deg_cache:
                        continue
                    p.tyre_life = float(age)
                    p.laps_since_last_pit = age
                    rows.append(self.tyre_deg_adapter.build_features(synth_state, p))
                    keys.append(ck)

        # 2. Future-stint combinations (shared per team since residuals start at 0 on fresh stint)
        seen_teams: dict[str, str] = {}
        for d_code, car in initial_cars.items():
            t = str(car.get("team", "Racing Team"))
            if t not in seen_teams:
                seen_teams[t] = d_code

        for team_name, rep_driver in seen_teams.items():
            p = ParticipantState(
                driver=rep_driver,
                team=team_name,
                position=5,
                compound="MEDIUM",
                tyre_life=0.0,
                stint=99.0,
                pit_count=1,
                last_lap_time_seconds=85.0,
                laps_since_last_pit=0,
                is_active=True,
            )
            for comp in ("SOFT", "MEDIUM", "HARD"):
                p.compound = comp
                max_c_age = min(52, self.config.get_max_tyre_age(comp) + 6)
                for lb in lap_buckets:
                    synth_state.current_lap = lb
                    for age in range(0, max_c_age + 1):
                        ck = (team_name, comp, age, lb, 0)
                        if ck in self._deg_cache:
                            continue
                        p.tyre_life = float(age)
                        p.laps_since_last_pit = age
                        rows.append(self.tyre_deg_adapter.build_features(synth_state, p))
                        keys.append(ck)

        if not rows:
            return
        try:
            preds = self.tyre_deg_adapter._predict_batch(rows)
            for ck, pred in zip(keys, preds):
                self._deg_cache[ck] = float(pred)
        except Exception:
            pass

    def _get_tyre_deg_from_adapter(
        self,
        state: RaceState | None,
        car: dict[str, Any],
        sim_lap: int,
        total_laps: int,
    ) -> float | None:
        """
        Query TyreDegAdapter for predicted tyre degradation (seconds) for a simulated car.

        Builds a synthetic ParticipantState matching the car's current simulated state
        and calls predict_degradation(). The adapter uses its trained XGBoost model which
        accounts for TrackTemp, AirTemp, team identity, tyre age, and rolling pace trends.

        Returns None if adapter unavailable or errors — caller falls back to hardcoded formula.
        """
        if self.tyre_deg_adapter is None:
            return None
        lap_bucket = min(total_laps, (int(sim_lap) // 4) * 4 + 2)
        init_stint = int(car.get("_initial_stint", car.get("stint", 1)))
        is_initial = 1 if int(car.get("stint", 1)) == init_stint else 0
        driver_key = str(car.get("driver", "")) if is_initial else str(car.get("team", "Racing Team"))
        cache_key = (
            driver_key,
            str(car.get("compound", "")),
            int(car.get("tyre_age", 0)),
            lap_bucket,
            is_initial,
        )
        if cache_key in self._deg_cache:
            return self._deg_cache[cache_key]
        try:
            synth_participant = ParticipantState(
                driver=car["driver"],
                team=car.get("team", "Racing Team"),
                position=int(car.get("position", 5)),
                compound=car["compound"],
                tyre_life=float(car["tyre_age"]),
                stint=float(car.get("stint", 1)),
                pit_count=int(car.get("pit_count", 0)),
                last_lap_time_seconds=float(car.get("last_lap_time", 85.0)),
                laps_since_last_pit=int(car["tyre_age"]),
                is_active=True,
            )
            # Lightweight synthetic RaceState for the current simulated lap (clean condition for baseline deg)
            current_cond = getattr(state, "current_conditions", None) if state is not None else None
            synth_cond = CurrentConditions(
                track_temp=current_cond.track_temp if current_cond and current_cond.track_temp is not None else 30.0,
                air_temp=current_cond.air_temp if current_cond and current_cond.air_temp is not None else 25.0,
                has_safety_car=False,
                has_vsc=False,
            )
            synth_state = RaceState(
                current_lap=lap_bucket,
                total_laps_expected=total_laps,
                grand_prix=getattr(state, "grand_prix", None) if state is not None else None,
                location=getattr(state, "location", None) if state is not None else None,
                current_conditions=synth_cond,
            )
            synth_state.participants[car["driver"]] = synth_participant
            deg = self.tyre_deg_adapter.predict_degradation(synth_state, car["driver"])
            val = float(deg) if deg is not None else None
            self._deg_cache[cache_key] = val
            return val
        except Exception:
            self._deg_cache[cache_key] = None
            return None

    def _build_opp_state_dict(
        self,
        opp_compound: str,
        opp_tyre_age: float,
        opp_pit_count: int,
        opp_pos: int,
        opp_pace: float,
        opp_gap_to_leader: float,
        opp_cum_time: float,
        opp_team: Any,
        ego_pos: int,
        ego_compound: str,
        ego_tyre_age: float,
        ego_pace: float,
        ego_cum_time: float,
        ego_recently_pitted: int,
        state: RaceState | None,
        sim_lap: int,
        total_laps: int,
        sc_prob: float,
        is_sc: bool,
        track_temp: float,
        air_temp: float,
        cond_sc: bool,
        cond_vsc: bool,
    ) -> dict[str, Any]:
        """Construct OpponentModel feature dict for one (opponent, compound, age, lap) query."""
        remaining = max(1, total_laps - sim_lap)
        nominal_stint = {"SOFT": 18, "MEDIUM": 28, "HARD": 38}.get(opp_compound, 28)
        deg_slope = self._compound_deg_rate.get(opp_compound, 0.045)
        pred_deg = deg_slope * opp_tyre_age
        ego_deg_slope = self._compound_deg_rate.get(ego_compound, 0.045)

        return {
            "lap_number": sim_lap,
            "remaining_laps": remaining,
            "race_progress_fraction": min(1.0, sim_lap / max(1, total_laps)),
            "position": opp_pos,
            "tyre_compound": opp_compound,
            "tyre_age": opp_tyre_age,
            "tyre_age_squared": opp_tyre_age * opp_tyre_age,
            "laps_since_last_pit": opp_tyre_age,
            "pit_count": opp_pit_count,
            "last_lap_time": opp_pace,
            "rolling_3_lap_avg": opp_pace,
            "predicted_lap_time": opp_pace,
            "predicted_degradation": pred_deg,
            "predicted_lap_time_t1": opp_pace,
            "predicted_degradation_t1": deg_slope * (opp_tyre_age + 1.0),
            "is_safety_car": 1 if (is_sc or cond_sc) else 0,
            "is_vsc": 1 if cond_vsc else 0,
            "p_sc_h1": float(np.clip(sc_prob, 0.0, 1.0)),
            "p_vsc_h1": float(np.clip(sc_prob * 0.5, 0.0, 1.0)),
            "p_sc_h3": float(np.clip(1.0 - (1.0 - sc_prob) ** 3, 0.0, 1.0)),
            "track_temp": track_temp,
            "air_temp": air_temp,
            "rainfall": 0.0,
            "pit_loss_seconds": self._get_cached_pit_loss(state, opp_team),
            "gap_ahead": max(0.0, opp_gap_to_leader - 2.0),
            "gap_behind": 2.0,
            "ego_position": ego_pos,
            "gap_to_ego": abs(opp_cum_time - ego_cum_time),
            "ego_tyre_age": ego_tyre_age,
            "ego_predicted_pace": ego_pace,
            "ego_predicted_deg": ego_deg_slope * ego_tyre_age,
            "ego_recently_pitted": ego_recently_pitted,
            "laps_past_nominal": max(0.0, opp_tyre_age - nominal_stint),
            "tyre_life_fraction": min(1.0, opp_tyre_age / max(1, nominal_stint)),
            "field_median_lap_time": opp_pace,
        }

    def _prewarm_opp_pit_cache(
        self,
        state: RaceState,
        initial_cars: dict[str, dict[str, Any]],
        ego_code: str,
        tier1_drivers: list[str],
        start_lap: int,
        total_laps: int,
        sc_prob: float,
    ) -> None:
        """Batch-precompute OpponentModel pit probabilities across tier-1 cars and race laps."""
        if self.opponent_interface is None:
            return
        opp_model = getattr(self.opponent_interface, "opponent_model", None)
        if opp_model is None or not hasattr(opp_model, "predict_batch"):
            return

        ego = initial_cars.get(ego_code, {})
        ego_pos = int(ego.get("position", 5))
        ego_comp = str(ego.get("compound", "MEDIUM"))
        ego_age = float(ego.get("tyre_age", 5.0))
        ego_pace = float(ego.get("last_lap_time", 85.0))
        ego_cum = float(ego.get("cumulative_race_time", 0.0))

        cond = getattr(state, "current_conditions", None)
        track_temp = float(cond.track_temp) if cond and getattr(cond, "track_temp", None) is not None else 30.0
        air_temp = float(cond.air_temp) if cond and getattr(cond, "air_temp", None) is not None else 25.0
        cond_sc = bool(cond and getattr(cond, "has_safety_car", False))
        cond_vsc = bool(cond and getattr(cond, "has_vsc", False))
        sc_high = bool(sc_prob > 0.05)

        start_lb = start_lap // 4
        end_lb = total_laps // 4
        dry_comps = ("SOFT", "MEDIUM", "HARD")

        keys: list[tuple[str, str, int, int, bool, bool, bool]] = []
        payloads: list[dict[str, Any]] = []

        for opp_code in tier1_drivers:
            if opp_code == ego_code or opp_code not in initial_cars:
                continue
            opp = initial_cars[opp_code]
            init_comp = str(opp.get("compound", "MEDIUM"))
            init_age = max(1, int(opp.get("tyre_age", 1)))
            init_pits = int(opp.get("pit_count", 0))
            opp_pos = int(opp.get("position", 5))
            opp_pace = float(opp.get("last_lap_time", 85.0))
            opp_gap_l = float(opp.get("gap_to_leader", 5.0))
            opp_cum = float(opp.get("cumulative_race_time", 0.0))
            opp_team = opp.get("team")

            comp_candidates = (init_comp,) + tuple(c for c in dry_comps if c != init_comp)
            for lb in range(start_lb, end_lb + 1):
                rep_lap = max(start_lap, min(total_laps, lb * 4 + 2))
                max_elapsed = max(0, rep_lap - start_lap) + 4
                ego_pitted_opts = (False,) if lb == start_lb else (False, True)
                for comp in comp_candidates:
                    if comp == init_comp:
                        age_lo, age_hi = init_age, min(42, init_age + max_elapsed)
                    else:
                        age_lo, age_hi = 1, min(42, max_elapsed)
                    if age_hi < age_lo:
                        continue
                    for age in range(age_lo, age_hi + 1):
                        for ego_pitted in ego_pitted_opts:
                            ck = (opp_code, comp, age, lb, sc_high, False, ego_pitted)
                            if ck in self._opp_pit_cache:
                                continue
                            keys.append(ck)
                            payloads.append(
                                self._build_opp_state_dict(
                                    opp_compound=comp,
                                    opp_tyre_age=float(age),
                                    opp_pit_count=init_pits if comp == init_comp else max(1, init_pits + 1),
                                    opp_pos=opp_pos,
                                    opp_pace=opp_pace,
                                    opp_gap_to_leader=opp_gap_l,
                                    opp_cum_time=opp_cum,
                                    opp_team=opp_team,
                                    ego_pos=ego_pos,
                                    ego_compound=ego_comp,
                                    ego_tyre_age=ego_age,
                                    ego_pace=ego_pace,
                                    ego_cum_time=ego_cum,
                                    ego_recently_pitted=1 if ego_pitted else 0,
                                    state=state,
                                    sim_lap=rep_lap,
                                    total_laps=total_laps,
                                    sc_prob=sc_prob,
                                    is_sc=False,
                                    track_temp=track_temp,
                                    air_temp=air_temp,
                                    cond_sc=cond_sc,
                                    cond_vsc=cond_vsc,
                                )
                            )

        if not payloads:
            return
        try:
            preds = opp_model.predict_batch(payloads)
            for ck, pred in zip(keys, preds):
                p_pit = float(pred.get("p_pit", 0.05))
                self._opp_pit_cache[ck] = max(1e-4, min(1.0 - 1e-4, p_pit))
        except Exception:
            pass

    def _get_opponent_pit_prob(
        self,
        opp: dict[str, Any],
        ego: dict[str, Any],
        state: RaceState | None,
        sim_lap: int,
        total_laps: int,
        sc_prob: float,
        is_sc: bool = False,
    ) -> float | None:
        """
        Query OpponentModel for calibrated P(PIT|state_t) for an opponent car.

        Builds the full feature dict required by OpponentModel.predict() — including
        tyre state, gap context, SC probability, ego state, and derived strategic
        features (laps_past_nominal, tyre_life_fraction, cost_of_staying, etc. are
        computed inside OpponentModel.predict via compute_derived_features).

        Returns None if model unavailable or errors — caller falls back to heuristic.
        """
        if self.opponent_interface is None:
            return None
        opp_model = getattr(self.opponent_interface, "opponent_model", None)
        if opp_model is None:
            return None
        ego_pitted = bool(ego.get("pit_count", 0))
        cache_key = (
            str(opp.get("driver", "")),
            str(opp.get("compound", "MEDIUM")),
            int(opp.get("tyre_age", 1)),
            sim_lap // 4,
            bool(sc_prob > 0.05),
            bool(is_sc),
            ego_pitted,
        )
        if cache_key in self._opp_pit_cache:
            return self._opp_pit_cache[cache_key]
        try:
            cond = getattr(state, "current_conditions", None)
            track_temp = float(cond.track_temp) if cond and getattr(cond, "track_temp", None) is not None else 30.0
            air_temp = float(cond.air_temp) if cond and getattr(cond, "air_temp", None) is not None else 25.0
            cond_sc = bool(cond and getattr(cond, "has_safety_car", False))
            cond_vsc = bool(cond and getattr(cond, "has_vsc", False))

            opp_state_dict = self._build_opp_state_dict(
                opp_compound=str(opp.get("compound", "MEDIUM")),
                opp_tyre_age=float(opp.get("tyre_age", 1.0)),
                opp_pit_count=int(opp.get("pit_count", 0)),
                opp_pos=int(opp.get("position", 5)),
                opp_pace=float(opp.get("last_lap_time", 85.0)),
                opp_gap_to_leader=float(opp.get("gap_to_leader", 5.0)),
                opp_cum_time=float(opp.get("cumulative_race_time", 0.0)),
                opp_team=opp.get("team"),
                ego_pos=int(ego.get("position", 5)),
                ego_compound=str(ego.get("compound", "MEDIUM")),
                ego_tyre_age=float(ego.get("tyre_age", 5.0)),
                ego_pace=float(ego.get("last_lap_time", 85.0)),
                ego_cum_time=float(ego.get("cumulative_race_time", 0.0)),
                ego_recently_pitted=1 if ego_pitted else 0,
                state=state,
                sim_lap=sim_lap,
                total_laps=total_laps,
                sc_prob=sc_prob,
                is_sc=is_sc,
                track_temp=track_temp,
                air_temp=air_temp,
                cond_sc=cond_sc,
                cond_vsc=cond_vsc,
            )
            pred = opp_model.predict(opp_state_dict)
            p_pit = float(pred.get("p_pit", 0.05))
            val = max(1e-4, min(1.0 - 1e-4, p_pit))
            self._opp_pit_cache[cache_key] = val
            return val
        except Exception:
            self._opp_pit_cache[cache_key] = None
            return None

    def _init_simulation_state(
        self,
        state: RaceState,
        ego_driver: str,
    ) -> tuple[dict[str, dict[str, Any]], str, list[str]]:
        """
        Extract active cars, baseline timings, and classify field into tiers.
        """
        ego_code = normalize_driver(ego_driver) or "EGO"
        total_laps = state.total_laps_expected or 57
        current_lap = state.current_lap or 1

        cars: dict[str, dict[str, Any]] = {}
        for d_code, p in state.participants.items():
            if not p.is_active:
                continue
            pos = int(p.position) if p.position is not None else 10
            gap_to_lead = float(p.gap_to_leader_seconds) if p.gap_to_leader_seconds is not None else float((pos - 1) * 2.0)
            compound = str(p.compound or "MEDIUM").upper()
            tyre_life = float(p.tyre_life if p.tyre_life is not None else 1.0)
            pit_count = int(p.pit_count if p.pit_count is not None else 0)

            # Establish initial cumulative race time proxy
            # Base lap time: use recent lap time or default ~85.0s
            last_lt = float(p.last_lap_time_seconds) if p.last_lap_time_seconds is not None else 85.0
            cum_time = float(p.total_race_time_seconds) if p.total_race_time_seconds is not None else (gap_to_lead + current_lap * 85.0)

            cars[d_code] = {
                "driver": d_code,
                "team": str(p.team or "Racing Team"),
                "position": pos,
                "gap_to_leader": gap_to_lead,
                "cumulative_race_time": cum_time,
                "compound": compound,
                "tyre_age": tyre_life,
                "stint": int(p.stint or 1),
                "_initial_stint": int(p.stint or 1),
                "pit_count": pit_count,
                "last_lap_time": last_lt,
                "is_active": True,
            }

        # If ego car is somehow missing from participants, add with defaults
        if ego_code not in cars:
            cars[ego_code] = {
                "driver": ego_code,
                "team": "Ego Team",
                "position": 5,
                "gap_to_leader": 8.0,
                "cumulative_race_time": 8.0 + current_lap * 85.0,
                "compound": "MEDIUM",
                "tyre_age": 10.0,
                "stint": 1,
                "pit_count": 0,
                "last_lap_time": 85.0,
                "is_active": True,
            }

        ego_pos = cars[ego_code]["position"]

        # Identify Tier 1 rivals: cars within config window of ego position
        tier1_drivers = [
            d for d, c in cars.items()
            if d != ego_code and abs(c["position"] - ego_pos) <= max(self.config.tier1_window_ahead, self.config.tier1_window_behind)
        ]

        return cars, ego_code, tier1_drivers

    def _estimate_lap_pace(
        self,
        car: dict[str, Any],
        lap_num: int,
        total_laps: int,
        circuit_base: float,
        is_sc: bool,
        is_vsc: bool,
        is_pitting: bool,
        rng: np.random.RandomState,
        state: RaceState | None = None,
    ) -> float:
        """
        Estimate the total lap time for a car on a specific simulated lap.
        Integrates Lap Time baseline, fuel load penalty, tyre degradation, and caution regime.

        Tyre degradation is sourced from TyreDegAdapter (XGBoost model) when available,
        falling back to the hardcoded formula if the adapter is not loaded or fails.
        """
        compound = car["compound"]
        tyre_age = car["tyre_age"]

        # 1. Base dry pace + compound pace offset + dynamic team pace offset
        comp_offset = self._compound_pace_offset.get(compound, 0.0)
        team_offset = self._get_cached_team_offset(car.get("team"))
        base = circuit_base + comp_offset + team_offset

        # 2. Fuel consumption weight penalty (burns off linearly)
        fuel_penalty = max(0.0, (total_laps - lap_num) * self.config.fuel_penalty_per_lap_seconds)

        # 3. Tyre degradation pace loss
        # --- Try TyreDegAdapter (XGBoost model with TrackTemp, AirTemp, team, rolling trend) ---
        adapter_deg = (
            self._get_tyre_deg_from_adapter(state, car, lap_num, total_laps)
            if state is not None else None
        )
        if adapter_deg is not None:
            tyre_deg = float(adapter_deg)
        else:
            # Fallback: hardcoded empirical formula
            deg_slope = self._compound_deg_rate.get(compound, 0.045)
            tyre_deg = deg_slope * tyre_age + 0.008 * (tyre_age ** 1.3)

        # Cliff penalty if tyre age exceeds compound limit (applies regardless of deg source)
        max_age = self._ensure_max_age_cache().get(compound) or self.config.get_max_tyre_age(compound)
        if tyre_age > max_age:
            cliff_excess = tyre_age - max_age
            tyre_deg += 0.35 * (cliff_excess ** 1.5)

        # Caution degradation suppression: reduced mechanical/thermal stress under SC/VSC
        if is_sc:
            tyre_deg *= self.config.sc_deg_suppression_fraction
        elif is_vsc:
            tyre_deg *= self.config.vsc_deg_suppression_fraction

        # 4. Caution regime delta (proportional to circuit base pace)
        caution_delta = 0.0
        if is_sc:
            if self.config.sc_lap_time_delta_seconds is not None:
                caution_delta = self.config.sc_lap_time_delta_seconds
            else:
                mult = self.config.sc_lap_time_multiplier
                factor = (mult - 1.0) if mult >= 1.0 else mult
                caution_delta = circuit_base * factor
        elif is_vsc:
            if self.config.vsc_lap_time_delta_seconds is not None:
                caution_delta = self.config.vsc_lap_time_delta_seconds
            else:
                mult = self.config.vsc_lap_time_multiplier
                factor = (mult - 1.0) if mult >= 1.0 else mult
                caution_delta = circuit_base * factor

        # 5. Pit lane time loss
        pit_delta = 0.0
        if is_pitting:
            if self.pitstop_adapter is not None:
                circuit_name = (state.location or state.grand_prix) if state is not None else None
                team_name = car.get("team")
                pit_delta = self.pitstop_adapter.sample_pit_duration(
                    circuit=circuit_name,
                    team=team_name,
                    is_sc=is_sc,
                    is_vsc=is_vsc,
                    rng=rng,
                )
            else:
                pit_delta = self.config.pit_loss_sc_seconds if (is_sc or is_vsc) else self.config.pit_loss_green_seconds

        # 6. Driver consistency noise
        noise = rng.normal(0.0, self.config.lap_time_noise_std)

        total_lap_time = base + fuel_penalty + tyre_deg + caution_delta + pit_delta + noise
        return float(max(40.0, total_lap_time))

    def _get_sc_hazard_prob(self, state: RaceState, lap_num: int) -> float:
        """
        Obtain Safety Car probability for the simulated lap.
        Uses SCRiskAdapter if available, or circuit progress prior fallback.
        """
        if self.sc_risk_adapter is not None:
            try:
                H_t = self.sc_risk_adapter.build_H_t(state)
                # Historical prior logit or live feature proxy
                logit = float(H_t.get("logit_p_sc_hist", -3.5))
                # Sigmoid transform: 1 / (1 + exp(-logit))
                p = 1.0 / (1.0 + math.exp(-max(-6.0, min(6.0, logit))))
                return float(np.clip(p, 0.01, 0.15))
            except Exception:
                pass
        # Empirical baseline F1 SC probability per lap (~2.5% - 3.5%)
        return 0.028

    def _run_single_rollout(
        self,
        rollout_id: int,
        initial_cars: dict[str, dict[str, Any]],
        ego_driver: str,
        strategy: Strategy,
        horizon_laps: int,
        current_lap: int,
        total_laps: int,
        circuit_base: float,
        sc_hazard_prob: float,
        tier1_drivers: list[str],
        rng: np.random.RandomState,
        py_random: random.Random,
        state: RaceState | None = None,
    ) -> RolloutOutcome:
        """
        Execute a single forward stochastic rollout over the horizon.
        Zero future-information leakage: step-by-step state propagation.
        """
        cars = {d: dict(c) for d, c in initial_cars.items()}
        initial_ego_pos = cars[ego_driver]["position"]

        sc_remaining_laps = 0
        vsc_remaining_laps = 0
        sc_ever_deployed = False
        vsc_ever_deployed = False
        opponent_pitted_in_rollout = False
        pit_stops_executed = 0

        # Create planned pit lookup for ego: lap -> target_compound
        ego_pit_plan: dict[int, str] = {}
        for stint in strategy.stints:
            if stint.start_lap > current_lap:
                ego_pit_plan[stint.start_lap] = stint.compound
        # Also map from strategy.pit_laps directly if stints didn't cover
        if not ego_pit_plan and strategy.pit_laps:
            for idx, pl in enumerate(strategy.pit_laps):
                if len(strategy.compounds) == len(strategy.pit_laps) + 1 and idx + 1 < len(strategy.compounds):
                    target_comp = str(strategy.compounds[idx + 1]).upper()
                elif idx < len(strategy.compounds):
                    target_comp = str(strategy.compounds[idx]).upper()
                else:
                    target_comp = "HARD"
                ego_pit_plan[pl] = target_comp

        # Safety Car restart tracking
        sc_restart_counter = 0
        was_sc = False
        peak_wear_ratio = float(
            cars[ego_driver]["tyre_age"] / max(1, self.config.get_max_tyre_age(cars[ego_driver]["compound"]))
        )

        # Roll forward lap-by-lap
        for step in range(1, horizon_laps + 1):
            sim_lap = current_lap + step
            if sim_lap > total_laps:
                break

            # -------------------------------------------------------------
            # 1. Safety Car / Caution State Transition
            # -------------------------------------------------------------
            is_sc = sc_remaining_laps > 0
            is_vsc = vsc_remaining_laps > 0

            if was_sc and not is_sc:
                sc_restart_counter = 2
            is_sc_restart = (sc_restart_counter > 0)
            if sc_restart_counter > 0 and not is_sc:
                sc_restart_counter -= 1
            was_sc = is_sc

            if is_sc:
                sc_remaining_laps -= 1
            elif is_vsc:
                vsc_remaining_laps -= 1
            else:
                # Stochastic deployment check with dynamic lap-stage hazard curve
                if self.sc_risk_adapter is not None and hasattr(self.sc_risk_adapter, "compute_modulated_hazard_prob"):
                    effective_hazard = self.sc_risk_adapter.compute_modulated_hazard_prob(
                        base_hazard=sc_hazard_prob,
                        lap_number=sim_lap,
                        is_sc_restart=is_sc_restart,
                        total_laps=total_laps,
                    )
                else:
                    mult = 5.5 if sim_lap == 1 else (2.2 if is_sc_restart else (1.8 if sim_lap in (2, 3) else (0.60 if 15 <= sim_lap <= total_laps - 10 else 1.0)))
                    effective_hazard = min(0.35, max(0.002, sc_hazard_prob * mult))

                if py_random.random() < effective_hazard:
                    is_sc = True
                    sc_ever_deployed = True
                    # Sample SC duration from discrete uniform [min, max]
                    sc_remaining_laps = py_random.randint(
                        self.config.sc_duration_min_laps,
                        self.config.sc_duration_max_laps,
                    ) - 1

                    # Safety car compresses the field
                    leader_time = min(c["cumulative_race_time"] for c in cars.values())
                    sorted_cars = sorted(cars.values(), key=lambda c: c["cumulative_race_time"])
                    for idx, c_dict in enumerate(sorted_cars):
                        c_dict["cumulative_race_time"] = leader_time + idx * self.config.sc_field_bunching_gap_seconds
                elif py_random.random() < (effective_hazard * 0.5):
                    # VSC event (shorter)
                    is_vsc = True
                    vsc_ever_deployed = True
                    vsc_remaining_laps = 1

            # -------------------------------------------------------------
            # 2. Ego Pit Decision Execution
            # -------------------------------------------------------------
            ego_pitting = (sim_lap in ego_pit_plan) or (step == 1 and any(pl <= current_lap for pl in strategy.pit_laps))
            if ego_pitting:
                new_compound = ego_pit_plan.get(sim_lap)
                if not new_compound and strategy.compounds:
                    if len(strategy.compounds) == len(strategy.pit_laps) + 1 and len(strategy.compounds) > 1:
                        new_compound = str(strategy.compounds[1]).upper()
                    else:
                        new_compound = str(strategy.compounds[0]).upper()
                new_compound = new_compound or "HARD"

                cars[ego_driver]["compound"] = new_compound
                cars[ego_driver]["tyre_age"] = 0.0
                cars[ego_driver]["stint"] = int(cars[ego_driver].get("stint", 1)) + 1
                cars[ego_driver]["pit_count"] += 1
                pit_stops_executed += 1

            # -------------------------------------------------------------
            # 3. Opponent Pit Decisions (Tier 1 full ML + Tier 2 nominal)
            # -------------------------------------------------------------
            tier1_set = set(tier1_drivers)
            for opp_code, opp in cars.items():
                if opp_code == ego_driver:
                    continue
                opp_pitting = False
                is_tier1 = opp_code in tier1_set

                if sim_lap < total_laps - 3:
                    if is_sc and opp["tyre_age"] >= self.config.sc_opponent_pit_tyre_age:
                        # SC rule override: rival pits unconditionally under SC if tyres are old
                        opp_pitting = True
                    elif is_tier1 and self.opponent_interface is not None:
                        # Use OpponentModel: build full state dict and get calibrated P(PIT)
                        p_pit = self._get_opponent_pit_prob(
                            opp=opp,
                            ego=cars[ego_driver],
                            state=state,
                            sim_lap=sim_lap,
                            total_laps=total_laps,
                            sc_prob=sc_hazard_prob,
                            is_sc=is_sc,
                        )
                        if p_pit is None:
                            median_life = self.config.get_max_tyre_age(opp["compound"]) - 6
                            x = (opp["tyre_age"] - median_life) / 3.0
                            p_pit = 1.0 / (1.0 + math.exp(-max(-5.0, min(5.0, x))))
                        if self._opp_iface_checked is not self.opponent_interface:
                            self._opp_iface_checked = self.opponent_interface
                            import inspect
                            try:
                                sig = inspect.signature(self.opponent_interface.sample_action)
                                self._opp_accepts_rng = "rng" in sig.parameters
                            except Exception:
                                self._opp_accepts_rng = False
                        action = (
                            self.opponent_interface.sample_action(p_pit, rng=py_random)
                            if self._opp_accepts_rng
                            else self.opponent_interface.sample_action(p_pit)
                        )
                        opp_pitting = (action == "PIT")
                    else:
                        # Heuristic sampling for Tier 2 rivals or when OpponentModel unavailable
                        median_life = self.config.get_max_tyre_age(opp["compound"]) - 6
                        if opp["tyre_age"] >= median_life:
                            p_pit = 0.25 + 0.10 * (opp["tyre_age"] - median_life)
                            opp_pitting = (py_random.random() < min(0.90, p_pit))

                if opp_pitting:
                    opponent_pitted_in_rollout = True
                    curr_c = opp["compound"]
                    next_c = "HARD" if curr_c != "HARD" else "MEDIUM"
                    opp["compound"] = next_c
                    opp["tyre_age"] = 0.0
                    opp["stint"] = int(opp.get("stint", 1)) + 1
                    opp["pit_count"] += 1
                    opp["_pitted_this_lap"] = True
                else:
                    opp["_pitted_this_lap"] = False

            # -------------------------------------------------------------
            # 4. Lap Time Simulation & Cumulative Time Update
            # -------------------------------------------------------------
            lap_times: dict[str, float] = {}
            for d_code, car in cars.items():
                is_pitting = ego_pitting if d_code == ego_driver else car.get("_pitted_this_lap", False)
                lt = self._estimate_lap_pace(
                    car=car,
                    lap_num=sim_lap,
                    total_laps=total_laps,
                    circuit_base=circuit_base,
                    is_sc=is_sc,
                    is_vsc=is_vsc,
                    is_pitting=is_pitting,
                    rng=rng,
                    state=state,
                )
                lap_times[d_code] = lt
                car["cumulative_race_time"] += lt
                if not is_pitting:
                    if is_sc:
                        car["tyre_age"] += self.config.sc_tyre_wear_fraction
                    elif is_vsc:
                        car["tyre_age"] += self.config.vsc_tyre_wear_fraction
                    else:
                        car["tyre_age"] += 1.0
                    # Keep clean racing pace in last_lap_time so pit-lane loss doesn't distort next-lap overtake delta
                    car["last_lap_time"] = lt
                car["_pitted_prev_lap"] = bool(is_pitting)
                if d_code == ego_driver:
                    peak_wear_ratio = max(
                        peak_wear_ratio,
                        float(car["tyre_age"] / max(1, self.config.get_max_tyre_age(car["compound"]))),
                    )

            # -------------------------------------------------------------
            # 5. Position Resolution & Overtaking / Dirty Air Dynamics
            # -------------------------------------------------------------
            sorted_cars = sorted(cars.values(), key=lambda c: c["cumulative_race_time"])
            for rank_idx, c_dict in enumerate(sorted_cars):
                c_dict["position"] = rank_idx + 1

            # Check dirty air penalty, DRS train effect, and model-driven overtaking when cars are within 1.0s
            time_deltas: dict[str, float] = {}
            for i in range(len(sorted_cars) - 1):
                car_ahead = sorted_cars[i]
                car_behind = sorted_cars[i + 1]
                gap = car_behind["cumulative_race_time"] - car_ahead["cumulative_race_time"]

                # Detect DRS train: Does car_ahead have a car within 1.0s ahead of it?
                gap_ahead_to_lead = 999.0
                if i > 0:
                    car_lead = sorted_cars[i - 1]
                    gap_ahead_to_lead = car_ahead["cumulative_race_time"] - car_lead["cumulative_race_time"]
                is_drs_train = bool(gap < 1.0 and gap_ahead_to_lead < 1.0)

                if gap < 1.0 and not is_sc and not is_vsc:
                    p_overtake = self._get_overtake_probability(
                        car_ahead=car_ahead,
                        car_behind=car_behind,
                        gap=gap,
                        state=state,
                        is_sc_restart=is_sc_restart,
                        is_sc=is_sc,
                        is_drs_train=is_drs_train,
                        gap_ahead_to_lead=gap_ahead_to_lead,
                    )
                    if py_random.random() < p_overtake:
                        # Defer time adjustments until after the snapshot loop to avoid stale gap comparisons
                        target_behind_time = car_ahead["cumulative_race_time"] - 0.1
                        b_code = car_behind["driver"]
                        a_code = car_ahead["driver"]
                        time_deltas[b_code] = time_deltas.get(b_code, 0.0) + (target_behind_time - car_behind["cumulative_race_time"])
                        time_deltas[a_code] = time_deltas.get(a_code, 0.0) + 0.2
                    else:
                        # Trailing car is stuck in dirty air; receives wake penalty
                        dirty_air = self._get_dirty_air_penalty(
                            car_behind=car_behind,
                            gap=gap,
                            state=state,
                            is_drs_train=is_drs_train,
                        )
                        b_code = car_behind["driver"]
                        time_deltas[b_code] = time_deltas.get(b_code, 0.0) + dirty_air

                        # Trailing in turbulent dirty air accelerates front tyre thermal degradation
                        if self.overtake_adapter is not None and hasattr(self.overtake_adapter, "predict_tyre_wake_multiplier"):
                            tyre_mult = self.overtake_adapter.predict_tyre_wake_multiplier(
                                gap_seconds=gap,
                                is_drs_train=is_drs_train,
                            )
                            car_behind["tyre_age"] += (tyre_mult - 1.0)
                        elif is_drs_train:
                            car_behind["tyre_age"] += 0.30
                        else:
                            car_behind["tyre_age"] += 0.15

            for d_code, delta_t in time_deltas.items():
                cars[d_code]["cumulative_race_time"] += delta_t

        # Re-sort final positions at horizon end
        final_sorted = sorted(cars.values(), key=lambda c: c["cumulative_race_time"])
        for rank_idx, c_dict in enumerate(final_sorted):
            c_dict["position"] = rank_idx + 1

        mc_end_ego_age = int(cars[ego_driver]["tyre_age"])
        horizon_end = min(total_laps, current_lap + horizon_laps)
        remaining_to_flag = max(0, total_laps - horizon_end)

        if remaining_to_flag > 0:
            # Stint-aware analytical full-race projection from horizon_end to checkered flag.
            # Accounts for remaining planned pit stops, compound changes, fuel burn-off, and degradation
            # without extrapolating a single instantaneous compound offset over 40+ laps.
            future_ego_pits: dict[int, str] = {}
            for idx, pl in enumerate(strategy.pit_laps):
                if horizon_end < pl < total_laps:
                    if len(strategy.compounds) == len(strategy.pit_laps) + 1 and idx + 1 < len(strategy.compounds):
                        future_ego_pits[pl] = str(strategy.compounds[idx + 1]).upper()
                    elif idx < len(strategy.compounds):
                        future_ego_pits[pl] = str(strategy.compounds[idx]).upper()
                    else:
                        future_ego_pits[pl] = "HARD"

            circuit_name = (state.location or state.grand_prix) if state is not None else None
            terminal_scores: dict[str, float] = {}

            for d_code, car in cars.items():
                c_comp = str(car.get("compound", "MEDIUM")).upper()
                c_age = float(car.get("tyre_age", 0.0))
                c_time = float(car.get("cumulative_race_time", 0.0))
                c_pits = int(car.get("pit_count", 0))
                c_stint = int(car.get("stint", 1))
                c_init_stint = int(car.get("_initial_stint", c_stint))

                team_str = str(car.get("team", ""))
                team_tier_offset = self._get_cached_team_offset(team_str)
                car_pit_loss = self._get_cached_pit_loss(state, team_str)

                if d_code == ego_driver:
                    for sim_l in range(horizon_end + 1, total_laps + 1):
                        if sim_l in future_ego_pits:
                            c_time += car_pit_loss
                            c_comp = future_ego_pits[sim_l]
                            c_age = 0.0
                            c_pits += 1
                            c_stint += 1
                        else:
                            c_age += 1.0
                            peak_wear_ratio = max(
                                peak_wear_ratio,
                                float(c_age / max(1, self.config.get_max_tyre_age(c_comp))),
                            )

                        comp_offset = self._compound_pace_offset.get(c_comp, 0.0)
                        fuel_pen = max(0.0, (total_laps - sim_l) * self.config.fuel_penalty_per_lap_seconds)
                        synth_car = {
                            "driver": d_code,
                            "team": team_str,
                            "compound": c_comp,
                            "tyre_age": c_age,
                            "stint": c_stint,
                            "_initial_stint": c_init_stint,
                            "pit_count": c_pits,
                            "last_lap_time": 85.0,
                            "position": car.get("position", 5),
                        }
                        adapter_deg = (
                            self._get_tyre_deg_from_adapter(state, synth_car, sim_l, total_laps)
                            if state is not None else None
                        )
                        if adapter_deg is not None:
                            lap_deg = float(adapter_deg)
                        else:
                            deg_slope = self._compound_deg_rate.get(c_comp, 0.045)
                            lap_deg = deg_slope * c_age + 0.008 * (c_age ** 1.3)
                        max_age_limit = self._ensure_max_age_cache().get(c_comp) or self.config.get_max_tyre_age(c_comp)
                        if c_age > max_age_limit:
                            lap_deg += 0.35 * ((c_age - max_age_limit) ** 1.5)

                        c_time += circuit_base + team_tier_offset + comp_offset + fuel_pen + lap_deg

                    if self.config.enforce_f1_two_compound_rule and c_pits == 0:
                        c_time += 30.0
                else:
                    r_nom = max(12, self.config.get_max_tyre_age(c_comp) - 5)
                    for sim_l in range(horizon_end + 1, total_laps + 1):
                        must_mandatory = (
                            c_pits == 0
                            and sim_l == min(total_laps - 4, horizon_end + max(1, int(r_nom - c_age)))
                        )
                        must_wear = (c_age >= r_nom and (total_laps - sim_l) >= 12)
                        if (must_mandatory or must_wear) and sim_l < total_laps - 3:
                            c_time += car_pit_loss
                            c_comp = "HARD" if c_comp != "HARD" else "MEDIUM"
                            c_age = 0.0
                            c_pits += 1
                            c_stint += 1
                            r_nom = max(12, self.config.get_max_tyre_age(c_comp) - 5)
                        else:
                            c_age += 1.0

                        comp_offset = self._compound_pace_offset.get(c_comp, 0.0)
                        fuel_pen = max(0.0, (total_laps - sim_l) * self.config.fuel_penalty_per_lap_seconds)
                        synth_car = {
                            "driver": d_code,
                            "team": team_str,
                            "compound": c_comp,
                            "tyre_age": c_age,
                            "stint": c_stint,
                            "_initial_stint": c_init_stint,
                            "pit_count": c_pits,
                            "last_lap_time": 85.0,
                            "position": car.get("position", 5),
                        }
                        adapter_deg = (
                            self._get_tyre_deg_from_adapter(state, synth_car, sim_l, total_laps)
                            if state is not None else None
                        )
                        if adapter_deg is not None:
                            lap_deg = float(adapter_deg)
                        else:
                            deg_slope = self._compound_deg_rate.get(c_comp, 0.045)
                            lap_deg = deg_slope * c_age + 0.008 * (c_age ** 1.3)
                        max_age_limit = self.config.get_max_tyre_age(c_comp)
                        if c_age > max_age_limit:
                            lap_deg += 0.35 * ((c_age - max_age_limit) ** 1.5)

                        c_time += circuit_base + team_tier_offset + comp_offset + fuel_pen + lap_deg

                terminal_scores[d_code] = c_time

            projected_sorted = sorted(cars.keys(), key=lambda d: terminal_scores[d])
            final_ego_pos = projected_sorted.index(ego_driver) + 1
            final_ego_time = terminal_scores[ego_driver]
        else:
            if self.config.enforce_f1_two_compound_rule and int(cars[ego_driver].get("pit_count", 0)) == 0:
                cars[ego_driver]["cumulative_race_time"] += 30.0
                final_sorted = sorted(cars.values(), key=lambda c: c["cumulative_race_time"])
                for rank_idx, c_dict in enumerate(final_sorted):
                    c_dict["position"] = rank_idx + 1
            final_ego_pos = cars[ego_driver]["position"]
            final_ego_time = cars[ego_driver]["cumulative_race_time"]

        pos_delta = initial_ego_pos - final_ego_pos

        outcome = RolloutOutcome(
            rollout_id=rollout_id,
            final_position=final_ego_pos,
            position_delta=pos_delta,
            total_race_time_seconds=final_ego_time,
            sc_deployed=sc_ever_deployed,
            vsc_deployed=vsc_ever_deployed,
            opponent_pitted=opponent_pitted_in_rollout,
            final_tyre_age=mc_end_ego_age,
            pit_stops_executed=pit_stops_executed,
        )
        # Attach peak wear ratio across full race projection for accurate tyre_risk without breaking RolloutOutcome schema
        outcome._peak_wear_ratio = peak_wear_ratio  # type: ignore[attr-defined]
        return outcome

    def simulate_strategy(
        self,
        state: RaceState,
        ego_driver: str,
        strategy: Strategy,
        horizon_laps: int | None = None,
        n_rollouts: int | None = None,
        seed: int | None = None,
    ) -> SimulationResult:
        """
        Simulate N stochastic Monte Carlo rollouts for a single candidate strategy
        from current RaceState through race completion.
        Deterministic when seed is fixed; stochastic across different seeds.
        """
        num_rollouts = n_rollouts or self.default_rollouts
        current_lap = state.current_lap or 1
        total_laps = state.total_laps_expected or 57
        remaining_laps = max(1, total_laps - current_lap)

        if horizon_laps is not None:
            h_laps = horizon_laps
        elif self.config.default_horizon_laps is not None:
            h_laps = self.config.default_horizon_laps
        elif strategy.horizon_laps is not None:
            h_laps = strategy.horizon_laps
        else:
            h_laps = remaining_laps

        effective_seed = seed if seed is not None else self.random_seed

        # Initialize isolated random number generators for determinism
        rng = np.random.RandomState(effective_seed)
        py_random = random.Random(effective_seed)

        # Baseline circuit pace
        circuit_base = 85.0
        if self.lap_time_adapter is not None:
            try:
                circuit = self.lap_time_adapter.resolve_circuit(state)
                circuit_base = float(self.lap_time_adapter.meta["circuit_dry_bases"].get(circuit, 85.0))
            except Exception:
                circuit_base = 85.0

        current_lap = state.current_lap or 1
        total_laps = state.total_laps_expected or 57
        sc_hazard_prob = self._get_sc_hazard_prob(state, current_lap)

        # Update dynamic team pace tracker cleanly
        if self.lap_time_adapter is not None and getattr(self.lap_time_adapter, "auto_calibrate", False):
            try:
                self.lap_time_adapter.calibrate_from_state(state)
            except Exception:
                pass
        if (
            self.pace_tracker is not None
            and (self.lap_time_adapter is None or self.pace_tracker is not getattr(self.lap_time_adapter, "pace_tracker", None))
            and hasattr(self.pace_tracker, "update_from_race_state")
        ):
            self.pace_tracker.update_from_race_state(state, circuit_base=circuit_base)

        self._ensure_max_age_cache()
        initial_cars, ego_code, tier1_drivers = self._init_simulation_state(state, ego_driver)

        rollouts: list[RolloutOutcome] = []
        for r_id in range(1, num_rollouts + 1):
            outcome = self._run_single_rollout(
                rollout_id=r_id,
                initial_cars=initial_cars,
                ego_driver=ego_code,
                strategy=strategy,
                horizon_laps=h_laps,
                current_lap=current_lap,
                total_laps=total_laps,
                circuit_base=circuit_base,
                sc_hazard_prob=sc_hazard_prob,
                tier1_drivers=tier1_drivers,
                rng=rng,
                py_random=py_random,
                state=state,
            )
            rollouts.append(outcome)

        # -----------------------------------------------------------------
        # Aggregate Outcome Distributions
        # -----------------------------------------------------------------
        positions = np.array([r.final_position for r in rollouts], dtype=float)
        race_times = np.array([r.total_race_time_seconds for r in rollouts], dtype=float)

        expected_pos = float(np.mean(positions))
        std_pos = float(np.std(positions))
        median_pos = float(np.median(positions))
        p10 = float(np.percentile(positions, 10))
        p90 = float(np.percentile(positions, 90))

        expected_time = float(np.mean(race_times))
        std_time = float(np.std(race_times))

        # Position frequency distribution
        pos_counts: dict[int, float] = {}
        for p_val in range(1, 21):
            count = int(np.sum(positions == p_val))
            if count > 0:
                pos_counts[p_val] = float(count / num_rollouts)

        # Probabilities
        p_win = float(np.mean(positions == 1))
        p_podium = float(np.mean(positions <= 3))
        p_top5 = float(np.mean(positions <= 5))
        p_points = float(np.mean(positions <= 10))
        p_gain = float(np.mean([r.position_delta > 0 for r in rollouts]))

        # SC event sensitivities
        sc_rollouts = [r for r in rollouts if r.sc_deployed or r.vsc_deployed]
        green_rollouts = [r for r in rollouts if not (r.sc_deployed or r.vsc_deployed)]

        p_sc_affected = float(len(sc_rollouts) / num_rollouts)
        exp_pos_sc = float(np.mean([r.final_position for r in sc_rollouts])) if sc_rollouts else expected_pos
        exp_pos_green = float(np.mean([r.final_position for r in green_rollouts])) if green_rollouts else expected_pos
        sc_advantage = float(exp_pos_green - exp_pos_sc) # Positive = better under SC

        # Tyre wear risk: peak wear ratio across simulated/projected stints, fallback to final_tyre_age
        peak_ratios = [getattr(r, "_peak_wear_ratio", None) for r in rollouts]
        if all(pr is not None for pr in peak_ratios):
            tyre_risk = float(np.clip(max(peak_ratios), 0.0, 1.0))  # type: ignore[arg-type]
        else:
            max_seen_age = max(r.final_tyre_age for r in rollouts)
            target_compound = strategy.compounds[-1] if strategy.compounds else "MEDIUM"
            max_allowable_age = self.config.get_max_tyre_age(target_compound)
            tyre_risk = float(np.clip(max_seen_age / max_allowable_age, 0.0, 1.0))

        # Traffic risk proxy: frequency of finishing behind slower rival
        traffic_risk = float(np.clip(std_pos / 3.0, 0.05, 0.95))

        # Strategy robustness: 1.0 - (std_pos / 5.0)
        robustness = float(np.clip(1.0 - (std_pos / 5.0), 0.1, 0.95))

        return SimulationResult(
            strategy_id=strategy.strategy_id,
            n_rollouts=num_rollouts,
            horizon_laps=h_laps,
            expected_position=expected_pos,
            median_position=median_pos,
            std_position=std_pos,
            position_p10=p10,
            position_p90=p90,
            position_distribution=pos_counts,
            p_win=p_win,
            p_podium=p_podium,
            p_top5=p_top5,
            p_points=p_points,
            p_gain_positions=p_gain,
            expected_time_seconds=expected_time,
            std_time_seconds=std_time,
            p_sc_affected=p_sc_affected,
            expected_position_under_sc=exp_pos_sc,
            expected_position_green=exp_pos_green,
            sc_position_advantage=sc_advantage,
            tyre_risk=tyre_risk,
            traffic_risk=traffic_risk,
            robustness=robustness,
            rollouts=rollouts,
        )

    def simulate_all(
        self,
        state: RaceState,
        ego_driver: str,
        strategies: list[Strategy],
        horizon_laps: int | None = None,
        n_rollouts: int | None = None,
        seed: int | None = None,
    ) -> dict[str, SimulationResult]:
        """Simulate all candidate strategies through full remaining-race horizon."""
        results: dict[str, SimulationResult] = {}
        base_seed = seed if seed is not None else self.random_seed
        current_lap = state.current_lap or 1
        total_laps = state.total_laps_expected or 57
        remaining_laps = max(1, total_laps - current_lap)

        if horizon_laps is not None:
            effective_horizon = horizon_laps
        elif self.config.default_horizon_laps is not None:
            effective_horizon = self.config.default_horizon_laps
        else:
            effective_horizon = remaining_laps

        self._team_offset_cache.clear()
        self._pit_loss_cache.clear()
        self._max_age_cache = {
            c: self.config.get_max_tyre_age(c)
            for c in ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET")
        }

        if self.overtake_adapter is not None and hasattr(self.overtake_adapter, "prewarm_circuit"):
            circuit_name = getattr(state, "location", None) or getattr(state, "grand_prix", None) or "unknown"
            self.overtake_adapter.prewarm_circuit(str(circuit_name))

        # Prewarm TyreDegAdapter & OpponentModel predictions in batched XGBoost passes
        if self.tyre_deg_adapter is not None or self.opponent_interface is not None:
            init_cars, ego_code, tier1_drivers = self._init_simulation_state(state, ego_driver)
            if self.tyre_deg_adapter is not None:
                self._prewarm_tyre_deg_cache(state, init_cars, current_lap, total_laps, total_laps)
            if self.opponent_interface is not None:
                sc_prob = self._get_sc_hazard_prob(state, current_lap)
                self._prewarm_opp_pit_cache(
                    state, init_cars, ego_code, tier1_drivers, current_lap, total_laps, sc_prob
                )

        for strat in strategies:
            # Common Random Numbers: share seed across candidates so stochastic SC/opponent draws match
            res = self.simulate_strategy(
                state=state,
                ego_driver=ego_driver,
                strategy=strat,
                horizon_laps=effective_horizon,
                n_rollouts=n_rollouts,
                seed=base_seed,
            )
            results[strat.strategy_id] = res

        return results

    def _get_overtake_probability(
        self,
        car_ahead: dict[str, Any],
        car_behind: dict[str, Any],
        gap: float,
        state: RaceState | None,
        is_sc_restart: bool = False,
        is_sc: bool = False,
        is_drs_train: bool = False,
        gap_ahead_to_lead: float | None = None,
    ) -> float:
        """
        Query OvertakeAdapter for P(overtake). Falls back to pace_delta
        threshold heuristic if adapter is unavailable.
        """
        if is_sc:
            return 0.0
        pace_delta = car_ahead["last_lap_time"] - car_behind["last_lap_time"]
        tyre_age_delta = float(car_ahead.get("tyre_age", 0.0) - car_behind.get("tyre_age", 0.0))
        compound_behind = str(car_behind.get("compound", "MEDIUM")).strip().upper()
        compound_ahead = str(car_ahead.get("compound", "MEDIUM")).strip().upper()
        is_fresh = bool(car_behind.get("tyre_age", 0.0) <= 2.0)
        circuit = getattr(state, "location", "unknown") if state else "unknown"
        in_drs_train = bool(is_drs_train) or (
            gap_ahead_to_lead is not None and gap_ahead_to_lead < 1.0 and gap < 1.0
        )

        p_bucket = max(-1.0, min(3.5, round(pace_delta * 2) / 2.0))
        if -12.0 <= tyre_age_delta <= 12.0:
            t_bucket = round(tyre_age_delta / 2.0) * 2.0
        elif tyre_age_delta < -12.0:
            t_bucket = -12.0
        else:
            t_bucket = min(24.0, round(tyre_age_delta / 4.0) * 4.0)

        ot_key = (
            round(gap * 10) / 10.0,
            p_bucket,
            t_bucket,
            compound_behind,
            compound_ahead,
            is_fresh,
            circuit,
            is_sc_restart,
            is_sc,
            in_drs_train,
        )
        if ot_key in self._overtake_cache:
            return self._overtake_cache[ot_key]

        if self.overtake_adapter is not None:
            try:
                prob = float(self.overtake_adapter.predict_overtake_probability(
                    gap_seconds=gap,
                    pace_delta=pace_delta,
                    tyre_age_delta=tyre_age_delta,
                    compound_behind=compound_behind,
                    compound_ahead=compound_ahead,
                    is_fresh_tyre_behind=is_fresh,
                    circuit=circuit,
                    is_sc_restart=is_sc_restart,
                    is_sc=is_sc,
                    is_drs_train=is_drs_train,
                    gap_ahead_to_lead=gap_ahead_to_lead,
                ))
                self._overtake_cache[ot_key] = prob
                return prob
            except Exception:
                pass

        # Fallback: sigmoid on pace delta centred at threshold
        x = (pace_delta - self.config.overtake_pace_advantage_threshold) / 0.35
        prob = float(1.0 / (1.0 + math.exp(-max(-6.0, min(6.0, x)))))
        if is_drs_train:
            prob *= 0.4539  # Empirical 54.6% dampening when defending car has DRS
        self._overtake_cache[ot_key] = prob
        return prob

    def _get_dirty_air_penalty(
        self,
        car_behind: dict[str, Any],
        gap: float,
        state: RaceState | None,
        is_drs_train: bool = False,
    ) -> float:
        """
        Query OvertakeAdapter for dirty air wake penalty. Falls back to
        config.dirty_air_penalty_seconds if adapter is unavailable.
        """
        circuit = getattr(state, "location", "unknown") if state else "unknown"
        if self.overtake_adapter is not None:
            try:
                return float(self.overtake_adapter.predict_dirty_air_penalty(
                    gap_seconds=gap,
                    circuit=circuit,
                    is_drs_train=is_drs_train,
                ))
            except Exception:
                pass
        base_pen = float(self.config.dirty_air_penalty_seconds)
        return base_pen * 1.30 if is_drs_train else base_pen

