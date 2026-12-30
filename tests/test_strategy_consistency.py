"""Regression tests for strategy anchoring, CRN determinism, DQN ordering, and lap-by-lap consistency."""

import asyncio
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from api.engine import evaluate_lap, reset_pipeline_state
from api.session import RaceSession
from decision_engine.rl.dqn import RLDecisionPolicy
from opponent_model.mc_interface import MonteCarloOpponentInterface
from race_state.models import CurrentConditions, ParticipantState, RaceState
from strategy_engine.candidate_generator import CandidateStrategyGenerator
from strategy_engine.types import StintPlan, Strategy, StrategyEngineConfig


def _make_state(curr_lap: int, tyre_life: int, sc: bool = False) -> RaceState:
    return RaceState(
        current_lap=curr_lap,
        total_laps_expected=53,
        current_conditions=CurrentConditions(
            track_temp=36.0,
            air_temp=26.0,
            has_safety_car=sc,
            has_vsc=False,
            has_red_flag=False,
        ),
        participants={
            "LEC": ParticipantState(
                driver="LEC",
                team="Ferrari",
                position=2,
                compound="MEDIUM",
                tyre_life=float(tyre_life),
                stint=1,
                pit_count=0,
                is_active=True,
                last_lap_time_seconds=83.0,
            )
        },
    )


def test_canonical_ids_and_anchored_windows():
    gen = CandidateStrategyGenerator(config=StrategyEngineConfig())
    lap6_cands = gen.generate_candidates(_make_state(curr_lap=6, tyre_life=6), ego_driver="LEC")
    lap10_cands = gen.generate_candidates(_make_state(curr_lap=10, tyre_life=10), ego_driver="LEC")

    ids_6 = {c.strategy_id for c in lap6_cands}
    ids_10 = {c.strategy_id for c in lap10_cands}

    assert all(not sid.startswith("S0") and not sid.startswith("S1") for sid in ids_6)
    common = ids_6 & ids_10
    assert any(sid.startswith("1S_") for sid in common)
    assert any(sid.startswith("2S_") for sid in common)


def test_green_flag_minimum_opening_stint_guard_and_caution_override():
    gen = CandidateStrategyGenerator(config=StrategyEngineConfig())
    state_green = _make_state(curr_lap=2, tyre_life=2, sc=False)
    green_cands = gen.generate_candidates(state_green, ego_driver="LEC")
    assert green_cands
    assert all((not c.pit_laps) or c.pit_laps[0] > 3 for c in green_cands)

    imm_pit = Strategy(
        strategy_id="2S_MHS_L02_L33",
        name="2-Stop Immediate L2",
        num_stops=2,
        pit_laps=[2, 33],
        compounds=["MEDIUM", "HARD", "SOFT"],
        stints=[
            StintPlan(stint_number=1, compound="MEDIUM", target_laps=2, start_lap=1, end_lap=2),
            StintPlan(stint_number=2, compound="HARD", target_laps=31, start_lap=2, end_lap=33),
            StintPlan(stint_number=3, compound="SOFT", target_laps=20, start_lap=33, end_lap=53),
        ],
        tactical_intent="pit_now",
    )
    ok_green, reason_green = gen.validate_strategy(imm_pit, state_green, "LEC")
    assert not ok_green
    assert "Opening stint" in reason_green

    state_sc = _make_state(curr_lap=2, tyre_life=2, sc=True)
    ok_sc, reason_sc = gen.validate_strategy(imm_pit, state_sc, "LEC")
    assert ok_sc, reason_sc


def test_opponent_mc_interface_uses_passed_rng():
    iface = MonteCarloOpponentInterface(opponent_model=object())
    seq_a = [iface.sample_action(0.45, rng=random.Random(77 + i)) for i in range(25)]
    seq_b = [iface.sample_action(0.45, rng=random.Random(77 + i)) for i in range(25)]
    assert seq_a == seq_b
    assert "PIT" in seq_a and "STAY" in seq_a


def test_calibrated_dqn_dominance_and_cliff_ordering():
    ckpt = ROOT / "models" / "Decision Engine" / "decision_engine_dqn.pt"
    assert ckpt.exists()
    policy = RLDecisionPolicy.from_checkpoint(ckpt)

    state_vec = np.array(
        [0.25, 0.0, 0.0, 0.4, 0.9, 0.35, 0.0, 1.0, 0.0, 0.0, 0.0, 0.1, 0.1],
        dtype=np.float32,
    )
    cands = np.array(
        [
            [0.95, 1.0, 1.0, 1.0, 0.15, 0.05, 0.95, 0.0, 0.25],  # 0: P1 win 100%, 1-stop
            [0.95, 1.0, 1.0, 1.0, 0.15, 0.05, 0.95, 0.0, 0.50],  # 1: P1 win 100%, 2-stop
            [0.8675, 0.05, 1.0, 1.0, 0.11, 0.19, 0.886, 0.0, 0.50],  # 2: P2.65 win 5%
            [0.50, 0.0, 0.0, 0.0, 0.10, 0.20, 0.85, 0.0, 0.50],  # 3: P10 win 0%
            [0.95, 1.0, 1.0, 1.0, 0.94, 0.05, 0.90, 0.0, 0.25],  # 4: P1 viable pre-cliff
            [0.92, 0.50, 0.95, 1.0, 0.70, 0.05, 0.92, 0.0, 0.25],  # 5: P1.6 safe tyre
            [0.95, 1.0, 1.0, 1.0, 0.99, 0.05, 0.90, 0.0, 0.25],  # 6: P1 critical cliff 0.99
        ],
        dtype=np.float32,
    )
    best_idx, q = policy.select_candidate_index(state_vec, cands)
    assert best_idx == 0
    assert q[0] > q[1]
    assert q[0] > q[2] > q[3]
    assert q[4] > q[5] > q[6]


def test_lap_by_lap_plan_stability_on_british_gp():
    csv_rel = "2024/British_Grand_Prix.csv"
    csv_path = ROOT / "data_fastf1_v1" / "laps" / csv_rel
    if not csv_path.exists():
        return

    reset_pipeline_state()
    df = pd.read_csv(csv_path).sort_values(["Driver", "LapNumber"]).copy()
    df["CumLapTime"] = pd.to_numeric(df["LapTimeSeconds"], errors="coerce").fillna(85.0)
    df["CumLapTime"] = df.groupby("Driver")["CumLapTime"].cumsum()
    total = int(df["LapNumber"].max())

    session = RaceSession(
        race_file=csv_rel,
        driver="NOR",
        profile="balanced",
        rollouts=16,
        horizon_laps=16,
        total_laps=total,
        df_laps=df,
    )

    async def _run():
        results = []
        for lap in range(1, 11):
            session.current_lap = lap
            results.append(await evaluate_lap(session, lap))
        return results

    results = asyncio.run(_run())
    top_ids = [r["strategies"][0]["id"] for r in results]
    switches = sum(1 for a, b in zip(top_ids, top_ids[1:]) if a != b)
    assert switches <= 1
    assert not results[0]["recommendation"]["changed_from_last_lap"]
    assert all(r["recommendation"]["action"] == "STAY_OUT" for r in results)
    assert all(r["recommendation"]["confidence"] >= 0.70 for r in results[2:])


def test_opponent_predict_opponent_handles_racestate():
    from opponent_model.model import OpponentModel

    opp = OpponentModel.load()
    early_state = _make_state(curr_lap=3, tyre_life=3)
    early_state.participants["VER"] = ParticipantState(
        driver="VER",
        team="Red Bull Racing",
        position=1,
        compound="MEDIUM",
        tyre_life=3.0,
        laps_since_last_pit=3,
        stint=1,
        pit_count=0,
        is_active=True,
        last_lap_time_seconds=83.2,
    )
    late_state = _make_state(curr_lap=20, tyre_life=20)
    late_state.participants["VER"] = ParticipantState(
        driver="VER",
        team="Red Bull Racing",
        position=1,
        compound="MEDIUM",
        tyre_life=20.0,
        laps_since_last_pit=20,
        stint=1,
        pit_count=0,
        is_active=True,
        last_lap_time_seconds=84.4,
    )

    early_res = opp.predict_opponent(early_state, opponent_driver="VER", ego_driver="LEC")
    late_res = opp.predict_opponent(late_state, opponent_driver="VER", ego_driver="LEC")

    assert early_res["lap"] == 3
    assert late_res["lap"] == 20
    assert late_res["opponent_physical_state"]["tyre_age"] == 20
    assert late_res["p_pit_next"] > early_res["p_pit_next"]


def test_sc_risk_priors_differentiate_circuits_and_chaos():
    import joblib
    from sc_risk.adapter import SCRiskAdapter

    sc_dir = ROOT / "models" / "SC Estimation"
    sc_adapter = SCRiskAdapter(str(sc_dir / "sc_vsc_historical_prior.csv"))

    monza = _make_state(curr_lap=15, tyre_life=15)
    monza.location = "Monza"
    jeddah = _make_state(curr_lap=15, tyre_life=15)
    jeddah.location = "Jeddah"

    h_monza = sc_adapter.build_H_t(monza)
    h_jeddah = sc_adapter.build_H_t(jeddah)
    assert h_jeddah["logit_p_sc_hist"] > h_monza["logit_p_sc_hist"] > -10.0

    feats = joblib.load(sc_dir / "sc_risk_logit_features_sc.joblib")
    cal_h5 = joblib.load(sc_dir / "sc_xgb_cal_h5_sc.joblib")
    p_monza = float(cal_h5.predict_proba(pd.DataFrame([h_monza], columns=feats))[0, 1])
    p_jeddah = float(cal_h5.predict_proba(pd.DataFrame([h_jeddah], columns=feats))[0, 1])
    assert p_jeddah > p_monza

    h_chaos = dict(h_monza, yellow_last3=2.0, recent_retirements=2.0, sector_anomaly_score=0.06)
    p_chaos = float(cal_h5.predict_proba(pd.DataFrame([h_chaos], columns=feats))[0, 1])
    assert p_chaos > p_monza
