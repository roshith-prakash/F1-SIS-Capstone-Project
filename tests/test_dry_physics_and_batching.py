"""Targeted unit tests for late-stint dry tyre degradation and batched opponent inference."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from opponent_model.model import OpponentModel
from overtake.adapter import OvertakeAdapter
from race_state.models import ParticipantState, RaceState
from tyre_deg.adapter import TyreDegAdapter


def test_tyre_deg_adapter_late_stint_dry_compounds_increase_past_20():
    """Real XGBoost TyreDegAdapter should keep degrading past age 20 instead of plateauing/dipping."""
    adapter = TyreDegAdapter()
    p = ParticipantState(
        driver="LEC",
        team="Ferrari",
        position=1,
        compound="MEDIUM",
        tyre_life=2.0,
        laps_since_last_pit=1,
        last_lap_time_seconds=83.2,
        stint=1.0,
    )
    state = RaceState(
        year=2024,
        grand_prix="Italian_Grand_Prix",
        country="Italy",
        current_lap=10,
        total_laps_expected=53,
        participants={"LEC": p},
    )

    curves: dict[str, dict[int, float]] = {}
    for comp in ("SOFT", "MEDIUM", "HARD"):
        curves[comp] = {}
        for age in (15, 20, 24, 28, 34):
            state.current_lap = age + 1
            p.compound = comp
            p.tyre_life = float(age)
            p.laps_since_last_pit = age - 1
            curves[comp][age] = adapter.predict_degradation(state, "LEC")

    for comp in ("SOFT", "MEDIUM"):
        assert curves[comp][24] > curves[comp][20]
        assert curves[comp][28] > curves[comp][24]
        assert curves[comp][34] > curves[comp][28]

    assert curves["HARD"][28] > curves["HARD"][20]
    assert curves["HARD"][34] > curves["HARD"][28]

    # Compound hierarchy holds late into the stint under identical conditions
    for age in (24, 28, 34):
        assert curves["SOFT"][age] > curves["MEDIUM"][age] > curves["HARD"][age]


def test_opponent_model_predict_batch_matches_single_predict():
    """Vectorized predict_batch should match sequential single-row predict within float precision."""
    model = OpponentModel.load()
    if model.classifier is None and model.calibrator is None:
        pytest.skip("Opponent model artifacts not present")

    samples = [
        {"lap_number": 5, "remaining_laps": 48, "tyre_compound": "SOFT", "tyre_age": 5, "position": 3, "predicted_lap_time": 83.0},
        {"lap_number": 16, "remaining_laps": 37, "tyre_compound": "SOFT", "tyre_age": 16, "position": 2, "predicted_lap_time": 83.8},
        {"lap_number": 22, "remaining_laps": 31, "tyre_compound": "MEDIUM", "tyre_age": 22, "position": 1, "predicted_lap_time": 83.2},
        {"lap_number": 34, "remaining_laps": 19, "tyre_compound": "HARD", "tyre_age": 18, "position": 4, "predicted_lap_time": 82.9},
        {"lap_number": 44, "remaining_laps": 9, "tyre_compound": "HARD", "tyre_age": 30, "position": 2, "predicted_lap_time": 83.5},
    ]
    singles = [model.predict(s) for s in samples]
    batched = model.predict_batch(samples)

    assert len(batched) == len(singles)
    for s, b in zip(singles, batched):
        assert abs(b["p_pit"] - s["p_pit"]) < 1e-6
        assert abs(b["p_pit_3"] - s["p_pit_3"]) < 1e-6


def test_overtake_adapter_quantization_preserves_bounds():
    """Clamped quantization buckets should return bounded valid probabilities consistently."""
    ov = OvertakeAdapter()
    if ov.model is None and ov.calibrator is None:
        pytest.skip("Overtake model artifacts not present")

    p_low = ov.predict_overtake_probability(0.5, -3.0, -20.0, "MEDIUM", "MEDIUM", False, "Italy")
    p_mid = ov.predict_overtake_probability(0.5, 1.0, 0.0, "MEDIUM", "MEDIUM", False, "Italy")
    p_high = ov.predict_overtake_probability(0.5, 5.0, 24.0, "SOFT", "HARD", True, "Italy")
    for val in (p_low, p_mid, p_high):
        assert 0.0 <= val <= 1.0
    assert p_mid > p_low
