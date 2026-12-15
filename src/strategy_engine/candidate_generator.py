"""
src/strategy_engine/candidate_generator.py
==========================================
Component 1: Candidate Strategy Generator.

Generates feasible, legal, and tactically diverse candidate strategies from the
current race state. Prunes invalid strategies (violating F1 compound regulations,
exceeding tyre wear limits, or having physically infeasible pit windows).

Strict Architectural Boundary:
- Generates multi-lap strategy plans over the planning horizon.
- Identifies the immediate action implication ("PIT_<COMPOUND>" vs "STAY")
  for the future Decision Engine.
"""

from __future__ import annotations

import math
from typing import Any, Optional

try:
    from race_state.models import ParticipantState, RaceState, normalize_driver
except ImportError:
    from src.race_state.models import ParticipantState, RaceState, normalize_driver

from .types import StintPlan, Strategy, StrategyEngineConfig


class CandidateStrategyGenerator:
    """
    Generates feasible candidate strategy families (1-stop and 2-stop plans)
    tailored to the current race state.
    """

    def __init__(self, config: StrategyEngineConfig | None = None):
        self.config = config or StrategyEngineConfig()

    def _compute_deg_cliff_excess_loss(self, compound: str, stint_laps: int, start_age: int = 0) -> float:
        """
        Compute pace loss accumulated only in laps BEYOND the cliff reference age.
        Mirrors config.compute_stint_cliff_excess_loss() for use in candidate filtering.
        """
        return self.config.compute_stint_cliff_excess_loss(compound, stint_laps, start_age)

    def _is_stint_viable_hybrid(
        self,
        compound: str,
        stint_laps: int,
        start_age: int = 0,
    ) -> tuple[bool, str]:
        """
        Hybrid viability check: determine if a planned stint is viable by simulating
        tyre degradation BEYOND the compound's cliff reference age.

        A stint is viable if the pace loss accumulated in laps PAST the cliff reference
        does NOT exceed `config.deg_cliff_excess_threshold_seconds`.

        This correctly allows long-but-viable stints (e.g. HARD 39 laps stays within
        cliff window → 0s excess → valid) while rejecting truly cliff-prone ones
        (e.g. SOFT 30 laps → 6 laps beyond cliff → ~16.9s excess → invalid).

        If dynamic_tyre_viability_check is disabled, falls back to the static max-age gate.
        """
        if not self.config.dynamic_tyre_viability_check:
            # Legacy static-gate fallback
            max_age = self.config.get_max_tyre_age(compound)
            if start_age + stint_laps > max_age:
                return False, (
                    f"Static gate: {compound} stint of {stint_laps} laps (starting age {start_age}) "
                    f"would reach age {start_age + stint_laps}, exceeding cliff reference {max_age}."
                )
            return True, "OK"

        # Hybrid: cliff-excess degradation check
        cliff_excess = self._compute_deg_cliff_excess_loss(compound, stint_laps, start_age)
        threshold = self.config.deg_cliff_excess_threshold_seconds
        if cliff_excess > threshold:
            cliff_age = self.config.get_max_tyre_age(compound)
            laps_beyond = max(0, (start_age + stint_laps) - cliff_age)
            return False, (
                f"Hybrid check: {compound} stint of {stint_laps} laps (starting age {start_age}) "
                f"runs {laps_beyond} laps beyond cliff (age {cliff_age}), "
                f"accumulating {cliff_excess:.2f}s cliff-excess pace loss (threshold {threshold:.1f}s)."
            )
        return True, "OK"

    def validate_strategy(
        self,
        strategy: Strategy,
        state: RaceState,
        ego_driver: str,
    ) -> tuple[bool, str]:
        """
        Validate physical, regulatory, and temporal feasibility of a strategy plan.
        
        Returns:
            (is_valid, rejection_reason)
        """
        curr_lap = state.current_lap or 1
        total_laps = state.total_laps_expected or 57
        driver_code = normalize_driver(ego_driver)
        participant = state.participants.get(driver_code) if driver_code else None

        if curr_lap >= total_laps:
            return False, "Race is already completed."

        current_compound = str(participant.compound if participant and participant.compound else "MEDIUM").upper()
        current_tyre_age = int(participant.tyre_life if participant and participant.tyre_life is not None else 1)
        prior_pit_count = int(participant.pit_count if participant and participant.pit_count is not None else 0)

        # 1. Validate pit laps are strictly chronological and in the future
        for i, pit_lap in enumerate(strategy.pit_laps):
            if pit_lap < curr_lap:
                return False, f"Pit lap {pit_lap} is in the past (current lap {curr_lap})."
            if pit_lap >= total_laps:
                return False, f"Pit lap {pit_lap} is at or beyond race finish {total_laps}."
            if i > 0 and (pit_lap - strategy.pit_laps[i - 1]) < self.config.minimum_stint_length:
                return False, f"Stint between stops ({pit_lap - strategy.pit_laps[i-1]} laps) is shorter than minimum {self.config.minimum_stint_length} laps."

        # 2. Validate current tyre can reach the first stop (hybrid or static)
        first_pit_lap = strategy.pit_laps[0] if strategy.pit_laps else total_laps
        laps_until_first_pit = first_pit_lap - curr_lap
        cond = getattr(state, "current_conditions", None)
        is_caution = bool(
            cond
            and (
                getattr(cond, "has_safety_car", False)
                or getattr(cond, "has_vsc", False)
                or getattr(cond, "has_red_flag", False)
            )
        )
        if (
            strategy.pit_laps
            and not is_caution
            and (current_tyre_age + laps_until_first_pit) < self.config.minimum_stint_length
            and (total_laps - curr_lap) >= self.config.minimum_stint_length
        ):
            return False, (
                f"Opening stint ({current_tyre_age + laps_until_first_pit} laps) is shorter "
                f"than minimum {self.config.minimum_stint_length} laps under green flag."
            )

        viable, reason = self._is_stint_viable_hybrid(
            compound=current_compound,
            stint_laps=laps_until_first_pit,
            start_age=current_tyre_age,
        )
        if not viable:
            return False, f"Current tyre ({current_compound}) cannot reach first stop: {reason}"

        # 3. Validate subsequent stint tyre wear (hybrid or static)
        if strategy.num_stops >= 1:
            for i, stint in enumerate(strategy.stints):
                # Subsequent stints always start on fresh (age=0) tyres after a pit stop
                if i > 0:
                    viable, reason = self._is_stint_viable_hybrid(
                        compound=stint.compound,
                        stint_laps=stint.target_laps,
                        start_age=0,  # Fresh tyres after pit stop
                    )
                    if not viable:
                        return False, f"Stint {stint.stint_number} ({stint.compound}): {reason}"

        # 4. F1 Two-Compound Regulation (Dry race)
        if self.config.enforce_f1_two_compound_rule:
            all_compounds_used = {current_compound}
            for comp in strategy.compounds:
                all_compounds_used.add(comp.upper())

            # If 0-stop is proposed, driver must have already completed a pit stop in the race
            if len(strategy.pit_laps) == 0:
                if prior_pit_count == 0:
                    return False, "F1 Regulation violation: Must use at least 2 distinct dry compounds during a dry race."
            else:
                # If driver hasn't pitted yet in the race, the forward plan must use at least 2 compounds
                if prior_pit_count == 0 and len(all_compounds_used) < 2:
                    return False, f"F1 Regulation violation: Strategy uses only 1 compound ({current_compound})."

        return True, "Valid"

    def generate_candidates(
        self,
        state: RaceState,
        ego_driver: str,
        horizon_laps: int | None = None,
        max_stops: int = 2,
    ) -> list[Strategy]:
        """
        Generate feasible candidate strategy families from current race state.
        
        Focuses on tactically meaningful strategy families:
        1. Undercut / Pit Now (Stop immediately on current lap)
        2. Nominal Pit Window (Stop in optimal degradation window)
        3. Stint Extension / Overcut (Extend stint for tyre offset)
        4. Alternative 2-Stop (Aggressive multi-stint pace)
        5. 0-Stop / Run to End (Only if already pitted and compound allows)
        """
        curr_lap = state.current_lap or 1
        total_laps = state.total_laps_expected or 57
        remaining_laps = max(0, total_laps - curr_lap)
        if remaining_laps <= 0:



            return [
                Strategy(
                    strategy_id="S01",
                    name="Run to Checkered Flag",
                    num_stops=0,
                    pit_laps=[],
                    compounds=[],
                    horizon_laps=1,
                    tactical_intent="track_position",
                )
            ]


        if horizon_laps is not None:
            h_laps = horizon_laps
        elif self.config.default_horizon_laps is not None:
            h_laps = self.config.default_horizon_laps
        else:
            h_laps = max(1, remaining_laps)

        driver_code = normalize_driver(ego_driver) or "EGO"
        participant = state.participants.get(driver_code)

        curr_compound = str(participant.compound if participant and participant.compound else "MEDIUM").upper()
        curr_tyre_age = int(participant.tyre_life if participant and participant.tyre_life is not None else 1)
        prior_pit_count = int(participant.pit_count if participant and participant.pit_count is not None else 0)

        stint_start_base = curr_lap - curr_tyre_age
        max_life = self.config.get_max_tyre_age(curr_compound)
        remaining_life_on_curr = max(0, max_life - curr_tyre_age)
        min_stint = self.config.minimum_stint_length

        # Usable dry compounds
        available_compounds = [c for c in self.config.dry_compounds if c != curr_compound]
        if not available_compounds:
            available_compounds = ["HARD", "MEDIUM"]

        candidates: list[Strategy] = []
        seen_ids: set[str] = set()

        # Maximum future stops permitted given prior pit stops
        max_future_stops = max(0, max_stops - prior_pit_count)

        # ---------------------------------------------------------------------
        # 1. ONE-STOP STRATEGY FAMILY (Only if within total stop budget)
        # ---------------------------------------------------------------------
        if max_future_stops >= 1:
            # Anchor pit windows to fixed stint-start race laps so targets stay
            # consistent lap-by-lap rather than drifting forward every lap.
            remaining_from_stint = max(1, total_laps - stint_start_base)
            early_anchor = stint_start_base + max(min_stint + 4, int(round(max_life * 0.55)))
            nominal_anchor = stint_start_base + max(
                min_stint + 6,
                min(max_life - 6, int(round(remaining_from_stint * 0.46))),
            )
            overcut_anchor = stint_start_base + max(min_stint + 6, max_life - 2)

            anchored_candidates: list[tuple[int, str, str]] = [
                (curr_lap, "undercut", "Undercut Now"),
                (early_anchor, "early", f"Early Window (L{early_anchor})"),
                (nominal_anchor, "nominal", f"Nominal Window (L{nominal_anchor})"),
                (overcut_anchor, "overcut", f"Overcut Extension (L{overcut_anchor})"),
            ]

            # Deduplicate by target race lap while preserving earliest intent
            pit_lap_options: list[tuple[int, str, str]] = []
            seen_pit_laps: set[int] = set()
            for pit_lap, intent, desc in anchored_candidates:
                if pit_lap < curr_lap or pit_lap >= total_laps:
                    continue
                if pit_lap in seen_pit_laps:
                    continue
                seen_pit_laps.add(pit_lap)
                pit_lap_options.append((pit_lap, intent, desc))

            # If all fixed anchors are already behind curr_lap, keep one forward fallback if viable
            if all(pl == curr_lap for pl, _, _ in pit_lap_options) and remaining_life_on_curr >= 4:
                fwd_lap = min(total_laps - 1, curr_lap + max(2, remaining_life_on_curr - 2))
                if fwd_lap > curr_lap and fwd_lap not in seen_pit_laps:
                    pit_lap_options.append((fwd_lap, "overcut", f"Late Window (L{fwd_lap})"))

            for pit_lap, intent, desc in pit_lap_options:
                offset = pit_lap - curr_lap
                for next_comp in available_compounds:
                    # Hybrid check: verify second stint is viable under degradation model
                    stint2_length = total_laps - pit_lap
                    stint2_viable, _ = self._is_stint_viable_hybrid(
                        compound=next_comp,
                        stint_laps=stint2_length,
                        start_age=0,
                    )
                    if not stint2_viable:
                        continue

                    strat_id = f"1S_{curr_compound[0]}{next_comp[0]}_L{pit_lap:02d}"
                    if strat_id in seen_ids:
                        continue

                    stints = [
                        StintPlan(
                            stint_number=prior_pit_count + 1,
                            compound=curr_compound,
                            target_laps=curr_tyre_age + offset,
                            start_lap=stint_start_base,
                            end_lap=pit_lap,
                        ),
                        StintPlan(
                            stint_number=prior_pit_count + 2,
                            compound=next_comp,
                            target_laps=stint2_length,
                            start_lap=pit_lap,
                            end_lap=total_laps,
                        ),
                    ]

                    strat = Strategy(
                        strategy_id=strat_id,
                        name=f"1-Stop: {curr_compound[0]}->{next_comp[0]} ({desc})",
                        num_stops=1,
                        pit_laps=[pit_lap],
                        compounds=[next_comp],
                        stints=stints,
                        horizon_laps=h_laps,
                        tactical_intent=intent,
                        assumptions={
                            "pit_lap": pit_lap,
                            "compound_switch": f"{curr_compound} -> {next_comp}",
                            "stint_extension_laps": offset,
                        },
                    )

                    is_valid, _ = self.validate_strategy(strat, state, ego_driver)
                    if is_valid:
                        candidates.append(strat)
                        seen_ids.add(strat_id)

        # ---------------------------------------------------------------------
        # 2. TWO-STOP STRATEGY FAMILY (If race distance and laps permit)
        # ---------------------------------------------------------------------
        if max_future_stops >= 2 and remaining_laps >= (min_stint * 2 + 2):
            # Anchor Stop 1 to fixed stint-split target laps instead of sliding curr_lap + 3
            remaining_from_stint = max(1, total_laps - stint_start_base)
            p1_nominal = stint_start_base + max(
                min_stint + 4,
                min(max_life - 8, int(round(remaining_from_stint * 0.32))),
            )
            p1_late = stint_start_base + max(
                min_stint + 5,
                min(max_life - 4, int(round(remaining_from_stint * 0.42))),
            )

            stop1_candidates = [curr_lap]
            if curr_lap < p1_nominal < total_laps - (min_stint + 3):
                stop1_candidates.append(p1_nominal)
            elif curr_lap < p1_late < total_laps - (min_stint + 3):
                stop1_candidates.append(p1_late)

            seen_p1: set[int] = set()
            for p1 in stop1_candidates:
                if p1 in seen_p1 or p1 < curr_lap:
                    continue
                seen_p1.add(p1)

                p2 = p1 + max(min_stint + 2, (total_laps - p1) // 2)
                if p2 >= total_laps - 2:
                    continue

                dry_compounds = [c.upper() for c in (self.config.dry_compounds or ["SOFT", "MEDIUM", "HARD"])]
                for comp1 in dry_compounds:
                    for comp2 in dry_compounds:
                        # F1 Two-Compound Regulation (Dry race):
                        # Across the entire race, at least 2 distinct dry compounds must be used.
                        # If driver hasn't pitted yet (prior_pit_count == 0), the full compound sequence
                        # [curr_compound, comp1, comp2] must contain at least 2 unique compounds.
                        if self.config.enforce_f1_two_compound_rule and prior_pit_count == 0:
                            if len({curr_compound, comp1, comp2}) < 2:
                                continue

                        # Hybrid check: verify stint 2 and stint 3 are viable under degradation model
                        stint2_length = p2 - p1
                        stint2_viable, _ = self._is_stint_viable_hybrid(
                            compound=comp1,
                            stint_laps=stint2_length,
                            start_age=0,
                        )
                        if not stint2_viable:
                            continue

                        stint3_length = total_laps - p2
                        stint3_viable, _ = self._is_stint_viable_hybrid(
                            compound=comp2,
                            stint_laps=stint3_length,
                            start_age=0,
                        )
                        if not stint3_viable:
                            continue

                        strat_id = f"2S_{curr_compound[0]}{comp1[0]}{comp2[0]}_L{p1:02d}_L{p2:02d}"
                        if strat_id in seen_ids:
                            continue

                        s1_off = p1 - curr_lap
                        stints = [
                            StintPlan(
                                stint_number=prior_pit_count + 1,
                                compound=curr_compound,
                                target_laps=curr_tyre_age + s1_off,
                                start_lap=stint_start_base,
                                end_lap=p1,
                            ),
                            StintPlan(
                                stint_number=prior_pit_count + 2,
                                compound=comp1,
                                target_laps=stint2_length,
                                start_lap=p1,
                                end_lap=p2,
                            ),
                            StintPlan(
                                stint_number=prior_pit_count + 3,
                                compound=comp2,
                                target_laps=stint3_length,
                                start_lap=p2,
                                end_lap=total_laps,
                            ),
                        ]

                        strat = Strategy(
                            strategy_id=strat_id,
                            name=f"2-Stop: {curr_compound[0]}->{comp1[0]}->{comp2[0]} (Laps {p1}, {p2})",
                            num_stops=2,
                            pit_laps=[p1, p2],
                            compounds=[comp1, comp2],
                            stints=stints,
                            horizon_laps=h_laps,
                            tactical_intent="aggressive_pace",
                            assumptions={
                                "pit_laps": [p1, p2],
                                "compounds": [comp1, comp2],
                            },
                        )

                        is_valid, _ = self.validate_strategy(strat, state, ego_driver)
                        if is_valid:
                            candidates.append(strat)
                            seen_ids.add(strat_id)

        # ---------------------------------------------------------------------
        # 3. ZERO-STOP / NO MORE PITS (If driver already completed mandatory stop)
        # ---------------------------------------------------------------------
        if prior_pit_count >= 1:
            strat_id = f"0S_{curr_compound[0]}"
            if strat_id not in seen_ids:
                strat = Strategy(
                    strategy_id=strat_id,
                    name=f"0-Stop: Stay Out to End ({curr_compound})",
                    num_stops=0,
                    pit_laps=[],
                    compounds=[],
                    stints=[
                        StintPlan(
                            stint_number=prior_pit_count,
                            compound=curr_compound,
                            target_laps=curr_tyre_age + remaining_laps,
                            start_lap=stint_start_base,
                            end_lap=total_laps,
                        )
                    ],
                    horizon_laps=h_laps,
                    tactical_intent="track_position",
                    assumptions={"remaining_laps": remaining_laps},
                )
                is_valid, _ = self.validate_strategy(strat, state, ego_driver)
                if is_valid:
                    candidates.append(strat)
                    seen_ids.add(strat_id)

        # Fallback guarantee: if for any reason candidate list is empty, produce standard 1-stop
        if not candidates:
            fallback_comp = "HARD" if curr_compound != "HARD" else "MEDIUM"
            pit_lap = min(curr_lap + max(1, remaining_life_on_curr // 2), total_laps - 1)
            strat_id = f"1S_{curr_compound[0]}{fallback_comp[0]}_L{pit_lap:02d}"
            strat = Strategy(
                strategy_id=strat_id,
                name=f"1-Stop Default: {curr_compound[0]}->{fallback_comp[0]} (Lap {pit_lap})",
                num_stops=1,
                pit_laps=[pit_lap],
                compounds=[fallback_comp],
                stints=[],
                horizon_laps=h_laps,
                tactical_intent="nominal",
            )
            candidates.append(strat)

        return candidates
