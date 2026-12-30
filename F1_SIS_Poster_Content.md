# F1-SIS: Formula 1 Strategic Intelligence System
### *Adaptive Real-Time Decision Intelligence & Reinforcement Learning Strategy Engine for Formula 1*

**Institution**: Mukesh Patel School of Technology Management & Engineering (MPSTME), SVKM's NMIMS University  
**Department**: Department of Applied Computing  
**Authors**: Roshith Prakash, Pratham Parmar, Rushil Patel, Soumyadeep Das  
**Mentor**: Dr. Soni Sweta  
**Project Repository**: [https://github.com/roshith-prakash/F1-SIS-Capstone-Project](https://github.com/roshith-prakash/F1-SIS-Capstone-Project)  

---

## 📌 Poster Layout Mapping

```text
┌────────────────────────────────────────────────────────Project Title────────────────────────────────────────────────────────┐
│ [Row 1 Left Column]         │  [Image 01: Top Banner Slot]                                                                 │
│ Introduction & Objectives   │  End-to-End Real-Time Autonomous Decision Pipeline Architecture                               │
├─────────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────────────┤
│ [Row 2 Left Column]         │  [Image 02: Middle Left Slot]             │  [Image 03: Middle Right Slot]                    │
│ Methodology & ML Ensemble   │  Lap Time Predictor Parity & Residuals    │  Non-Linear Compound Tyre Degradation Curves      │
├─────────────────────────────┼───────────────────────────────────────────┼───────────────────────────────────────────────────┤
│ [Row 3 Left Column]         │  [Image 04: Lower Left Slot]              │  [Image 05: Lower Right Slot]                     │
│ RL Strategy & Decision DQN  │  Grid-Wide Opponent Pit Window Heatmap    │  2025 Season Grounded Advantage vs. Pit Wall      │
├─────────────────────────────┴───────────────────────────────────────────┴───────────────────────────────────────────────────┤
│ [Bottom Column 1]           │  [Bottom Column 2]                        │  [Bottom Column 3]                                │
│ Model Validation & Accuracy │  2025 Season Counterfactual Analysis      │  Discussion, References & Acknowledgements        │
└─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 🟩 Row 1 — Left Column (Top Section)
*Position: Left of Image 01 (Top Architecture Banner)*

### Paragraph 1: Problem Context & Motivation
Formula 1 race strategy is a high-stakes, time-critical optimization process operating under extreme dynamic uncertainty, where pit-stop timing, tyre degradation, caution periods, and multi-car traffic intervals determine championship outcomes. While modern Formula 1 constructor teams record tens of millions of telemetry data points per Grand Prix weekend, real-time tactical pit-wall decisions—such as reacting to sudden safety cars, executing undercuts or overcuts, and managing exponential tyre degradation cliffs—remain heavily reliant on human heuristic intuition under severe cognitive load. Existing racing models in academic literature predominantly focus on retrospective simulations or isolated single-car lap-time regressions without accounting for competitive multi-agent traffic dynamics, stochastic safety car hazards, or strict zero-future-leakage constraints.

### Paragraph 2: F1-SIS Framework & Core Objectives
To overcome these limitations, the Formula 1 Strategic Intelligence System (F1-SIS) introduces an autonomous, real-time decision-support architecture that evaluates races lap-by-lap during live running without access to future race information. The framework integrates a predictive machine learning ensemble with a candidate-conditioned Reinforcement Learning (RL) decision engine to generate optimal tactical commands (`STAY_OUT` vs. `PIT_<COMPOUND>`) accompanied by natural language explainability. The core project objectives are: (1) universal multi-circuit lap time regression decoupled from driver identity, (2) non-linear compound-specific tyre degradation estimation modeling thermal wear cliffs and circuit abrasiveness, (3) real-time safety car hazard and opponent pit-stop likelihood profiling, and (4) autonomous reinforcement learning strategy optimization validated against historical Formula 1 pit-wall operations.

---

## 🟩 Row 2 — Left Column (Middle Section)
*Position: Left of Image 02 & Image 03*

### Paragraph 1: Telemetry Data Ingestion & State Generation
The data engineering pipeline ingests granular telemetry from the 2018 through 2025 FIA Formula 1 World Championship seasons using the FastF1 framework, processing over 45,000 competitive laps across all 25 championship calendar circuits. Raw telemetry streams comprising sector pacings, speed-trap velocities, tyre compound age, track asphalt temperature evolution, weather conditions, and relative gap deltas are synthesized into a unified 22-dimensional normalized race-state vector. To prevent driver identity from confounding vehicle pace, a Dynamic Team Pace Tracker employs an Exponential Moving Average (EMA) of constructor development drift, isolating true chassis-aerodynamic performance from driver idiosyncrasies.

### Paragraph 2: Predictive Machine Learning Ensemble
The predictive layer decomposes the racing environment into four calibrated submodels. The universal lap time regressor utilizes an optimized XGBoost model with histogram gradient boosting to forecast baseline lap times across all circuits. The non-linear tyre degradation submodel formulates compound-specific pace loss by coupling base pace offsets with quadratic and exponential wear penalties, scaled by empirical circuit asphalt abrasiveness multipliers ranging from 0.60x (Monaco) to 1.50x (Qatar). Concurrently, multi-horizon calibrated classifiers forecast 1-lap, 3-lap, and 5-lap Safety Car and Virtual Safety Car deployment probabilities based on sector speed variances, weather trends, and historical circuit risk priors.

### Paragraph 3: Competitor Behavior & Overtake Modeling
Competitor pit-stop likelihood is modeled through Isotonic-calibrated gradient boosting, generating well-calibrated per-lap probabilities $P(\text{PIT} \mid \text{state})$ for all 19 rivals on track to anticipate undercut attempts before pit-lane entry. Overtake feasibility incorporates circuit-specific aerodynamic resistance indices and turbulent dirty air wake penalties within 1.0 second DRS trains.

---

## 🟩 Row 3 — Left Column (Lower Section)
*Position: Left of Image 04 & Image 05*

### Paragraph 1: Strategy Consequence Layer & Monte Carlo Rollouts
The strategic selection layer operates as a receding-horizon optimization system. In the consequence layer, the Strategy Engine dynamically generates valid one-stop, two-stop, and three-stop candidate strategy paths compliant with FIA Sporting Regulations (Article 30.5.m), enforcing mandatory pit stops and the usage of at least two distinct dry tyre compounds. Parallelized Monte Carlo scenario rollouts simulate stochastic caution periods, pit-lane transit deficits, and on-track traffic re-entry queues over an 8-lap lookahead horizon, generating expected race completion times, probability density distributions, and risk-adjusted utility metrics for each viable candidate path.

### Paragraph 2: Candidate-Conditioned Dueling Double-DQN Policy
The selection policy employs a Candidate-Conditioned Dueling Double Deep Q-Network (Double-DQN) spanning 22,594 trainable parameters, decoupling State-Value estimation $V(s)$ from candidate Action-Advantage streams $A(s, c)$. To guarantee physical and tactical realism, a Race-to-Flag Pit Stop Payback Filter disallows discretionary green-flag stops unless remaining laps can mathematically recover the 21–24 second pit transit loss through fresher tyre pace before the checkered flag. Symmetrical transit modeling accounts for both pit entry deceleration and pit exit acceleration deltas, eliminating transit leakage across race states.

### Paragraph 3: Tactical Action Mapping & Explainability
The network's selected action is mapped into an immediate tactical pit-wall directive (e.g., `BOX THIS LAP FOR MEDIUM`) supported by an Explainability Engine that translates neural Q-values, counterfactual regret deltas, and Monte Carlo confidence intervals into plain-text race engineer communications.

---

## 🟩 Row 4 — Bottom 3 Columns

### Column 1 (Left): Model Accuracy & Validation Metrics

#### Predictive Submodel Evaluation
Rigorous empirical evaluation across 2022–2024 training data and held-out 2025 competition laps confirms the superior accuracy of the predictive submodel ensemble. The universal multi-circuit lap time regressor achieves a training Root Mean Square Error (RMSE) of 0.2523 seconds and a Mean Absolute Error (MAE) of 0.1538 seconds, explaining 99.95% of lap time variance ($R^2 = 0.9995$) across all 25 calendar tracks, outperforming academic literature baselines (1.3200s) and IEEE INDISCON benchmarks (0.6600s). On 20,174 unseen competitive laps from the 2025 season, the model maintains high generalization with $R^2 = 0.9503$.

#### Tyre & Caution Model Precision
The non-linear tyre degradation model demonstrates an MAE of 0.3830 seconds per lap, accurately predicting mechanical cliff onset and thermal recovery during safety car periods. The calibrated opponent classifier achieves high precision in pit-window identification, enabling the strategy engine to project competitor track re-entry coordinates with an average error of less than 0.8 seconds, providing robust predictive inputs for reinforcement learning rollouts.

---

### Column 2 (Center): Grounded 2025 Season Counterfactual Analysis

#### Season-Wide Comparative Backtesting
The autonomous F1-SIS decision policy was backtested across all 19 completely dry finished Grands Prix of the 2025 Formula 1 World Championship for Max Verstappen (Red Bull Racing) under strictly zero future-leakage conditions. Against actual historical pit-wall operations, the AI system achieved a cumulative net strategic advantage of +108.79 seconds, averaging +5.73 seconds gained per Grand Prix (median: +6.00s). The AI completed races faster than Red Bull's actual pit wall in 17 out of 19 races, achieving an 89.5% win rate over historical pit-wall execution.

#### Strategic Outcomes & Policy Robustness
Tactically, the system secured 12 race victories compared to Red Bull's actual 8 (+4 net wins in Canada, China, Netherlands, and Saudi Arabia) and 15 podium finishes. Average pit stops decreased from 1.63 actual to 1.21 AI stops per race by eliminating redundant pit stops and exploiting overcuts on durable compounds. Across all 1,145 lap decisions evaluated throughout the season, 100% were executed purely by the neural policy with zero heuristic fallbacks, validating the robustness of the trained RL architecture.

---

### Column 3 (Right): Discussion, References & Acknowledgements

#### Discussion & Future Scope
The results confirm that coupling multi-circuit machine learning with candidate-conditioned reinforcement learning provides substantial strategic advantage over conventional pit-wall heuristics. By evaluating candidate consequence distributions in real time, F1-SIS avoids premature reaction to competitor undercuts while maximizing clean air running. Future work will expand into dynamic mixed-weather transitions and driver radio audio sentiment integration.

#### Key References
1. **A. Heilmeier et al.**, *"A Race Simulation for Strategy Decisions in Circuit Motorsports,"* IEEE ITSC, 2018.  
2. **A. Heilmeier et al.**, *"Application of Monte Carlo Methods in Race Simulation,"* Applied Sciences, 2020.  
3. **V. Mistry & W. Smith**, *"AutoF1: An RNN-Based Strategy Simulator,"* IEEE ITSC, 2025.  
4. **IEEE INDISCON**, *"Lap Time Prediction in Formula 1 using Gradient Boosted Trees,"* 2024.  

#### Acknowledgements
We express our sincere gratitude to **Dr. Soni Sweta**, Department of Applied Computing, MPSTME, SVKM's NMIMS, for her continuous mentorship, domain guidance, and academic support throughout this capstone project.

```text
project hyperlink : https://github.com/roshith-prakash/F1-SIS-Capstone-Project
```

---

## 🖼️ Image Captions & Image File Paths

| Slot in Template | Caption Text (Formatted for Template) | Image Asset Path |
| :--- | :--- | :--- |
| **Top Wide Slot** | `Image 01: F1-SIS End-to-End Real-Time Autonomous Decision & Reinforcement Learning Pipeline.` | [`outputs/plots/poster_ready/poster_plot_top_architecture.png`](file:///c:/Roshith/Projects/F1-SIS/outputs/plots/poster_ready/poster_plot_top_architecture.png) |
| **Middle Left Slot** | `Image 02: Multi-Circuit Lap Time Predictor Accuracy (R² = 0.9995, MAE = 0.154s) across 25 FIA calendar tracks.` | [`outputs/plots/poster_ready/poster_plot_1_laptime_accuracy.png`](file:///c:/Roshith/Projects/F1-SIS/outputs/plots/poster_ready/poster_plot_1_laptime_accuracy.png) |
| **Middle Right Slot** | `Image 03: Non-linear compound tyre degradation dynamics capturing thermal cliffs and track abrasiveness.` | [`outputs/plots/poster_ready/poster_plot_2_tyre_degradation.png`](file:///c:/Roshith/Projects/F1-SIS/outputs/plots/poster_ready/poster_plot_2_tyre_degradation.png) |
| **Lower Left Slot** | `Image 04: Grid-wide competitor pit stop probability heatmap P(PIT_3L | s_t) for real-time undercut anticipation.` | [`outputs/plots/poster_ready/poster_plot_3_opponent_pit_heatmap.png`](file:///c:/Roshith/Projects/F1-SIS/outputs/plots/poster_ready/poster_plot_3_opponent_pit_heatmap.png) |
| **Lower Right Slot** | `Image 05: 2025 F1 Season grounded evaluation: +108.79s cumulative advantage and +4 net victories over actual pit wall.` | [`outputs/plots/poster_ready/poster_plot_4_season_2025_advantage.png`](file:///c:/Roshith/Projects/F1-SIS/outputs/plots/poster_ready/poster_plot_4_season_2025_advantage.png) |

---

## 🏷️ Footer Bar (Bottom Line)

```text
Left Metadata:
4000XXXX | ROSHITH PRAKASH, PRATHAM PARMAR, RUSHIL PATEL, SOUMYADEEP DAS
MENTOR: DR. SONI SWETA

Right Metadata:
[NMIMS LOGO] MUKESH PATEL SCHOOL OF TECHNOLOGY MANAGEMENT & ENGINEERING
```

