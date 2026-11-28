# 📓 F1-SIS Jupyter Notebooks

This directory contains the core research, exploration, and model calibration notebooks for the **Formula 1 Strategic Intelligence System (F1-SIS)**.

---

## 🏎️ Model Notebook Catalog

| Notebook | Subsystem | Description | Primary Libraries |
| :--- | :--- | :--- | :--- |
| [`Lap_Time_Prediction.ipynb`](file:///c:/Roshith/Projects/F1-SIS/notebooks/Lap_Time_Prediction.ipynb) | Lap Time Regressor | 25-circuit XGBoost model training, track/team encoding, residual pace offsets, and feature importance. | XGBoost, scikit-learn, FastF1, pandas |
| [`tyre_deg_model.ipynb`](file:///c:/Roshith/Projects/F1-SIS/notebooks/tyre_deg_model.ipynb) | Tyre Degradation | Non-linear thermal & mechanical tyre degradation curves, compound delta calibration, and stint validation. | XGBoost, scikit-learn, matplotlib, numpy |
| [`SC_Risk_Estimation.ipynb`](file:///c:/Roshith/Projects/F1-SIS/notebooks/SC_Risk_Estimation.ipynb) | Safety Car & VSC | Multi-horizon Safety Car / VSC hazard modeling, survival analysis, and circuit incident priors. | scikit-learn, joblib, seaborn |
| [`Opponent_Model.ipynb`](file:///c:/Roshith/Projects/F1-SIS/notebooks/Opponent_Model.ipynb) | Opponent Behavior | Opponent pit-stop likelihood classification, Platt scaling, and Isotonic probability calibration. | LightGBM, scikit-learn, pandas |
| [`Overtake_Model.ipynb`](file:///c:/Roshith/Projects/F1-SIS/notebooks/Overtake_Model.ipynb) | Overtake Difficulty | Circuit DRS zone efficiency, track resistance indexing, and delta overtake probability mapping. | scikit-learn, scipy, matplotlib |
| [`Pitstop_Model.ipynb`](file:///c:/Roshith/Projects/F1-SIS/notebooks/Pitstop_Model.ipynb) | Pit Stop Dynamics | Pit lane transit speed limits, stationary service duration distributions, and pit loss modeling. | scipy.stats, numpy, pandas |
| [`Strategy_engine.ipynb`](file:///c:/Roshith/Projects/F1-SIS/notebooks/Strategy_engine.ipynb) | Consequence Engine | Multi-stop candidate strategy generation, Monte Carlo race rollouts, and deterministic evaluators. | NumPy, Python dataclasses |
| [`race_state_visualizer.ipynb`](file:///c:/Roshith/Projects/F1-SIS/notebooks/race_state_visualizer.ipynb) | Telemetry & Replay | Interactive multi-model race telemetry visualization, snapshot replay, and gap evolution plots. | Matplotlib, FastF1, ipywidgets |

---

## 💡 Usage Notes

- When executing these notebooks, set the working directory to the project root (`..`) or ensure `src/` and `data_fastf1_v1/` are in the search path.
- Serialized model outputs produced by these notebooks are saved into the `models/` directory for consumption by the production `src/` engine adapters.
