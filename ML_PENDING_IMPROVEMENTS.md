# JalDrishti — ML Pending Improvements & Audit Log

**Checkpoint Date:** 2026-11-28  
**Frozen ML Baseline:** Phase B5 (`models/phase_b5/frozen_architecture.json`)  
**Status:** Frozen for platform backend and application integration. To be revisited after end-to-end system deployment.

---

## 1. Context & Purpose

This document formally records all identified machine learning limitations, evaluation edge-cases, metric inconsistencies, and pending model refinements discovered during Phases 4D through B5.

Per project engineering policy:
1. All trained model artifacts, feature encoders, scalers, conformal calibrators, and evaluation CSVs in `models/phase4/`, `models/phase_b/`, `models/phase_b2/`, `models/phase_b3/`, `models/phase_b4/`, and `models/phase_b5/` are strictly **preserved**.
2. The ML architecture is decoupled into three modular engines:
   - **Engine 1: Numerical Depth Regressor**
   - **Engine 2: Directional Classifier** (3-Class: Decreasing, Stable, Increasing)
   - **Engine 3: Cost-Sensitive Significant-Change Event Detector**
3. Where machine learning models fail to conclusively demonstrate $\ge 5\%$ dual-split MAE gain over baseline or exhibit degenerate behavior, **Persistence** and **Safe Mode Suppression** are enforced.
4. The backend service layer (`services/forecast.py`, `services/ml_engine.py`) exposes modular interfaces so future ML improvements automatically propagate without UI refactoring.

---

## 2. Documented Inconsistencies & Limitations to Revisit

### 2.1 24-Hour LightGBM Acceptance vs. Persistence
- **Current Observation:** 
  - On the retrospective temporal holdout ($N=58,630$), LightGBM Delta Regressor achieves $\text{MAE} = 0.2750\text{ m}$ vs Persistence $\text{MAE} = 0.2900\text{ m}$ (+5.17% gain).
  - On the spatial holdout ($N=3,485$), LightGBM achieves $\text{MAE} = 0.8158\text{ m}$ vs Persistence $\text{MAE} = 0.9660\text{ m}$ (+15.55% gain).
  - Both splits surpass the $\ge 5\%$ threshold. However, Level $R^2$ is heavily influenced by station-specific measurement offsets across heterogeneous borewells, while Delta $R^2$ remains modest ($0.081$).
- **Pending Action:** Post-launch fine-tuning must investigate spatiotemporal graph neural networks or multi-task Huber ensembles with explicit geologic transmissivity features to improve Delta $R^2$.

### 2.2 7-Day Huber Regressor Rejection
- **Current Observation:**
  - Spatial Holdout: MAE $1.6886\text{ m}$ vs Persistence $1.9661\text{ m}$ (+14.11% gain).
  - Temporal Holdout: MAE $0.6901\text{ m}$ vs Persistence $0.7020\text{ m}$ (+1.70% gain).
- **Resolution Enforced:** Failed dual-split criterion ($\ge 5\%$ required on both splits). Persistence remains locked as the official production numerical engine at 7d.
- **Pending Action:** Re-evaluate feature representations (e.g. rolling 7d cumulative pumping proxy, weekly Fourier seasonal cycles) to boost temporal gain beyond $5\%$.

### 2.3 Long-Horizon Spatial Generalisation (60d, 90d, 1-Month)
- **Current Observation:**
  - 60-day spatial ROC-AUC drops to $42.20\%$.
  - 90-day spatial ROC-AUC drops to $27.05\%$ with Youden's $J = -0.0303$ and $100\%$ FPR.
  - 1-month manual spatial holdout ($N=4$) has 0 true decreasing events, rendering decreasing recall undefined and yielding Youden's $J = 0.00$.
- **Resolution Enforced:** **Automated emergency event advisories are disabled (`advisory_enabled: false`)** for 60d spatial, 90d spatial, and 1m manual spatial extrapolation. Numerical depth bounds and directional trends remain active.
- **Pending Action:** Collect additional spatial validation well cohorts across Telangana/Hyderabad sub-basins with multi-year continuous logs before enabling automated long-horizon spatial crisis advisories.

### 2.4 Prediction Interval Coverage & Conformal Residual Distribution
- **Current Observation:**
  - Symmetrised conformal score calibration achieves target $90\%$ coverage ($89.97\%$ to $90.58\%$) across all horizons on retrospective test cohorts.
  - However, residual distributions exhibit heavy non-Gaussian tails during monsoon onset periods (extreme single-day recharge events).
- **Pending Action:** Implement asymmetric, heteroscedastic split-conformal quantile regressors or localized conformal prediction (Mondrian conformal prediction conditioned on aquifer lithology) to tighten interval widths while preserving coverage during high-variance weather transitions.

### 2.5 Geodetic Vertical Datum & Terminology
- **Current Observation:**
  - State DWLR telemetry probes report water column height / pressure depth relative to the logger sensor, not mean sea level (MSL) or ground level (bgl) without station casing elevation calibration.
- **Resolution Enforced:**
  - Alerts are strictly labeled as **"Increasing Measurement"** or **"Decreasing Measurement"** in telemetry data.
  - "Depth to Water Level (m bgl)" is used exclusively for manual CGWB/SGWD monitoring wells where ground level reference is surveyed.

---

## 3. Modular Architecture & Replaceability Contract

To guarantee seamless replacement when ML fine-tuning resumes:
1. `services/ml_engine.py` provides an abstract base class `BaseForecastingEngine` with methods:
   - `predict_numerical(horizon, station_id, features) -> NumericalForecastResult`
   - `predict_direction(horizon, station_id, features) -> DirectionalClassificationResult`
   - `detect_significant_change(horizon, station_id, features) -> ChangeDetectionResult`
   - `get_conformal_bounds(horizon, station_id, level) -> Tuple[float, float]`
2. All backend routes and intelligence services query `services/ml_engine.py` through this contract.
3. Model files are loaded dynamically from `models/phase_b5/frozen_architecture.json`. Upgrading a model requires only dropping a new serialized checkpoint into `models/` and updating the configuration file, with zero changes to the FastAPI routes or frontend client.
