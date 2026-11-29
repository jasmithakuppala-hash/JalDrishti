# JalDrishti Phase B4: Root-Cause Error Analysis Summary

**Date:** 2026-11-28 22:19:56  
**Evaluated Sample:** Retrospective 2026 Test (62,115 total telemetry predictions at 24h lead)

---

## 1. Primary Error Drivers Identified

### A. Known Development vs Held Unseen Stations Disparity (Spatial Generalisation Bottleneck)
- **Known Stations (Temporal Test):**
  - Persistence MAE: **0.2921 m**
  - LGBM L1 MAE: **0.2806 m**
  - Hierarchical Soft Accuracy: **69.40%**
  - Significant Event Proportion: **40.12%**
- **Unseen Held Stations (Spatial Test):**
  - Persistence MAE: **0.8158 m** (2.8x higher than known stations)
  - LGBM L1 MAE: **0.8406 m**
  - Hierarchical Soft Accuracy: **58.45%**
  - Significant Event Proportion: **52.65%** (Higher proportion of events, 52.6% vs 40.1%)
- **Root Cause:** Standard models overfit to station-specific absolute depth ranges and depth levels. Held stations have different mean depths and local hydrogeological responses that are unseen during training.
- **Solution for B4:** Station-invariant normalization (rolling median/MAD z-score, relative quantile position in station's verified range), and station-group balanced sample weighting.

---

### B. Diurnal Groundwater Dynamics & Time-of-Day Asymmetry
- **Drawdown Asymmetry:**
  - Hour 12 & 18 show markedly higher proportions of decreasing water levels (29.07%) compared to Hour 0 & 6 (17.88%).
  - Pumping extraction happens predominantly during daytime business and industrial operating hours, causing diurnal water table depressions that recover overnight.
- **Root Cause:** Previous feature sets lacked diurnal cycle features ($t-24\text{h}$ same-hour lag, hour-of-day sine/cosine, diurnal amplitude proxy).
- **Solution for B4:** Engineer explicit 24h same-hour lag delta ($\Delta y_{t-24\text{h}}$), 168h same-hour lag delta ($\Delta y_{t-168\text{h}}$), hour-of-day harmonic embeddings, and daytime pumping extraction proxy.

---

### C. Measurement Volatility & Stuck Sensor Anomalies
- **Volatility Breakdown:**
  - High and extreme volatility quartiles (Q3, Q4) show significantly lower directional accuracy (53.18%) but higher event recall (96.38%).
  - Low volatility (Q1) is overwhelmingly stable (90%+ stable), where standard classifiers predict stable correctly but fail when micro-drifts occur.
- **Stuck Sensors:**
  - Samples with consecutive identical readings (is_stuck=1) have a true event rate of only 7.74%.
- **Solution for B4:** Add explicit data quality indicators (stuck sensor streak length, recent jump indicator, local noise-to-signal ratio) and volatility-adaptive classifier weighting.

---

### D. Seasonality & Weather Attenuation
- **Dry Summer (Mar-May):** Low event rate, steady monotonic drawdown; high accuracy (66.72%).
- **Monsoon (Jun-Sep):** High event rate (44.36%), sharp recharge events and high volatility. Event recall is high (87.48%), but false alarms increase due to delayed infiltration.
- **Solution for B4:** Infiltration decay models and non-linear multi-scale antecedent precipitation indices.
