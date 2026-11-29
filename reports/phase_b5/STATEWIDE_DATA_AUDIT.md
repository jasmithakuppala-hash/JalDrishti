# JalDrishti: Complete Telangana Groundwater Dataset Audit

**Audit Date:** 2026-11-28 22:42:02  
**Data Scope:** Complete Telangana State Monitoring Network (CGWB & TGWWD)  

---

## 1. Inventory & Historical Information Available

| Monitoring Track | Scope | Stations ($N$) | Dev Stations | Spatial Test Stations | Pre-2026 Total Obs | Pre-2026 Training Obs | 2026 Eval Obs | Data Expansion Ratio |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Telemetry (Automated DWLR)** | **Hyderabad Core** | 108 | 84 | 14 | 338,823 | 148,879 | 58,630 | 1.0x (Baseline) |
| **Telemetry (Automated DWLR)** | **Telangana Statewide** | 821 | 678 | 79 | 2,829,039 | 1,439,997 | 454,378 | **9.67x More Training Data** |
| **Manual (Piezometer Tape)** | **Hyderabad Core** | 89 | 67 | 12 | 10,958 | 10,248 | 105 | 1.0x (Baseline) |
| **Manual (Piezometer Tape)** | **Telangana Statewide** | 1,681 | 1,427 | 127 | 168,142 | 158,112 | 9,215 | **15.43x More Training Data** |

---

## 2. Scientific Data Harmonisation & Compatibility Decisions

1. **Why Statewide Telemetry is Fully Compatible with Hyderabad Forecasting:**
   - Both Hyderabad and regional Telangana automated stations use pressure transducers recording water head in `sensor_level_m` at 6-hourly intervals.
   - **Datum Invariance in Delta Space:** Because models predict $\Delta y = y(t + \tau) - y(t)$, station-specific elevation datums and sensor installation depths cancel out mathematically.
   - **Physical Relevance:** Regional Telangana piezometers in Medchal-Malkajgiri, Rangareddy, Sangareddy, Siddipet, and Nalgonda surround Hyderabad in the Musi river basin and share identical granitic/gneissic fractured rock hydrogeological characteristics.
   - **Training Sample Increase:** Expanding from Hyderabad-only to statewide development stations increases pre-2026 telemetry training observations from **148,879** to **1,588,876** (a **10.67-fold increase**).

2. **Why Telemetry and Manual Networks Must Not Be Directly Pooled:**
   - **Sampling Scale Mismatch:** Telemetry measures dynamic diurnal fluctuations and 6-hourly storm responses; manual tape measurements represent smoothed monthly static water levels.
   - **Vertical Coordinate Discrepancy:** Telemetry records positive sensor levels ($sensor\_level\_m$), while manual records depth below ground level ($depth\_mbgl$). Pooling them into a single regression head would inject artificial scale bimodality.
   - **Track Separation:** Telemetry and Manual forecasting pipelines remain strictly separated, while benefiting from statewide regional expansion within their respective tracks.

3. **Strict Evaluation Integrity & Zero Leakage:**
   - **Temporal Quarantine:** All data on or after `2026-01-01` is strictly quarantined for retrospective evaluation.
   - **Spatial Quarantine:** 93 spatial test stations (14 in Hyderabad, 79 statewide) are strictly excluded from pretraining, training, feature clustering, and graph construction.
