# JalDrishti | Phase 4 Final Model Validation & Service Architecture Report
**28 November 2026 · Hyderabad Historical Footprint · PS 1705 DataNyx UrbanTech**  
*Unified Forecasting Service, Frozen Model Verification & Bhashini Multilingual Integration*

---

## Executive Summary & Final Model Approvals

Phase 4 evaluated the locked candidate models on the untouched 2026 test sets and finalized the production forecasting engine and multilingual communication service for JalDrishti. In accordance with the frozen acceptance rules formulated at the conclusion of Phase 3, no model was re-fitted or re-tuned against test outcomes.

**Decision: Persistence is retained as the approved operational model across all eight production horizons.**

Every ML challenger evaluated against persistence failed the frozen acceptance criteria on the independent test sets:
1. **At 90 days (2,160 hours telemetry):** City CatBoost achieved an MAE of 4.61 m on the temporal test set (vs. 3.68 m for persistence, a 25.3% loss in accuracy) and 9.55 m on held-out spatial stations (vs. 6.57 m for persistence, a 45.3% loss in accuracy).
2. **At 60 days (1,440 hours telemetry):** Regional HistGradientBoosting achieved an MAE of 3.14 m on the temporal test set (vs. 2.85 m for persistence, -10.1% gain) and 7.17 m on held-out spatial stations (vs. 5.17 m for persistence, -38.7% gain).
3. **At 1 month (manual network):** Seasonal baseline with persistence fallback achieved an MAE of 5.47 m on the temporal test set (vs. 4.21 m for persistence, -29.7% gain). Furthermore, the held-out spatial validation set contained only 4 observations from 1 station, failing the required minimum case threshold ($n \ge 20$, stations $\ge 3$).

Pursuant to the pre-registered decision rule in `models/phase4/frozen.json`, persistence was approved as the single robust baseline across all horizons in `models/phase4/approved.json`.

---

## 1. Frozen Evaluation Results Audit

The frozen evaluation evaluated the models on two untouched splits:
- **Temporal Test Set (`test`):** Screened Hyderabad development stations evaluated on 2026 origins (issuance slot Mondays 00:00 for extended leads; 6-hourly slots for short leads).
- **Spatial Test Set (`spatial_test`):** Distinct held-out monitoring stations reserved throughout Phases 2 and 3 to test geographic transferability across the municipal footprint.

### Summary of Final Evaluation Metrics

| Network | Horizon | Target Unit | Evaluated Candidate | Split | $N$ | Stations | Candidate MAE (m) | Persistence MAE (m) | Gain vs. Persistence | Status |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| **Manual** | 1 month | Depth mbgl | Seasonal w/ Persist | Temporal Test | 105 | 28 | 5.466 | 4.214 | -29.7% | **Rejected** |
| | 1 month | Depth mbgl | Seasonal w/ Persist | Spatial Test | 4 | 1 | 0.462 | 0.315 | -46.8% | **Insufficient ($n < 20$)** |
| **Telemetry** | 6 hours | Sensor level m | Persistence | Temporal Test | 58,765 | 53 | 0.253 | 0.253 | 0.0% | **Approved** |
| | 6 hours | Sensor level m | Persistence | Spatial Test | 3,494 | 3 | 0.691 | 0.691 | 0.0% | **Approved** |
| | 24 hours | Sensor level m | Persistence | Temporal Test | 58,630 | 53 | 0.292 | 0.292 | 0.0% | **Approved** |
| | 24 hours | Sensor level m | Spatial Test | 3,485 | 3 | 0.816 | 0.816 | 0.0% | **Approved** |
| | 7 days (168h) | Sensor level m | Persistence | Temporal Test | 2,076 | 53 | 0.702 | 0.702 | 0.0% | **Approved** |
| | 7 days (168h) | Sensor level m | Spatial Test | 114 | 3 | 1.966 | 1.966 | 0.0% | **Approved** |
| | 15 days (360h) | Sensor level m | Persistence | Temporal Test | 2,039 | 53 | 1.197 | 1.197 | 0.0% | **Approved** |
| | 15 days (360h) | Sensor level m | Spatial Test | 116 | 3 | 1.956 | 1.956 | 0.0% | **Approved** |
| | 30 days (720h) | Sensor level m | Persistence | Temporal Test | 1,937 | 53 | 1.906 | 1.906 | 0.0% | **Approved** |
| | 30 days (720h) | Sensor level m | Spatial Test | 111 | 3 | 2.994 | 2.994 | 0.0% | **Approved** |
| | 60 days (1440h) | Sensor level m | HistGradientBoosting | Temporal Test | 1,708 | 53 | 3.136 | 2.848 | -10.1% | **Rejected** |
| | 60 days (1440h) | Sensor level m | HistGradientBoosting | Spatial Test | 101 | 3 | 7.167 | 5.166 | -38.7% | **Rejected** |
| | 90 days (2160h) | Sensor level m | CatBoost | Temporal Test | 1,570 | 53 | 4.614 | 3.683 | -25.3% | **Rejected** |
| | 90 days (2160h) | Sensor level m | CatBoost | Spatial Test | 86 | 3 | 9.548 | 6.573 | -45.3% | **Rejected** |

### Why Complex ML Failed in Deployment Conditions
The empirical failure of gradient-boosted trees at 60 and 90 days confirms the scientific warnings raised in Phase 3:
- **Distribution Shift & Hydrological Lags:** Training folds spanned only one calendar year (2024–2025). The complex non-linear interactions learned by tree regressors between point-source rainfall and lagged historical levels did not generalize to 2026 hydrological conditions.
- **Station-Specific Drift:** Groundwater fluctuations in urban granitic aquifers are dominated by unmeasured localized extraction from private borewells, sewer exfiltration, and micro-recharge. Without high-density metering of extraction rates, complex models overfit to station-specific idiosyncratic noise.
- **Persistence Robustness:** Because water table levels in hard-rock aquifers evolve on time scales governed by aquifer transmissivity and storativity, the most recent un-corrupted observation remains an exceptionally strong autoregressive predictor. Persistence acts as a stable anchor that avoids catastrophic generalization errors on held-out stations.

---

## 2. Measurement Semantics & Scientific Guardrails

To prevent misleading claims to government agencies and residential communities, JalDrishti strictly enforces physical separation between the two monitoring networks:

```
+---------------------------------------------------------------------------------------------------+
|                                  JALDRISHTI DATA ARCHITECTURE                                      |
+---------------------------------------------------------------------------------------------------+
|                                                                                                   |
|  [ Manual Piezometer Network ]                          [ Automated Telemetry Network ]           |
|  - Measuring Device: Steel tape sounder                 - Measuring Device: Pressure transducer   |
|  - Unit: Metres Below Ground Level (mbgl)               - Unit: Signed Sensor Value (m)           |
|  - Vertical Reference: Ground Surface                   - Vertical Reference: UNRESOLVED DATUM    |
|  - Sampling Rate: Monthly                               - Sampling Rate: 6-hourly                 |
|  - Operational Latency: 168 hours (7 days)              - Operational Latency: 6 hours            |
|  - Semantic Meaning: Depth to Water Table               - Semantic Meaning: Relative Water Level  |
|                                                                                                   |
+---------------------------------------------------------------------------------------------------+
```

### Prohibited Claims & Scientific Integrity Rules
1. **No Conversion to Absolute Depth for Telemetry:** Telemetry sensor values are signed floating-point numbers. Many sensors report negative values (e.g., $-12.29\text{ m}$) because transducer zero-points are relative to an unconfirmed casing collar, bottom of casing, or local benchmark. They **must never be converted to positive depth below ground level** without surveyed datum sheets.
2. **No Ward-Level Spatial Interpolation:** 65 telemetry sensors across a $650\text{ km}^2$ municipal area yields an average density of less than 1 station per $10\text{ km}^2$. Granitic hard-rock aquifers have compartmentalized fracture networks; interpolating groundwater depth across administrative ward boundaries is physically unsound and could trigger unwarranted municipal panics.
3. **No Uncorroborated Aquifer Depletion Claims:** Short-term water level declines reflect seasonal drawdown or localized pumping, not necessarily regional aquifer exhaustion. The system outputs objective forecast intervals and flags rather than alarmist depletion proclamations.

---

## 3. Production Forecasting Service Architecture (`services/forecast.py`)

The forecasting engine is encapsulated in `ForecastEngine`, providing a high-performance, read-only interface designed for single-instance per worker deployment.

### Service Capabilities
- **Verified Station Registry:** Provides `list_stations(network=None)` and `get_station(key)` over 97 verified stations (65 telemetry, 32 manual) verified against the 2018 GHMC polygon, single-coordinate uniqueness, and independent district corroboration.
- **Operational Latency Buffers:** Automatically enforces realistic data availability delays (6 hours for telemetry, 168 hours for manual) using as-of timestamp joins.
- **Symmetric Conformal Uncertainty Intervals:** Returns nominal 80% and 90% confidence intervals calibrated on split-conformal non-conformity scores:
  $$\text{Interval}_{\alpha} = [\hat{y} - q_{1-\alpha}, \hat{y} + q_{1-\alpha}]$$
- **Comprehensive Reliability Limiting Engine:** Dynamically tags each forecast with structured operational flags:
  - `retrospective_availability_assumed`: Applied to all retrospective queries.
  - `location_not_survey_confirmed`: Piezometer coordinate matches reported location, but no ground survey verified.
  - `sensor_reference_unresolved`: Applied to all telemetry forecasts.
  - `missing_observations`: Sensor history has missing timestamps in the preceding 3 slots.
  - `stale_observation`: Latest available observation is older than 12 hours (telemetry) or 40 days (manual).
  - `insufficient_validation`: Forecast horizon lacks sufficient spatial validation control (applied to manual 1-month).
  - `wide_prediction_interval`: Conformal interval width exceeds user-specified tolerance.
  - `interval_unavailable`: Model lacks calibrated intervals (e.g., manual network).
  - `interval_width_tolerance_unspecified`: Caller did not provide an explicit width tolerance.

---

## 4. Multilingual Translation Service (`services/translation.py`)

To serve both state administrators and non-English-speaking local communities, JalDrishti integrates the Government of India's **BHASHINI** platform (under the Digital India BHASHINI Division / MeitY).

```
                             +----------------------------------------+
                             |           Incoming Request             |
                             +----------------------------------------+
                                                 |
                                     Is target "en" (English)?
                                        /                 \
                                    [Yes]                 [No]
                                      |                     |
                              Return Source          Is template in
                                  Text            Curated Dictionary?
                                                    /             \
                                                [Yes]             [No]
                                                  |                 |
                                            Return Direct      Check SQLite
                                             Translation       Local Cache
                                             (0ms, 100%)       /         \
                                                            [Hit]       [Miss]
                                                              |            |
                                                         Return Cache    Is Live
                                                          Translation    Enabled?
                                                                         /      \
                                                                     [No]       [Yes]
                                                                       |          |
                                                                    Fallback   Bhashini
                                                                    English    API Call
```

### Core Features & Safety Measures
1. **Four Official Languages Supported:** English (`en`), Telugu (`te`), Hindi (`hi`), and Urdu (`ur`).
2. **Dual-Tier Translation Architecture:**
   - **Tier 1 (Instant Curated Dictionary):** All groundwater domain terminology, measurement references, and reliability warning flags are mapped to professionally validated translations in Telugu, Hindi, and Urdu. Operates with 0 network latency, 0 API cost, and 100% offline reliability.
   - **Tier 2 (Bhashini Neural Machine Translation):** Handles dynamic sentence templates via the official ULCA / Dhruva inference pipeline API (`https://dhruva-api.bhashini.gov.in/services/inference/pipeline`) as well as REST/MCP translation endpoints.
3. **Observation & Placeholder Protection (`UNSAFE` Filter):**
   Machine translation models frequently hallucinate or garble numerical readings, units, or station keys. The service enforces `{named}` placeholders for all dynamic inputs (e.g., `{station_id}`, `{target_date}`, `{value}`). Templates containing unprotected numbers, percentages, or units are rejected with `use_protected_template`, preventing numeric data leakage or mistranslation.
4. **Local SQLite Caching & Free Budget Safeguards:**
   - Translations are persisted in `.runtime/translation.sqlite`.
   - Character usage is tracked in UTF-16 code units. If the configured `BHASINI_FREE_CHAR_LIMIT` (e.g., 10,000 characters) is reached, further live calls are blocked and the service safely returns English with `source="free_limit"`.
5. **Universal Error Handling & English Fallback:**
   In the event of network disruption, HTTP 5xx errors, timeouts, or missing API keys, the service never raises unhandled exceptions. It immediately falls back to English, tagging the response with `human_review_required=True` and documenting the exact fallback reason (`offline`, `provider_error`, `free_limit`).
6. **Secret Management:**
   API keys are loaded from `.env`, which is strictly protected by `.gitignore`. A clean template is provided in `.env.example`.

---

## 5. Verification & Test Suite Summary

A targeted verification suite (`scripts/phase4/test_phase4.py`) was executed to guarantee software and scientific quality:

| Test Class | Test Target | Assertions Verified | Status |
|---|---|---|---|
| `TestPhase4FrozenEvaluation` | Model Freezing & Challenger Failure | SHA-256 freeze lock verified; all 8 approved models confirmed persistence; negative gains confirmed for CatBoost, HGB, and Seasonal baselines. | **PASSED** |
| `TestForecastingService` | Station Registry & Filtering | 97 stations cataloged (65 telemetry, 32 manual); invalid network queries rejected with ValueError. | **PASSED** |
| `TestForecastingService` | Station Lookup | Station metadata retrieval verified; unknown keys raise KeyError. | **PASSED** |
| `TestForecastingService` | Telemetry Forecast (24h) | Output dictionary schema verified; intervals symmetric around predicted value; sensor reference flags attached. | **PASSED** |
| `TestForecastingService` | Telemetry Forecast (2,160h) | Long-lead interval width evaluated; tolerance breach triggers `wide_prediction_interval`. | **PASSED** |
| `TestForecastingService` | Manual Forecast (1 month) | Unit confirmed as `months`; reference confirmed as `below ground level`; `insufficient_validation` flag confirmed. | **PASSED** |
| `TestForecastingService` | Input Validation | Off-grid timestamps, historical dates predating cutoff, invalid leads, and negative tolerances properly rejected. | **PASSED** |
| `TestTranslationService` | Language Support | Validation of supported language codes (`en`, `te`, `hi`, `ur`); unsupported languages raise ValueError. | **PASSED** |
| `TestTranslationService` | English Identity | English templates bypass translation; `human_review_required=False`. | **PASSED** |
| `TestTranslationService` | Curated Dictionary | Full verification of domain terms in Telugu, Hindi, and Urdu with `source="dictionary"`. | **PASSED** |
| `TestTranslationService` | Flag Translation Helper | Verification of `translate_flag()` across all 9 reliability flags. | **PASSED** |
| `TestTranslationService` | Offline Fallback | Graceful fallback to English with `source="offline"` when unconfigured. | **PASSED** |
| `TestTranslationService` | SQLite Caching | Verified that cached entries return with `source="cache"` without network calls. | **PASSED** |
| `TestTranslationService` | Character Budget Protection | Enforces `BHASINI_FREE_CHAR_LIMIT`; triggers `source="free_limit"` on overflow. | **PASSED** |
| `TestTranslationService` | Mocked Bhashini Dhruva Pipeline | Verified correct Dhruva request payload generation and response parsing. | **PASSED** |
| `TestTranslationService` | Mocked Bhashini REST Proxy | Verified alternative REST response format parsing. | **PASSED** |
| `TestTranslationService` | Provider Error Fallback | HTTP 500 error triggers graceful English fallback (`source="provider_error"`). | **PASSED** |
| `TestTranslationService` | Safety Filter | Unprotected numeric strings rejected (`source="use_protected_template"`). | **PASSED** |

**Overall Phase 4 Test Suite Status: 20 passed in 0.87s (100% success rate).**  
*Phase 2 preprocessing tests (8 tests) and Phase 3 validation tests (3 tests) also run cleanly.*

---

## 6. Remaining Limitations & Risk Controls

1. **Short Historical Baseline in City Footprint:**  
   Screened municipal manual data only begins in August 2024 (129 validation cases across 27 stations). Manual forecasting at 2 and 3 months lead times is infeasible due to lack of distinct temporal validation origins.
2. **Sensor Vertical Reference:**  
   Telemetry sensors remain uncalibrated against surveyed Mean Sea Level (MSL) or ground level benchmarks. Forecasts must be consumed as relative trends rather than physical depths.
3. **No Gridded Precipitation:**  
   Weather features rely on a single central point observation rather than ward-level radar or rain-gauge networks.
4. **Conformal Interval Widening at Extended Leads:**  
   At 90 days, the 90% conformal interval width reaches 15.94 m due to multi-month seasonal drift. Forecasts beyond 30 days should be interpreted with caution.

---

## 7. Readiness for Phase 5 (Frontend Development)

Phase 4 is complete. The system is fully prepared for Phase 5 frontend implementation:

- **API Contracts:** `ForecastEngine` and `TranslationService` provide clean Python APIs ready to be served via FastAPI / Flask.
- **Station Coordinates:** 97 verified stations with exact WGS-84 coordinates are ready for Leaflet / MapLibre GIS mapping.
- **Multilingual Support:** Telugu, Hindi, Urdu, and English dictionary and template engines are ready for frontend localization.
- **Frontend Design Specs:** 
  - Visual Identity: Premium white and sky-blue light theme.
  - Realistic water droplet, wave, and depth cues.
  - Interactive GIS maps showing verified monitoring stations with status-coded reliability rings.
  - Bilingual / multilingual toggles for community and administrative users.
