# JalDrishti | Phase 5 Geospatial Intelligence & Service Architecture Report
**28 November 2026 · Hyderabad Historical Municipal Footprint · PS 1705 DataNyx UrbanTech**  
*GIS Intelligence, Spatial Estimation Audit, Intelligent Sensor Placement & Aquifer Intelligence*

---

## Executive Summary

Phase 5 delivers the geospatial intelligence, virtual monitoring spatial evaluation, sensor placement recommendation engine, hydrogeological aquifer synthesis, explainable multi-indicator vulnerability assessment, and corrected third-party translation provider for the **JalDrishti** water stress forecasting system.

All implementations strictly reuse verified Phase 1–4 artifacts (`verified_station_register.csv`, cleaned telemetry and manual time series, frozen Phase 4 forecasting contracts, and GHMC boundary GeoJSONs). No original datasets were modified, no test models were retrained, and no unsupported continuous groundwater surfaces were fabricated.

---

## 1. Correction of Translation Provider (`https://bhasini.com/api/`)

The previous Phase 4 implementation incorporated the Government of India's ULCA/Dhruva pipeline specification. In Phase 5, the service was redirected to the project's actual provider: **[https://bhasini.com/api/](https://bhasini.com/api/)** (Cloudflare Worker endpoint at `https://mcp.bhasini.com/v1/translate`).

### Provider Specification & Integration Details
- **Endpoint:** `https://mcp.bhasini.com/v1/translate` (configurable via `BHASINI_ENDPOINT`).
- **Request Format:**
  ```json
  {
    "text": "Where is the railway station?",
    "target": "hi",
    "source": "en"
  }
  ```
- **Authentication:** `Authorization: Bearer <API_KEY>` (or keyless mode supporting up to 10,000 free characters/day per IP).
- **Supported Languages:** English (`en`), Telugu (`te`), Hindi (`hi`), Urdu (`ur`).
- **Response Format:**
  ```json
  {
    "translation": "रेलवे स्टेशन कहाँ है?",
    "source": "en",
    "target": "hi",
    "characters": 29,
    "models": ["@cf/ai4bharat/indictrans2-en-indic-1B"],
    "freeCharsLeftToday": 9971
  }
  ```
- **Human Review Policy:** All non-English translations (including curated domain glossary entries) explicitly return `"human_review_required": true` rather than asserting 100% unverified accuracy.
- **Credential Protection:** `.env` and `.env.example` have been updated with the corrected endpoint while keeping user credentials protected under `.gitignore`.

---

## 2. GIS Intelligence Architecture (`services/gis.py`)

The reusable geospatial service provides structured GeoJSON layers across the 2018 GHMC municipal footprint:

### Layer Breakdown & Verification Metadata
1. **Screened Monitoring Stations Layer (`reports/phase5/stations.geojson`):**
   - **Total Screened Stations:** 97 stations (65 telemetry, 32 manual) verified inside the 2018 municipal outline with single-coordinate uniqueness and district corroboration.
   - **Telemetry Layer (65 stations):** Pressure transducers reporting signed sensor levels in metres. Carries the persistent limitation flag `sensor_reference_unresolved` because casing collar elevations and transducer zero-datums remain uncalibrated to Mean Sea Level (MSL).
   - **Manual Layer (32 stations):** Steel tape sounders reporting water table depth in metres below ground level (mbgl). Carries the limitation flag `insufficient_spatial_validation`.
   - **Observation Freshness:** Each station records its latest reading, timestamp, record count, 1-year historical trend slope ($m/\text{year}$), and freshness category (`fresh`, `stale`, `dormant`, `no_data`).
   - **Forecast Contracts:** Attached 80% and 90% conformal uncertainty interval widths from frozen Phase 4 artifacts.
2. **Administrative Boundary Layers:**
   - Municipal boundary (`ghmc-area.geojson`): 1 feature collection.
   - Zone boundaries (`ghmc-zones.geojson`): 5 administrative zones (Central, North, South, East, West).
   - Ward boundaries (`ghmc-wards.geojson`): 145 municipal wards.

---

## 3. Virtual Groundwater Monitoring & Spatial Estimation Audit

To test whether unmonitored locations can be reliably predicted using spatial interpolation, leave-one-out spatial cross-validation (LOO-CV) was conducted across historical cross-sections using **Inverse Distance Weighting (IDW, $p=2$)**, **Nearest Neighbor (NN)**, and a **Spatial Mean Baseline**.

### Empirical Spatial Validation Results

| Network | Measurement Target | Stations ($N$) | Target Mean | Target Std | Nearest Neighbor MAE (m) | IDW MAE (m) | Spatial Mean MAE (m) | Scientific Recommendation |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Manual** | Depth mbgl | 29 | 11.63 m | 13.54 m | 12.50 m | **8.41 m** | 9.94 m | **REJECTED (High error)** |
| **Telemetry** | Signed Level m | 50 | -9.90 m | 10.06 m | 8.29 m | **6.00 m** | 8.22 m | **REJECTED (Datum invalidity)** |

### Why Continuous Surface Interpolation is Scientifically Invalid
1. **Sensor Datum Heterogeneity:** Telemetry sensors report signed values relative to unconfirmed local wellheads. Interpolating between a sensor hung at $-5\text{ m}$ and one hung at $-18\text{ m}$ produces a fictional potentiometric surface that has no physical meaning.
2. **Massive Spatial Prediction Errors:** With an IDW MAE of 8.41 m on manual depth and 6.00 m on telemetry (and RMSE reaching 14.77 m and 9.24 m), spatial interpolation error exceeds temporal forecasting error by a factor of 2 to 3.
3. **Crystalline Fracture Compartmentalization:** Granitic aquifers in Hyderabad feature localized, non-continuous sub-vertical fracture networks. Water levels in hard-rock aquifers do not behave as a continuous porous unconfined aquifer.
4. **Operational Guardrail:** **Continuous groundwater raster surfaces or interpolated contour maps are withheld from publication.** The system publishes **monitoring coverage buffers and evidence gap polygons** instead (`reports/phase5/spatial_validation.json`).

---

## 4. Intelligent Sensor Placement Recommendation Engine

A multi-criteria gap analysis was conducted across all 145 GHMC wards to identify candidate monitoring areas based on physical voids rather than arbitrary weighted scoring:
- **Coverage Baseline:**
  - Wards with both telemetry and manual: **19 wards** (13.1%)
  - Wards with telemetry only: **29 wards** (20.0%)
  - Wards with manual only: **5 wards** (3.4%)
  - **Wards with ZERO monitoring stations:** **92 wards** (63.4%)
  - **Urban rain gauges inside GHMC:** **0 gauges** (100% municipal void)

### Candidate Sensor Recommendations (`reports/phase5/sensor_recommendations.geojson`)
15 prioritized candidate monitoring areas were generated across three distinct operational roles:
1. **Critical Telemetry Blindspots (6 sites):**
   - High-priority automated continuous telemetry piezometers recommended for municipal wards whose centroids are $> 3.0\text{ km}$ from the nearest telemetry sensor (e.g. peripheral wards in North, East, and South zones).
2. **Telemetry Datum Calibration Wells (5 sites):**
   - Manual tape sounding wells recommended in high-density wards with active telemetry but zero manual monitoring (e.g. Asifnagar, Khairatabad, Serilingampally). Enables physical verification of transducer zero-datums against ground surface depth.
3. **Municipal Urban Rain Gauges (4 sites):**
   - Automated Weather Stations (AWS) / rain gauges recommended for core municipal zones (Central, North, East, West) to eliminate the 0-gauge municipal rainfall blindspot and capture convective storm runoff recharge.
- **Status Distinction:** Explicitly labeled as `candidate_monitoring_area (requires field utility, access and siting survey)` to distinguish them from field-verified installation points.

### Retrospective Station Removal & Restoration Experiment
To validate the sensitivity of the coverage analysis, a retrospective removal and restoration experiment was executed:

| Phase | Active Telemetry Stations | Mean Ward-to-Sensor Distance (km) | Median Distance (km) | Max Distance (km) | Wards $\le 3\text{ km}$ | Blindspot Wards ($> 3\text{ km}$) |
|---|---:|---:|---:|---:|---:|---:|
| **1. Full Baseline** | 65 | 1.45 km | 1.34 km | 4.81 km | 95.9% | 6 wards |
| **2. Degraded (Removed 8 Spatial Stations)** | 57 | 1.52 km | 1.39 km | 4.81 km | 95.2% | 7 wards |
| **3. Restored Network** | 65 | 1.45 km | 1.34 km | 4.81 km | 95.9% | 6 wards |
| **4. Augmented (Added 6 Candidate Sites)** | 71 | **1.28 km** | **1.19 km** | **3.00 km** | **100.0%** | **0 wards** |

*Findings:* Augmenting the network with the top 6 candidate telemetry sites completely eliminates critical blindspots ($> 3\text{ km}$) across the municipal area and reduces mean distance to 1.28 km (`reports/phase5/removal_restoration_experiment.json`).

---

## 5. Aquifer Intelligence & Hydrogeological Synthesis

Hydrogeological characteristics were compiled directly from published Central Ground Water Board (CGWB) and State Ground Water Department (SGWD) reports without fabricating localized well attributes (`reports/phase5/aquifer_intelligence.json`):

1. **Hyderabad District Assessment (June 2022):**
   - Lithology: Archaean Pink and Grey Granites / Gneisses (Peninsular Gneissic Complex).
   - Weathered mantle: 5–25 m depth; deeper fracture systems extend to 200 m with sub-vertical and horizontal sheet jointing.
   - Transmissivity ($T$): 0.48 to 202 $\text{m}^2/\text{day}$.
   - Urban Recharge Dynamic: Major recharge contributions originate from drinking water pipeline transmission losses, sewage network exfiltration, and urban drainage runoff rather than pure meteoric rainfall.
   - Extraction Status: 8 of 16 mandals categorized as Overexploited (Asifnagar, Bahadurpura, Bandlaguda, Charminar, Khairatabad, Musheerabad, Saidabad, Nampally). [PDF pp. 48–49, 52](17001330861309419758file.pdf#page=48).
2. **Medchal–Malkajgiri District Assessment (March 2022):**
   - Shallow unconfined zone to ~30 m; transmissivity 0.09–93 $\text{m}^2/\text{day}$; deeper fractures 11–196 m. Critical mandals: Bachpalle, Balanagar, Kukatpally, Quthbullapur. [PDF p. 44](1700134996769730988file.pdf#page=44).
3. **Rangareddy District Assessment (March 2022):**
   - Granites capped by Deccan Trap Basalts in western areas (Chevella/Shakarapalle); Serilingampally mandal reached 101% extraction (Overexploited). [PDF pp. 34–35](rangareddy_naquim_final.pdf#page=34).
4. **NAQUIM 2.0 (2025):**
   - 67% of surveyed peri-urban area exhibits weathered mantle of 10–20 m; fracture yield $<1$ to $6\text{ L/s}$. [PDF p. 15](1772444931125638582file.pdf#page=15).
5. **Recharge Directives:** Rooftop rainwater harvesting with dual-stage filtration shafts in granite; de-silting and catchment protection for traditional Musi cascade tanks (Mir Alam Tank, Hussain Sagar, Durgam Cheruvu).

---

## 6. Explainable Vulnerability Assessment (`reports/phase5/vulnerability_indicators.json`)

To prevent unsupported administrative ward classifications, the vulnerability assessment is delivered as an explainable multi-indicator evidence table across all 145 wards:
- **Confirmed Evidence:** Active station counts (telemetry vs manual), latest observation timestamp, data freshness status, and historical manual trend slope ($m/\text{year}$).
- **Modeled Estimates:** Persistence forecast availability and conformal prediction interval widths (80% and 90%). Continuous spatial interpolation is explicitly marked as `unsupported`.
- **Unavailable Evidence:** Absence of local in-ward rain gauges, unresolved telemetry datums, and unmetered private extraction rates.
- **Monitoring Gap Classification:** Categorized as `CRITICAL_BLINDSPOT` ($> 3\text{ km}$), `PERIPHERAL_GAP` ($1.5–3\text{ km}$), or `MONITORED_PROXIMITY` ($\le 1.5\text{ km}$).

---

## 7. Deliverables & Test Verification

All Phase 5 services and artifacts are saved under [`reports/phase5/`](file:///c:/Users/rithv/OneDrive/Documents/Desktop/JalDrishti/reports/phase5/):
- `stations.geojson`: 97 screened stations with verification, latest observation, and forecast metadata.
- `coverage_gaps.geojson`: 145 wards with proximity and gap classifications.
- `coverage_summary.json`: High-level monitoring gap statistics.
- `sensor_recommendations.geojson`: 15 prioritized candidate monitoring areas.
- `spatial_validation.json`: IDW and NN LOO-CV metrics with scientific interpolation verdict.
- `aquifer_intelligence.json`: Source-linked CGWB hydrogeological data.
- `vulnerability_indicators.json`: Explainable multi-indicator matrix for all 145 wards.
- `removal_restoration_experiment.json`: Retrospective degradation and restoration trial.

### Automated Test Coverage
- **Phase 5 Test Suite ([`scripts/phase5/test_phase5.py`](file:///c:/Users/rithv/OneDrive/Documents/Desktop/JalDrishti/scripts/phase5/test_phase5.py)):** 10 automated test classes covering provider correction, layer schemas, LOO-CV spatial validation, sensor recommendations, removal experiments, and aquifer intelligence. **10/10 passed.**
- **Phase 4 Test Suite ([`scripts/phase4/test_phase4.py`](file:///c:/Users/rithv/OneDrive/Documents/Desktop/JalDrishti/scripts/phase4/test_phase4.py)):** 20 unit tests verifying frozen model approvals, interval calculations, and Bhasini translation. **20/20 passed.**

---

## 8. Remaining Limitations & Readiness for Phase 6 / Frontend

1. **Uncalibrated Telemetry Datum:** Transducer elevations must remain signed relative values until physical wellhead surveys are performed.
2. **Municipal Precipitation Void:** With 0 rain gauges inside GHMC, urban runoff cannot be modeled at ward resolution.
3. **Spatial Continuity Infeasibility:** Potentiometric surface interpolation is mathematically and physically unviable in this aquifer setting.

**Readiness:** The backend and geospatial layers are fully verified and GIS-ready. All outputs conform to standard GeoJSON schemas ready for seamless integration into MapLibre GL, Leaflet, or FastAPI backends in the future frontend implementation.
