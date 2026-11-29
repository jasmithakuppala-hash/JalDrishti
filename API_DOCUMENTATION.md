# JalDrishti — Complete REST API Documentation

**Version:** 1.0.0  
**Backend Runtime:** FastAPI (Python 3.13)  
**Host Default:** `http://127.0.0.1:8000`  
**Interactive Docs:**  
- Swagger UI: `http://127.0.0.1:8000/docs`  
- ReDoc: `http://127.0.0.1:8000/redoc`

---

## 1. Overview & Architecture

The JalDrishti API serves as the centralized backend intelligence engine powering two primary stakeholder portals for Hyderabad (DataNyx UrbanTech, Problem Statement 1705):
1. **Government Authorities Portal** (HMWSSB, CGWB, SGWD, GHMC)
2. **Residential Communities / RWAs Portal** (Gated societies, citizen incident reporting)

The backend encapsulates six core intelligence modules:
1. **Groundwater Forecasting Intelligence:** 8 horizons (6h, 24h, 7d, 15d, 30d, 60d, 90d, 1m manual), split-conformal uncertainty bands (90% target coverage), 3-class directional classification, and cost-sensitive significant-change detection.
2. **Virtual Groundwater Monitoring:** GeoJSON FeatureCollection of 97 screened monitoring stations, municipal ward coverage gap analysis, and spatial interpolation cross-validation.
3. **Geospatial Water Stress Simulation (Flagship):** Physical water-table fluctuation simulations under rainfall deficits, prolonged droughts, extraction surges, urbanisation, rainwater harvesting mandates, and sensor network perturbations.
4. **Vulnerability & Early Warning Intelligence:** CGWB aquifer properties (specific yield, transmissivity, weathered zone thickness), mandal-level vulnerability index, and multi-criteria sensor placement recommendations.
5. **Water Sustainability & Economics:** Rooftop rainwater harvesting (RWH) potential, tanker trips and financial cost savings, deep borewell pumping energy (head loss penalty & kWh), and colony sustainability scores.
6. **Community Awareness & Engagement:** Crowdsourced incident reporting (borewell dry-outs, contamination, tanker price gouging), translated multi-lingual advisories (English, Telugu, Hindi, Urdu via Bhasini API).

---

## 2. API Endpoints Reference

### 0. System Health & Metadata
#### `GET /api/health`
Checks backend service availability, frozen model checkpoint, and station counts.

**Response (200 OK):**
```json
{
  "status": "HEALTHY",
  "service": "JalDrishti Urban Groundwater Intelligence",
  "version": "1.0.0",
  "frozen_ml_version": "Phase B5 Checkpoint",
  "verified_stations_count": 97,
  "supported_horizons": ["6h", "24h", "7d", "15d", "30d", "60d", "90d", "1m"],
  "supported_languages": ["en", "te", "hi", "ur"],
  "portals": [
    "Government Authorities (HMWSSB/CGWB)",
    "Residential Communities / RWAs"
  ]
}
```

---

### 1. Groundwater Forecasting Intelligence

#### `GET /api/forecasts/{station_key}`
Generates a multi-engine prediction for a specific verified monitoring station.

**Parameters:**
- `station_key` (path, string): Unique station key (e.g., `telemetry-51c22428bbb7a931` or `manual-86d7bb0cc1950f02`).
- `horizon` (query, string, default `"24h"`): Forecast horizon (`6h`, `24h`, `7d`, `15d`, `30d`, `60d`, `90d`, `1m`).
- `origin` (query, string, optional): ISO timestamp for historical evaluation.

**Response (200 OK):**
```json
{
  "station_key": "telemetry-51c22428bbb7a931",
  "station_name": "telemetry-51c22428bbb7a931",
  "network": "telemetry",
  "latitude": 17.432,
  "longitude": 78.388,
  "horizon": "24h",
  "origin_timestamp": "2026-03-01T00:00:00",
  "target_timestamp": "2026-03-02T00:00:00",
  "current_value": -12.45,
  "predicted_delta_m": 0.0,
  "predicted_level_m": -12.45,
  "units": "meters (relative to sensor datum)",
  "label_terminology": "Stable Measurement",
  "uncertainty": {
    "confidence_level": 0.90,
    "interval_lower": -12.942,
    "interval_upper": -11.958,
    "interval_width": 0.984,
    "calibration_method": "Split Conformal Score (Phase B5)"
  },
  "directional_classification": {
    "predicted_class": "Stable",
    "probabilities": {
      "Decreasing": 0.15,
      "Stable": 0.70,
      "Increasing": 0.10
    },
    "threshold_m": 0.05
  },
  "significant_change_detection": {
    "event_detected": false,
    "event_probability": 0.269,
    "delta_magnitude_m": 0.0,
    "event_threshold_tau_m": 0.25
  },
  "advisory": {
    "status": "ACTIVE",
    "message": "Aquifer trend within normal operating threshold (< 0.25 m change).",
    "alert_level": "INFO"
  },
  "reliability_flags": [
    "retrospective_availability_assumed",
    "location_not_survey_confirmed",
    "sensor_reference_unresolved"
  ],
  "model_metadata": {
    "engine_version": "Phase B5 Frozen Checkpoint",
    "numerical_algorithm": "LightGBM Delta Regressor",
    "conformal_coverage_target": 0.90,
    "is_spatial_advisory_enabled": true
  }
}
```

#### `GET /api/forecasts/history/{station_key}`
Fetches verified historical observations for time-series charts.

**Parameters:**
- `station_key` (path, string)
- `limit` (query, integer, default `100`)

---

### 2. Virtual Groundwater Monitoring & GIS

#### `GET /api/gis/stations`
GeoJSON FeatureCollection containing all 97 verified monitoring stations inside the 2018 GHMC boundary.

**Parameters:**
- `network` (query, optional): `"telemetry"` or `"manual"`

#### `GET /api/gis/coverage-gaps`
Identifies unmonitored municipal wards and spatial observation voids.

**Parameters:**
- `buffer_km` (query, float, default `2.0`)

#### `GET /api/gis/spatial-interpolation`
Returns cross-validation errors for IDW, Nearest Neighbor, and Spatial Mean baseline across cross-sections.

---

### 3. Geospatial Water Stress Simulation (Flagship)

#### `GET /api/simulation/predefined-scenarios`
Lists standard climate and policy stress scenarios.

#### `POST /api/simulation/run`
Executes physical water-table fluctuation simulations ($Delta_h = (R_{net} - Q_{draft}) / S_y$).

**Request Body:**
```json
{
  "scenario_id": "sim_monsoon_30",
  "scenario_type": "rainfall_deficit",
  "name": "30% Monsoon Deficit",
  "description": "Prolonged rainfall deficit in western IT corridor",
  "duration_months": 6,
  "parameters": {
    "deficit_pct": 30.0
  }
}
```

**Response (200 OK):**
```json
{
  "scenario_id": "sim_monsoon_30",
  "scenario_type": "rainfall_deficit",
  "name": "30% Monsoon Deficit",
  "duration_months": 6,
  "explanation": "Monsoon rainfall reduced by 30.0%, reducing natural infiltration across hard-rock recharge zones.",
  "hydrological_summary": {
    "baseline_rainfall_mm": 410.0,
    "scenario_rainfall_mm": 287.0,
    "baseline_recharge_mm": 24.6,
    "scenario_recharge_mm": 17.2,
    "baseline_draft_mm": 84.0,
    "scenario_draft_mm": 84.0,
    "average_net_drawdown_m": 0.296,
    "peak_localized_drawdown_m": 0.296
  },
  "sensor_network_state": {
    "active_stations_count": 97,
    "removed_stations": [],
    "added_stations": []
  },
  "station_impacts_count": 97,
  "station_impacts": [ ... ],
  "recommendations": [ ... ],
  "evidence_limitations": [ ... ]
}
```

---

### 4. Vulnerability & Early Warning Intelligence

#### `GET /api/vulnerability/indicators`
Returns multi-criteria groundwater vulnerability scores per mandal/station.

#### `GET /api/vulnerability/aquifers`
Returns CGWB aquifer parameters: specific yield ($S_y$), transmissivity ($T$), and weathered zone thickness.

#### `GET /api/vulnerability/sensor-recommendations`
Returns GeoJSON FeatureCollection of recommended locations for new DWLR telemetry, manual calibration wells, and urban rain gauges.

#### `GET /api/vulnerability/removal-restoration-experiment`
Evaluates observational degradation under sensor network failure scenarios.

---

### 5. Water Sustainability & Economics

#### `POST /api/sustainability/rwh-potential`
Calculates rooftop rainwater harvesting yield, tanker savings, and injection pit sizing.

**Request Body:**
```json
{
  "rooftop_area_sqm": 350.0,
  "runoff_coefficient": 0.85,
  "annual_rainfall_mm": 820.0
}
```

#### `POST /api/sustainability/pumping-energy`
Calculates deep borewell electricity consumption and carbon emissions.

**Request Body:**
```json
{
  "daily_extraction_kl": 25.0,
  "water_table_depth_mbgl": 18.5,
  "pump_efficiency": 0.65
}
```

#### `POST /api/sustainability/colony-index`
Calculates community water sustainability index (0–100) and alert status (GREEN, YELLOW, RED).

**Request Body:**
```json
{
  "community_population": 450,
  "borewell_count": 3,
  "avg_depth_mbgl": 16.0,
  "has_rwh": true
}
```

---

### 6. Community Awareness & Engagement

#### `POST /api/community/incidents`
Submits a crowdsourced incident report.

**Request Body:**
```json
{
  "report_id": "INC_2026_042",
  "reporter_type": "RWA_MEMBER",
  "locality": "Madhapur",
  "incident_type": "BOREWELL_DRYOUT",
  "description": "Primary borewell pump sucking air after 15 minutes of operation.",
  "latitude": 17.4485,
  "longitude": 78.3908
}
```

#### `GET /api/community/incidents`
Lists recent citizen reports.

#### `GET /api/community/advisories`
Fetches community advisories translated into `en`, `te`, `hi`, or `ur`.

#### `GET /api/translation/translate`
Direct translation lookup via Bhasini API with deterministic fallback dictionary.
