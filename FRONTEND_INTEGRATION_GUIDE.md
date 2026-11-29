# JalDrishti — Frontend Integration Guide

**Target Audience:** Teammate / Frontend Developer integrating the standalone UI.  
**Backend URL:** `http://127.0.0.1:8000` (Local)  
**CORS Status:** Enabled for all local origins (`*`).

---

## 1. Quick Start

### 1.1 Running the Backend
From the root directory of the repository:
```bash
# Using the pre-configured virtual environment:
.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Verify backend health by navigating to:
- `http://127.0.0.1:8000/api/health`
- `http://127.0.0.1:8000/docs` (Interactive Swagger UI)

---

## 2. Environment Configuration Template

In your frontend root directory (e.g. Next.js, Vite, or React), create `.env.local` or `.env`:

```env
# JalDrishti Backend API Base URL
VITE_API_BASE_URL=http://127.0.0.1:8000/api
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000/api

# Mapbox / MapLibre token (if applicable for GIS tiles)
VITE_MAP_CENTER_LAT=17.3850
VITE_MAP_CENTER_LON=78.4867
VITE_MAP_DEFAULT_ZOOM=11

# Supported Languages
VITE_DEFAULT_LANGUAGE=en
```

---

## 3. UI Component Mapping to API Endpoints

### 3.1 Interactive GIS Map & Screened Stations
- **API Endpoint:** `GET /api/gis/stations`
- **Frontend Usage:** Load the returned GeoJSON into MapLibre GL, Leaflet, or Mapbox GL.
  - Circle color coding:
    - `properties.network == "telemetry"`: Blue marker (Real-time DWLR).
    - `properties.network == "manual"`: Orange marker (CGWB/SGWD seasonal sounding).
  - Popup properties: `name`, `network`, `latest_observation.value`, `latest_observation.freshness_status`.

### 3.2 Forecasting & Uncertainty Charts
- **API Endpoint:** `GET /api/forecasts/{station_key}?horizon={horizon}`
- **Frontend Usage:** 
  - Horizon selector pills: `6h`, `24h`, `7d`, `15d`, `30d`, `60d`, `90d`, `1m`.
  - Charting: Display `current_value` and `predicted_level_m` with shaded confidence area between `uncertainty.interval_lower` and `uncertainty.interval_upper`.
  - Direction Badge: Display `directional_classification.predicted_class` ("Increasing", "Stable", "Decreasing" / "Deepening").
  - Warning Banner: If `significant_change_detection.event_detected == true`, display warning chip with `advisory.message`.

### 3.3 Historical Observation Trendline
- **API Endpoint:** `GET /api/forecasts/history/{station_key}?limit=100`
- **Frontend Usage:** Render an interactive line chart of historical groundwater depth/pressure measurements.

### 3.4 Flagship Simulation Playground
- **Predefined Scenarios:** `GET /api/simulation/predefined-scenarios`
- **Execution Endpoint:** `POST /api/simulation/run`
- **Frontend Usage:**
  - Slider controls for:
    - Rainfall Deficit percentage (0% – 50%)
    - Tanker extraction surge percentage (0% – 50%)
    - Impervious surface increase (0% – 50%)
    - Rooftop RWH adoption (0% – 80%)
  - Compare Baseline vs. Scenario delta cards (`hydrological_summary.average_net_drawdown_m`).
  - Render station impact markers with red/amber/green stress severity.
  - Display actionable recommendations and hydrogeological evidence limitations.

### 3.5 Sustainability & Economics Calculator
- **RWH Potential:** `POST /api/sustainability/rwh-potential`
  - Input: Rooftop area ($m^2$).
  - Output: Annual harvesting yield, 5,000L tankers saved, financial savings in INR.
- **Pumping Carbon & Energy:** `POST /api/sustainability/pumping-energy`
  - Input: Daily extraction ($kL$), water table depth ($m$).
  - Output: Annual $kWh$ consumption, electricity bill in INR, $CO_2$ footprint.
- **Colony Water Sustainability Index:** `POST /api/sustainability/colony-index`
  - Input: Society population, borewell count, average depth.
  - Output: Score (0–100) and alert badge (GREEN, YELLOW, RED).

### 3.6 Multilingual Community Bulletins & Incident Reporting
- **Advisory Bulletins:** `GET /api/community/advisories?lang={lang}`
  - Languages: `en` (English), `te` (Telugu), `hi` (Hindi), `ur` (Urdu).
- **Incident Submission:** `POST /api/community/incidents`
  - Report types: `BOREWELL_DRYOUT`, `TANKER_EXPLOITATION`, `CONTAMINATION`, `ILLEGAL_DRILLING`.
- **Incident Feed:** `GET /api/community/incidents`

---

## 4. Key Terminology & Compliance Safeguards

1. **Telemetry Terminology:** For telemetry sensors, labels must strictly use **"Increasing Measurement"** or **"Decreasing Measurement"**. Never display "Water Table Rises/Falls" for telemetry until geodetic datum is surveyed.
2. **Advisory Suppression:** For `60d` and `90d` horizons, if `advisory.status == "SUPPRESSED"`, do not display automated crisis alarms; show numerical ranges only.
3. **Replaceable ML Backend:** The API response schemas are frozen and decoupled from model internals. Future ML upgrades will not alter these JSON schemas.
