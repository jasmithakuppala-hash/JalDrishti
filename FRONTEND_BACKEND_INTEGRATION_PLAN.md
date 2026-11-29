# JalDrishti — Frontend-Backend Integration Plan

**Inspection Date:** 2026-11-29  
**Frontend Location:** `c:\Users\rithv\OneDrive\Documents\Desktop\JalDrishti\FRONTEND\datanyx`  
**Backend Host:** `http://127.0.0.1:8000` (FastAPI)  
**Status:** Inspection complete. Production build verified. Ready for feature-wise integration upon approval.

---

## 1. Frontend Inspection & Build Status

### 1.1 Architecture & Stack
- **Framework:** React 18.3.1 + TypeScript 5.6.3 + Vite 5.4.11
- **Styling:** Tailwind CSS 3.4.15 + PostCSS + Autoprefixer
- **Icons:** `lucide-react` 0.460.0
- **View Navigation:** Single-Page State Router in `App.tsx` via `activeView` state:
  1. `overview`: Comprehensive hero, key performance metrics, and navigation matrix.
  2. `forecasting`: Multi-horizon forecasts, 80%/90% confidence bands, change detection warnings, model validation metrics.
  3. `monitoring`: Screened stations, coverage gap analysis, blind spots, CGWB/NAQUIM aquifers, candidate sensor placements.
  4. `simulation`: Geospatial water stress simulator with interactive climate sliders and preset scenarios.
  5. `interventions`: RWH potential calculator, pumping energy & carbon loss, economic tanker savings.
  6. `gov-portal`: Municipal decision support, ward incident exports, dataset refresh log.
  7. `community-portal`: Crowdsourced incident submission, advisory bulletins, community action guidelines.
  8. `features`: Full 20-capability tracking roadmap (Features 1–21).

### 1.2 Verification & Build Status
- **Node & NPM:** Node v26.5.0, NPM 11.17.0.
- **Dependencies:** Already installed in `FRONTEND/datanyx/node_modules`. Zero missing packages.
- **Production Build:** `npm run build` (`tsc && vite build`) executed successfully:
  ```
  ✓ built in 4.02s
  dist/index.html                   0.51 kB
  dist/assets/index-e44bGWsa.css   22.89 kB
  dist/assets/index-BeAl-4SD.js   254.29 kB
  ```
- **UI Integrity:** Clean dark-mode hydro-informatics styling, smooth layout transitions, responsive flex/grid layouts. All visual identities and styling will be 100% preserved.

---

## 2. Existing Backend Readiness

The FastAPI backend in `main.py` is fully implemented and tested (10/10 automated tests passing). It exposes 18 documented REST endpoints ready for direct frontend consumption:

1. **System Health & Metadata:** `GET /api/health`
2. **Forecasting Engine:** `GET /api/forecasts/{station_key}`, `GET /api/forecasts/history/{station_key}`
3. **Virtual Monitoring & GIS:** `GET /api/gis/stations`, `GET /api/gis/coverage-gaps`, `GET /api/gis/spatial-interpolation`
4. **Water Stress Simulation:** `GET /api/simulation/predefined-scenarios`, `POST /api/simulation/run`
5. **Vulnerability & Sensors:** `GET /api/vulnerability/indicators`, `GET /api/vulnerability/aquifers`, `GET /api/vulnerability/sensor-recommendations`, `GET /api/vulnerability/removal-restoration-experiment`
6. **Sustainability & Economics:** `POST /api/sustainability/rwh-potential`, `POST /api/sustainability/pumping-energy`, `POST /api/sustainability/colony-index`
7. **Community & Translation:** `POST /api/community/incidents`, `GET /api/community/incidents`, `GET /api/community/advisories`, `GET /api/translation/translate`

---

## 3. Comprehensive 20-Capability Implementation Matrix

| # | JalDrishti Approved Capability | Intelligence Module | Existing Frontend Component | Existing Backend Endpoint | Integration Status | Required Actions |
|---|---|---|---|---|---|---|
| **1** | Multi-Horizon Groundwater Forecasting | Module 1: Forecasting | `ForecastAndWarnings.tsx` | `GET /api/forecasts/{key}?horizon={h}` | Ready to Wire | Replace hardcoded `STATIONS` horizons with dynamic API calls across all 8 horizons (6h, 24h, 7d, 15d, 30d, 60d, 90d, 1m). |
| **2** | Uncertainty-Aware Forecasting (80% & 90% CI) | Module 1: Forecasting | `ForecastAndWarnings.tsx` (SVG CI envelope) | `GET /api/forecasts/{key}` (`uncertainty` block) | Ready to Wire | Bind conformal upper/lower bounds directly to SVG `<path>` polygon. |
| **3** | Virtual Groundwater Monitoring | Module 2: Monitoring | `VirtualMonitoringAndGIS.tsx` | `GET /api/gis/stations` | Ready to Wire | Populate station selector and map markers from verified GeoJSON (97 stations). |
| **4** | Geospatial Water Stress Simulation | Module 3: Simulation | `SimulationAndInterventions.tsx` | `POST /api/simulation/run` | Ready to Wire | Connect preset scenario buttons and slider triggers to backend physical simulator ($Delta_h$). |
| **5** | Intelligent Sensor Placement | Module 4: Vulnerability | `VirtualMonitoringAndGIS.tsx` | `GET /api/vulnerability/sensor-recommendations` | Ready to Wire | Replace mock `CANDIDATE_SENSORS` with real multi-criteria recommendations. |
| **6** | Dynamic GIS Mapping | Module 2: Monitoring | `VirtualMonitoringAndGIS.tsx` | `GET /api/gis/stations`, `GET /api/gis/coverage-gaps` | Ready to Wire | Bind municipal ward boundary gaps and station coordinates. |
| **7** | Aquifer-Aware Intelligence (CGWB / NAQUIM) | Module 4: Vulnerability | `VirtualMonitoringAndGIS.tsx` (Aquifer cards) | `GET /api/vulnerability/aquifers` | Ready to Wire | Feed real specific yields, transmissivity, and weathered depths. |
| **8** | Explainable Vulnerability Assessment | Module 4: Vulnerability | `VirtualMonitoringAndGIS.tsx` | `GET /api/vulnerability/indicators` | Ready to Wire | Replace static zone scores with calculated multi-criteria vulnerability index. |
| **9** | Climate Stress Testing | Module 3: Simulation | `SimulationAndInterventions.tsx` (Drought presets) | `POST /api/simulation/run` (`rainfall_deficit`, `drought`) | Ready to Wire | Connect rainfall deficit and tanker surge sliders to physical simulation. |
| **10** | Predictive Intervention Optimisation | Module 5: Sustainability | `SimulationAndInterventions.tsx` | `POST /api/sustainability/colony-index` | Ready to Wire | Connect colony population/depth form to sustainability scoring engine. |
| **11** | Recharge Potential Assessment | Module 5: Sustainability | `SimulationAndInterventions.tsx` (RWH card) | `POST /api/sustainability/rwh-potential` | Ready to Wire | Bind rooftop area and runoff inputs to live RWH yield calculator. |
| **12** | Economic Impact Analysis | Module 5: Sustainability | `SimulationAndInterventions.tsx` (Rupee savings) | `POST /api/sustainability/rwh-potential`, `POST /api/sustainability/pumping-energy` | Ready to Wire | Display avoided tanker costs (INR) and borewell pumping electricity bills. |
| **13** | Intelligent Early Warning System | Module 1: Forecasting | `ForecastAndWarnings.tsx` (Warning cards) | `GET /api/forecasts/{key}` (`advisory`, `change_detection`) | Ready to Wire | Feed real cost-sensitive alerts; suppress 60d/90d spatial advisories. |
| **14** | Impact-Based Municipal Incident Reports | Module 6: Community | `PortalsAndRoadmap.tsx` (Gov portal) | `GET /api/community/incidents` | Ready to Wire | Populate live table of citizen-submitted and verified incidents. |
| **15** | Explainable AI (XAI / Reliability Flags) | Module 1: Forecasting | `ForecastAndWarnings.tsx` (Model card) | `GET /api/forecasts/{key}` (`reliability_flags`, `model_metadata`) | Ready to Wire | Render frozen architecture metadata and reliability flags dynamically. |
| **16** | Community Feedback System | Module 6: Community | `PortalsAndRoadmap.tsx` (Community portal) | `POST /api/community/incidents` | Ready to Wire | Connect incident reporting form (`report_id`, `locality`, `issueType`, `note`). |
| **17** | Continuous Data Refresh | Module 2: Monitoring | `PortalsAndRoadmap.tsx` (Audit log) | `GET /api/health` | Ready to Wire | Connect real dataset timestamp and freshness log. |
| **18** | Model Transparency & Validation | Module 1: Forecasting | `ForecastAndWarnings.tsx` (SubTab: validation) | `GET /api/gis/spatial-interpolation` | Ready to Wire | Display verified phase metrics and spatial CV error tables. |
| **19** | Government Intelligence Portal | Module 6: Community | `PortalsAndRoadmap.tsx` (`mode='gov-portal'`) | `GET /api/gis/coverage-gaps`, `GET /api/community/incidents` | Ready to Wire | Integrate municipal ward download and telemetry health dashboard. |
| **20** | Community Awareness Portal | Module 6: Community | `PortalsAndRoadmap.tsx` (`mode='community-portal'`) | `GET /api/community/advisories` | Ready to Wire | Display community water advisories and conservation guidelines. |
| **21** | Multilingual Accessibility (Bhasini API) | Cross-Cutting | `Navbar.tsx`, `HeroSection.tsx` (EN, TE, HI, UR) | `GET /api/translation/translate`, `GET /api/community/advisories?lang={code}` | Ready to Wire | Hook language toggle to live translated advisories and dictionary terms. |

---

## 4. Frontend-to-Backend API Client Architecture

To cleanly integrate without cluttering components or hardcoding URLs:
1. Create `FRONTEND/datanyx/src/services/api.ts`:
   - Configures base URL from `import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000/api'`.
   - Strongly-typed API client wrappers for all 18 endpoints using native `fetch`.
   - Built-in graceful fallbacks to `jaldrishtiData.ts` if the backend server is offline during development.
2. Preserves every component's layout, animations, icons, and styling.
3. Completely isolates environment variables; no private keys or host secrets are exposed in the client.

---

## 5. Potential Blockers & Mitigations

1. **CORS:**
   - *Status:* Already configured on FastAPI backend (`CORSMiddleware` with `allow_origins=["*"]`). Zero blocking.
2. **Missing GeoJSON Coordinates in Synthetic UI Map:**
   - *Issue:* The teammate's UI renders stations and zones using custom SVG coordinates and responsive containers.
   - *Mitigation:* We map the real lat/lons ($17.3^\circ - 17.6^\circ\text{ N}, 78.2^\circ - 78.6^\circ\text{ E}$) to the SVG viewBox coordinates, or keep real station attributes inside the existing cards so the visual styling remains pixel-perfect.
3. **Telemetry Terminology Compliance:**
   - *Safeguard:* Enforce "Increasing / Decreasing Measurement" in telemetry badges to maintain compliance with frozen vertical datum guidelines.

---

## 6. Recommended Feature-Wise Implementation Order

```mermaid
flowchart TD
    A["Step 1: API Client Setup (api.ts & env config)"] --> B["Step 2: Virtual Monitoring & GIS Data Binding"]
    B --> C["Step 3: Multi-Horizon Forecasting & Conformal Bands"]
    C --> D["Step 4: Geospatial Water Stress Simulation Engine"]
    D --> E["Step 5: Sustainability & Economic Calculators"]
    E --> F["Step 6: Community Incidents & Multilingual Advisories"]
    F --> G["Step 7: Government Portal & End-to-End UI Verification"]
```

### Estimated Implementation Breakdown:
- **Phase 1: API Client Foundation (`api.ts` & Station Hydration):** ~15 mins
- **Phase 2: Forecasting & Uncertainty Chart Connection:** ~20 mins
- **Phase 3: Flagship Simulation & Climate Stress Connection:** ~20 mins
- **Phase 4: Sustainability, Economics & Community Portals:** ~20 mins
- **Phase 5: End-to-End System Testing & Production Verification:** ~15 mins
- **Total Estimated Effort:** ~1.5 hours to full platform completion.

---

## 7. Immediate Next Step

Please review and confirm your approval of this integration plan. Upon your sign-off, we will proceed immediately with **Step 1 (API Client Setup)** and feature-by-feature wiring.
