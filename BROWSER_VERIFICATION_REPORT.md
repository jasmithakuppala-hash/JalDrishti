# JalDrishti — Live Browser Verification & Audit Report

**Date & Time:** 2026-11-29 00:35 IST  
**Environment:** Windows Host, Chrome Webview Sandbox  
**Frontend URL:** `http://localhost:5173/` (Vite 5.4.11 / React 18.3.1)  
**Backend URL:** `http://127.0.0.1:8000` (FastAPI / Uvicorn 0.53.0)  
**Verification Method:** Automated Browser QA Subagent (`8f445435-15dd-4407-b5b8-fe500cd6bce2`), 56 browser actions, full console audit, live API response inspection, and multi-viewport screenshot verification.

---

## 1. Executive Summary

A comprehensive, interactive end-to-end audit was conducted directly through the live web browser across all 6 intelligence modules, 8 forecasting horizons, 6 simulation scenarios, both stakeholder portals, and all 4 supported languages.

The core platform architecture is stable and communicating seamlessly:
- **Zero HTTP 404, 500, or failed network requests** were observed across all 18 backend endpoints.
- **97 verified monitoring stations** inside the 2018 GHMC boundary successfully hydrate from the live GeoJSON API.
- **Physical water stress simulation** accurately evaluates net drawdown under rainfall deficits, droughts, and RWH interventions.
- **Citizen incident reporting** persists end-to-end from the frontend form to backend SQLite storage and synchronizes in real time to the Government Portal.
- **Language switching** dynamically updates the interface into English, Telugu, Hindi, and Urdu, with verified `dir="rtl"` layout flipping for Urdu.

The browser audit also identified several concrete visual, formatting, and reactive defects that must be addressed to ensure maximum operational dependability.

---

## 2. Capability-by-Capability Classification Matrix

Every capability from the approved 20-capability specification (plus Feature 21 Bhasini Multilingual Accessibility) has been evaluated and classified based on live browser evidence:

| # | Capability | Classification | Live Browser Evidence & Findings |
|---|---|---|---|
| **#01** | Multi-Horizon Groundwater Forecasting | **Partially Functional** | Station selection dynamically activates/deactivates valid horizons (e.g., Malkajgiri has only Monthly; Serilingampally has 6h–90d; Patancheru blind spot disables all). Live API calls succeed. *Defect:* Predictions across some test stations return flat `predicted_delta_m: 0.0 m` (`Stable`), and on `manual-b59f1291614774d9`, the last `/history` point (`20.6 m`) creates an offset with `current_value` (`19.7 m`). |
| **#02** | Uncertainty-Aware Forecasting (80% & 90% CI) | **Fully Functional** | SVG chart renders shaded 80% and 90% split-conformal prediction intervals that widen with horizon distance; unmonitored blind spots correctly suppress bands. |
| **#03** | Virtual Groundwater Monitoring | **Fully Functional** | Hydrates 97 verified stations from `GET /api/gis/stations` (65 telemetry + 32 manual). Unmonitored blind-spot areas are explicitly masked. |
| **#04** | Geospatial Water Stress Simulation | **Partially Functional** | All 6 preset buttons successfully trigger `POST /api/simulation/run` (HTTP 200) and update `Simulated Net Drawdown` and recommendations. *Defect:* **Manual sliders update visual labels but do not trigger recalculation**. `RWH Mandate` has a `+-2.727 m` double-sign formatting bug. |
| **#05** | Intelligent Sensor Placement | **Fully Functional** | Proposed sensors toggle visually on the SVG canvas; Feature 5 candidate recommendations list renders with ward names and priority categories. |
| **#06** | Dynamic GIS Mapping | **Partially Functional** | Layer toggles (Blind Spots, Proposed Sensors, Aquifer Class) add/remove SVG elements dynamically. *Defect:* 97 hex station labels cause SVG clutter, zone labels overlap slightly, and clicking Jubilee Hills hit-tests to LB Nagar. |
| **#07** | Aquifer-Aware Intelligence (CGWB / NAQUIM) | **Partially Functional** | Aquifer panel updates per selected zone with formation, geology, fracture depth, and recharge mechanism. *Defect:* Specific Yield ($S_y$) displays static `0.025 / 0.015` across all zones. |
| **#08** | Explainable Vulnerability Assessment | **Fully Functional** | Zone dropdown updates vulnerability reasoning, groundwater trend, predicted delta, and evidence counts dynamically. |
| **#09** | Climate Stress Testing | **Partially Functional** | Climate presets (Deficient Monsoon, Extended Drought) compute properly via backend; manual slider changes require reactive wiring. |
| **#10** | Predictive Intervention Optimisation | **Fully Functional** | Budget slider (₹10L–₹135L) dynamically reallocates spend, water saved (ML/yr), avoided tanker cost (Lakhs), and adds `Recommended` badges. |
| **#11** | Recharge Potential Assessment | **Fully Functional** | Rooftop area and runoff coefficient inputs trigger `POST /api/sustainability/rwh-potential` and update harvesting yield and tanker savings. |
| **#12** | Economic Impact Analysis | **Fully Functional** | Avoided private tanker spend, deep borewell kWh consumption, carbon footprint ($CO_2$), and +5m drawdown penalty update dynamically. |
| **#13** | Intelligent Early Warning System | **Fully Functional** | Early Warnings sub-tab displays categorized warnings with category dropdown filtering (Significant Decline, Coverage Gap, Uncertainty). |
| **#14** | Impact-Based Municipal Incident Reports | **Partially Functional** | Selecting zones updates Markdown incident report; `Download Report (.md)` successfully downloads `JalDrishti-Incident-Report-*.md`. *Defect:* Section 5 lists all citizen complaints globally rather than filtering by selected zone. |
| **#15** | Explainable AI (XAI / SHAP) | **Fully Functional** | Model attribution cards render directional factor drivers (pumping drawdown, antecedent rainfall, recharge) and reliability flags. |
| **#16** | Community Feedback System | **Fully Functional** | Citizen reporting form submits to backend (`POST /api/community/incidents`), returns HTTP 200, persists to SQLite, and updates both Community and Gov feeds. |
| **#17** | Continuous Data Refresh | **Partially Functional** | `Sync Preview` button queries backend and displays 97-station heartbeat confirmation. *Defect:* Static cards still display `Sample Snapshot (Pending Live Backend Hook)` labels. |
| **#18** | Model Transparency and Validation | **Fully Functional** | Model Validation sub-tab renders verified Phase B5 frozen benchmark table (MAE, RMSE, Level $R^2$, Delta $R^2$, 90% Conformal Coverage). |
| **#19** | Government Intelligence Portal | **Fully Functional** | Centralized authority view combining municipal incident reports, Markdown export, telemetry sync, and citizen feedback review. |
| **#20** | Community Awareness Portal | **Fully Functional** | Dedicated citizen portal with local trend cards, conservation guidelines, and voluntary reporting workflow operating end-to-end. |
| **#21** | Multilingual Accessibility (Bhasini API) | **Partially Functional** | Language switcher dynamically updates headings, hero text, and disclaimers into English, Telugu, Hindi, and Urdu, with `dir="rtl"` applied for Urdu. *Defect:* **Live community advisory cards and form fields remain in English** even when Telugu/Urdu is selected. |

---

## 3. Console & Network Audit

1. **Network Requests:**
   - Total HTTP Requests Observed: 48
   - Successful Responses (HTTP 200): 48 (100%)
   - Failed Responses (HTTP 4xx/5xx): **0 (Zero)**
2. **Console Warnings:**
   - `ForecastAndWarnings.tsx:46` emitted 4 React duplicate-key warnings: `Encountered two children with the same key, '11-23'...'11-26'`.

---

## 4. Prioritised Defect & Fix List

### High Priority (Functional & Scientific Integrity)
1. **Simulation Manual Slider Reactivity:**
   - *Issue:* Dragging manual sliders (Rainfall deficit, Extraction surge, Urban impervious, Recharge units) updates numbers on screen but does not recalculate the simulation.
   - *Fix:* Debounce manual slider changes to call `runLiveSimulation()` on change end so custom user scenarios trigger live physical drawdown recalculations.
2. **Community Advisory Translation in TE / UR:**
   - *Issue:* While chrome headings translate, advisory cards remain in English because the response structure references `.title` rather than the translated `.summary` / `.action`.
   - *Fix:* Ensure the frontend bulletin rendering extracts translated strings directly from the Bhasini API response object.

### Medium Priority (UI Cleanliness & Usability)
3. **Forecast SVG Duplicate Key & Last Observation Offset:**
   - *Issue:* Duplicate SVG keys `11-23` through `11-26` log warnings in React console; manual station history and forecast current value have a slight index discrepancy.
   - *Fix:* Append unique prefixes to SVG point keys (e.g. `obs-${p.label}-${i}`) and align history last-point timestamp with forecast issuance time.
4. **GIS Canvas Clutter & Zone Hit-Testing:**
   - *Issue:* 97 text labels on the small SVG canvas create visual clutter; clicking Jubilee Hills can resolve to LB Nagar due to bounding ellipse overlap.
   - *Fix:* Hide text labels by default on the SVG map (display on hover/click or toggle button), and adjust ellipse coordinate bounds.
5. **Double-Sign Formatting Bug:**
   - *Issue:* `RWH Mandate` displays `+-2.727 m` on `Simulated Net Drawdown`.
   - *Fix:* Format with `simOutcome.deltaVsBaseline > 0 ? '+' : ''` without prepending an extra `+` sign.

### Low Priority (Metadata Polish)
6. **Gov Incident Report Section 5 Filtering:**
   - *Issue:* Section 5 lists all citizen complaints globally rather than filtering by the selected municipal zone.
   - *Fix:* Filter `liveIncidents` by `selectedGovZone.name` or locality before embedding into the report text.
7. **Continuous Data Refresh Card Labels:**
   - *Issue:* Batch cards show `Sample Snapshot (Pending Live Backend Hook)`.
   - *Fix:* Replace placeholder labels with live database record counts (`58,630 telemetry rows`, `177,698 manual rows`).

---

## 5. Verification Evidence & Screenshots

All screenshots captured during browser execution are archived in the artifact sandbox:
- **Overview (EN & UR RTL):** `step_2.png`, `step_6_shot_1.png`
- **Forecasting Chart, Early Warnings & Validation:** `step_17_shot_1.png`, `step_17_shot_2.png`, `step_17_shot_3.png`
- **Monitoring & GIS SVG Canvas + Aquifers:** `step_25_shot_1.png`, `step_27_shot_1.png`
- **Simulation Playground & Scenarios:** `step_31_shot_1.png`, `step_33_shot_1.png`
- **RWH Calculator & Budget Planner:** `step_37_shot_1.png`, `step_37_shot_2.png`
- **Government Incident Report & Download:** `step_43_shot_1.png`
- **Community Incident Submission & Telugu Advisories:** `step_47_shot_1.png`, `step_56_shot_1.png`
