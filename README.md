# JalDrishti — AI-Powered Hydrological Forecasting & Integrated Groundwater Intelligence Platform

> **Stable Checkpoint:** `v1.0-phase-b6-checkpoint`  
> **Phase:** B6 Adaptive Numerical Forecasting, Geospatial Stress Simulation & Sustainability Intelligence  
> **Target Region:** Hyderabad & Greater Hyderabad Municipal Corporation (GHMC), Telangana, India  

---

## 1. Executive Summary

**JalDrishti** is an enterprise-grade hydrological intelligence and predictive groundwater management platform designed for the Hyderabad metropolitan area and Telangana state. Integrating telemetry data from 97 monitoring stations (both automated 6-hourly IoT piezometers and historical manual monthly observation wells), JalDrishti delivers:

1. **Multi-Horizon Numerical Forecasting (Phase B6):** Genuine, scientifically validated groundwater level and change forecasts across 8 operational horizons (`6h`, `24h`, `7d`, `15d`, `30d`, `60d`, `90d`, and manual monthly) with split-conformal prediction intervals (80% and 90% empirical coverage).
2. **Dual-Classifier Reliability System:** Directional change classifiers (rising, stable, falling) and significant-change detectors (±0.5m threshold) paired with gradient boosted and robust regression models.
3. **Geospatial Water Stress & Vulnerability Simulation:** Physical Water-Table Fluctuation (WTF) simulation engine driven by hydrogeological specific yields ($S_y = 0.015 - 0.035$ for granitic and basaltic hard-rock aquifers), rainfall deficiency perturbations, and rooftop rainwater harvesting (RWH) recharge curves with 90% filter efficiency.
4. **Water Sustainability & Economic Impact Intelligence:** Physics-grounded hydraulic pumping energy calculations ($P_{hyd} = \rho g Q h$), avoided tanker water expenditure at local market rates, avoided carbon emissions (CEA Grid Standard $0.716\text{ kg CO}_2/\text{kWh}$), and unweighted individual sustainability indicators referenced against the CPHEEO 135 LPCD urban benchmark.
5. **Multi-Lingual Community Accessibility:** Powered by Bhasini neural translation across English, Hindi, Telugu, and Tamil.

---

## 2. Platform Architecture

```
JalDrishti/
├── main.py                               # FastAPI application & REST API routes
├── services/                             # Core backend analytical & inference engines
│   ├── forecasting.py                    # Multi-horizon numerical regression & classification
│   ├── simulation.py                     # Physical Water-Table Fluctuation simulation engine
│   ├── sustainability.py                 # Pumping energy, tanker costs & carbon analytics
│   ├── translation.py                    # Multi-lingual Bhasini neural machine translation
│   ├── geospatial.py                     # GHMC spatial queries, wards, zones & station mapping
│   ├── report_generator.py               # Automated PDF hydrological intelligence reports
│   └── naquim.py                         # CGWB NAQUIM lithology, yield & aquifer parameter lookups
├── models/                               # 231 verified model artifacts (LightGBM, CatBoost, Huber, etc.)
│   ├── phase_b/                          # Phase B directional & significant change classifiers
│   ├── phase_b4/                         # Phase B4 gradient boosted regressors
│   ├── phase4d/                          # Phase 4D robust regression models
│   └── phase_b6/                         # Phase B6 calibrated models and split-conformal residuals
├── data/                                 # Datasets and feature panels
│   └── phase2/
│       ├── clean/                        # Cleaned observation time-series parquets
│       └── forecast/                     # Pre-engineered feature panels for inference
├── reports/                              # Verification audits, evaluation metrics & SHA256 checksums
│   └── phase_b6/
│       └── full_231_model_checksums.json # Cryptographic SHA256 verification of all 231 artifacts
├── FRONTEND/datanyx/                     # React 18 + TypeScript + Vite + Tailwind CSS dashboard
│   ├── src/
│   │   ├── components/                   # UI modules (Forecast, Simulation, Sustainability, etc.)
│   │   └── services/api.ts               # Backend API integration client
│   └── package.json
├── scripts/                              # Verification, evaluation & data preprocessing pipelines
│   └── verification/
│       ├── browser_integration.py        # Playwright E2E browser regression test suite
│       └── verify_model_checksums.py     # Independent SHA256 model artifact verification
├── ghmc-area.geojson                     # GHMC boundary polygon
├── ghmc-wards.geojson                    # GHMC 150 municipal wards
├── ghmc-zones.geojson                    # GHMC administrative zones
└── requirements.txt                      # Pinned Python backend dependencies
```

---

## 3. Approved Platform Capabilities (20 Modules)

| # | Capability | Primary Technology / Model | Dynamic Output |
|---|---|---|---|
| **01** | Multi-Horizon Groundwater Forecasting | LightGBM, CatBoost, HuberRegressor, HistGradientBoosting | Nonzero predicted levels, delta changes, and conformal bounds across 8 horizons |
| **02** | Directional Trend Classification | BalancedRandomForest, LightGBM Classifier | Categorical prediction: Rising ($\uparrow$), Stable ($\rightarrow$), Falling ($\downarrow$) |
| **03** | Significant Change Anomaly Detection | GradientBoosting, BalancedRandomForest | Binary detection of critical shifts ($|\Delta| \ge 0.5\text{m}$) with confidence |
| **04** | Conformal Uncertainty Calibration | Non-parametric Split-Conformal Calibration | Empirically validated 80% and 90% confidence intervals |
| **05** | Spatial Model Routing | Robust HuberRegressor for spatial holdout stations | Reliable predictions for unmonitored / held-out locations (e.g. Gopanpally) |
| **06** | Alternate Telemetry Sampling Support | 6-hourly cycle shift alignment | Support for offset-cycle stations (`TSGWD_1374`, `1383`, `1387`, `1654`) |
| **07** | Interactive GIS Station & Aquifer Map | Leaflet, GeoJSON, GHMC boundary layers | Real-time station health, depth contours, and ward vulnerability overlays |
| **08** | Physical WTF Stress Simulation | Water-Table Fluctuation recharge physics | Dynamic head perturbations under drought, delayed monsoon, and extraction spikes |
| **09** | Rainwater Harvesting (RWH) Sensitivity | Dynamic runoff & 90% filter efficiency model | Estimated net head recovery and recharge volume per intervention area |
| **10** | Unweighted Sustainability Indicators | Physics-grounded quantitative metrics | Transparent individual indicators without unsupported arbitrary weights |
| **11** | Pumping Energy & Hydraulic Head Calculations | $P_{hyd} = \rho g Q h$ with motor efficiency | kWh consumed per kiloliter extracted at varying water table depths |
| **12** | Avoided Water Tanker Expenditure | Market economic modeling ($₹800/10\text{kL}$) | Quantified monetary savings from sustainable local groundwater stabilization |
| **13** | Carbon Emissions Avoidance Analytics | CEA CO2 Emission Database ($0.716\text{ kg CO}_2/\text{kWh}$) | Avoided electricity emissions from reduced lift requirements |
| **14** | Multi-Lingual Intelligence | Bhasini Neural Machine Translation API | Real-time localization across English, Telugu, Hindi, and Tamil |
| **15** | Automated PDF Intelligence Reports | PyMuPDF (Fitz) report synthesis engine | Official downloadable water audit and predictive intelligence documents |
| **16** | CGWB NAQUIM Lithology Integration | Lithological and hydrogeological tables | Hard-rock granite/gneiss aquifer parameters, specific yields, and fracture depths |
| **17** | Extreme Weather & Rainfall Correlation | IMD Daily Rainfall & Open-Meteo API | Precipitation cross-correlation and recharge lag modeling |
| **18** | High-Frequency IoT Piezometer Telemetry | TSGWD Automated 6-hourly telemetry | Real-time ingestion and automated sensor drift/cycle validation |
| **19** | Historical Long-Term Decadal Analysis | TSGWD Manual Monthly Records (2007–2026) | Seasonal pre-monsoon and post-monsoon multi-year trend analysis |
| **20** | Community Crowdsourcing & Grievance Reporting | SQLite local storage + verification audit | Geo-tagged community water logging and dried-borewell reporting |

---

## 4. Machine Learning & Forecasting Models

All **231 trained model artifacts** are preserved, cryptographically registered, and independently verified against SHA256 checksums in `reports/phase_b6/full_231_model_checksums.json`:

- **Regression Engines:** LightGBM L1/L2, CatBoost Regressor, HuberRegressor, HistGradientBoosting, Ridge Regression.
- **Classification Engines:** BalancedRandomForest, GradientBoosting, LightGBM Classifier, Logistic Regression.
- **Ensemble Strategy:** Directional trend classifiers and significant-change detectors are evaluated first. If significant change is predicted, adaptive numerical regressors compute the predicted delta and water table level, wrapped by split-conformal calibration residuals.

---

## 5. Dataset Setup & Provenance

### Committed Data in Repository
- `data/phase2/clean/`: Contains cleaned observation parquets for telemetry and manual stations.
- `data/phase2/forecast/`: Contains pre-engineered feature panels for all 8 forecast horizons (all files $< 35\text{ MB}$).
- `ghmc-*.geojson`: Boundary files for the Greater Hyderabad Municipal Corporation.
- `open-meteo-17.40N78.46E505m.csv`: Historical meteorological observation file.
- `rainfall_districtwise_daily_imd.csv`: IMD district rainfall dataset.
- `ground_water_level_manual_monthly_telangna_2007_2026.csv`: Decadal manual water level records.

### External / Large Raw Datasets
Due to GitHub's 100 MB single-file limit, raw historical dumps exceeding 100 MB are not committed directly:
- **`gwl_tel_6_hourly_telangana_gw_ts_2021_2025.csv`** (390.44 MB): Raw 6-hourly telemetry records (2021–2025).
  - *Source:* Telangana State Ground Water Department (TSGWD) / India Water Resources Information System (India-WRIS) Telemetry Portal: [https://indiawris.gov.in/wris/#/telemetry](https://indiawris.gov.in/wris/#/telemetry)
  - *Expected Location:* Project root (`gwl_tel_6_hourly_telangana_gw_ts_2021_2025.csv`).
  - *Preprocessing:* Run `python scripts/preprocessing/clean_telemetry.py` to regenerate `data/phase2/clean/telemetry/`.

> **Note:** The repository already includes fully preprocessed parquet feature panels in `data/phase2/forecast/`. **Downloading the raw 390 MB CSV is NOT required to run or test the application.**

---

## 6. Installation & Quick Start

### Prerequisites
- Python 3.10+ (64-bit)
- Node.js 18+ and npm 9+
- Git

### 1. Backend Setup

```bash
# Clone the repository
git clone https://github.com/jasmithakuppala-hash/JalDrishti.git
cd JalDrishti

# Create and activate virtual environment
python -m venv .venv

# On Windows:
.venv\Scripts\activate

# On Linux/macOS:
source .venv/bin/activate

# Install backend dependencies
pip install -r requirements.txt

# Configure environment variables
cp .env.example .env
```

### 2. Frontend Setup

```bash
cd FRONTEND/datanyx
npm install
cd ../..
```

### 3. Launching the Application

**Start the FastAPI Backend:**
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
*API documentation is available at:* `http://localhost:8000/docs`

**Start the Vite Frontend (in a separate terminal):**
```bash
cd FRONTEND/datanyx
npm run dev -- --host 0.0.0.0 --port 5173
```
*Open your browser and navigate to:* `http://localhost:5173`

---

## 7. Testing & Quality Assurance

### Run End-to-End Browser Integration Tests
```bash
python scripts/verification/browser_integration.py
```
This automated Playwright test suite verifies:
- API endpoint connectivity and station data rendering across all 8 forecast horizons.
- Nonzero numerical predictions with conformal bounds.
- WTF stress simulation and RWH dynamic intervention recalculation.
- Pumping energy, avoided cost, and carbon analytics calculation parity.
- Multi-lingual language switching (English, Hindi, Telugu, Tamil).

### Verify Model Artifact Integrity (SHA256 Checksums)
```bash
python scripts/verification/verify_model_checksums.py
```
Validates all 231 model artifacts against the registered reference checksums in `reports/phase_b6/full_231_model_checksums.json`.

### Production Frontend Build
```bash
cd FRONTEND/datanyx
npm run build
```
Ensures complete TypeScript type-checking and asset bundling with 0 errors.

---

## 8. Checkpoint Tag

This stable checkpoint is tagged as:
```bash
v1.0-phase-b6-checkpoint
```
Commit message:
`Checkpoint: JalDrishti Phase B6 forecasting and integrated intelligence platform`

---

## 9. License

Developed for academic research, hydrological planning, and hackathon evaluation in Telangana, India. All public datasets are subject to their respective government portal licensing terms (CGWB, TSGWD, India-WRIS, IMD).
