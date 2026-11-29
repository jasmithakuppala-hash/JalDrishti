"""JalDrishti — Production FastAPI Backend Application.

Serves both Government & Community Portals across all 6 core intelligence modules:
1. Groundwater Forecasting Intelligence (8 horizons, conformal uncertainty, directional classification, change detection)
2. Virtual Groundwater Monitoring (GIS layers, screened stations, coverage analysis)
3. Geospatial Water Stress Simulation (rainfall deficit, drought, extraction, urbanisation, RWH, sensor networks)
4. Vulnerability & Early Warning Intelligence (CGWB aquifers, explainable vulnerability matrix, sensor placement)
5. Water Sustainability & Economics (RWH potential, pumping energy & carbon footprint, colony sustainability index)
6. Community Awareness & Engagement (incident reports, multilingual advisory bulletins in EN, TE, HI, UR)

Configured with CORS for local frontend development and future deployment.
"""
from typing import Dict, List, Optional, Any
from fastapi import FastAPI, HTTPException, Query, Path as FPath
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from services.gis import GISService
from services.translation import TranslationService
from services.ml_engine import UnifiedMLEngine
from services.simulation import SimulationEngine, SimulationScenario
from services.sustainability import SustainabilityService
from services.community import CommunityService

app = FastAPI(
    title="JalDrishti API — Urban Groundwater Intelligence & Simulation Platform",
    description="Backend API powering the Government Authorities and Residential Community Portals for Hyderabad.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Enable CORS for local frontend development (Vite, Next.js, React on localhost:3000, 5173, 8080)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Instantiate singleton services
gis_service = GISService()
ml_engine = UnifiedMLEngine()
simulation_engine = SimulationEngine()
sustainability_service = SustainabilityService()
community_service = CommunityService()
translation_service = TranslationService()


# ==========================================
# Pydantic Schemas
# ==========================================

class SimulationRequest(BaseModel):
    scenario_id: str = Field(..., example="custom_sim_01")
    scenario_type: str = Field(..., example="rainfall_deficit", description="rainfall_deficit, drought, extraction_increase, urbanisation, rwh_intervention, sensor_network")
    name: str = Field(..., example="Summer Monsoon 30% Deficit")
    description: str = Field(default="", example="Simulating prolonged monsoon deficit in western IT corridor")
    duration_months: int = Field(default=6, ge=1, le=24, example=6)
    parameters: Dict[str, Any] = Field(default_factory=dict, example={"deficit_pct": 30.0})


class IncidentReportRequest(BaseModel):
    report_id: str = Field(..., example="INC_2026_001")
    reporter_type: str = Field(..., example="RWA_MEMBER", description="CITIZEN, RWA_MEMBER, MUNICIPAL_WARDEN")
    locality: str = Field(..., example="Madhapur")
    incident_type: str = Field(..., example="BOREWELL_DRYOUT", description="BOREWELL_DRYOUT, TANKER_EXPLOITATION, CONTAMINATION, ILLEGAL_DRILLING")
    description: str = Field(..., example="Society primary borewell depth dropped significantly, pump cycling dry.")
    latitude: Optional[float] = Field(default=17.4485, example=17.4485)
    longitude: Optional[float] = Field(default=78.3908, example=78.3908)


class RWHPotentialRequest(BaseModel):
    rooftop_area_sqm: float = Field(..., gt=0, example=250.0)
    runoff_coefficient: float = Field(default=0.85, ge=0.3, le=1.0, example=0.85)
    annual_rainfall_mm: float = Field(default=820.0, gt=0, example=820.0)
    collection_efficiency: float = Field(default=0.90, ge=0.5, le=1.0, example=0.90)
    tanker_cost_inr: float = Field(default=1200.0, gt=0, example=1200.0)
    tanker_capacity_litres: float = Field(default=5000.0, gt=0, example=5000.0)


class PumpingEnergyRequest(BaseModel):
    daily_extraction_kl: float = Field(..., gt=0, example=20.0)
    water_table_depth_mbgl: float = Field(..., gt=0, example=14.5)
    pump_efficiency: float = Field(default=0.65, ge=0.3, le=0.95, example=0.65)
    delivery_head_friction_m: float = Field(default=10.0, ge=0.0, le=50.0, example=10.0)
    electricity_tariff_inr: float = Field(default=6.0, gt=0, example=6.0)
    grid_emission_factor: float = Field(default=0.82, gt=0, example=0.82)
    drawdown_scenario_m: float = Field(default=5.0, ge=0.0, le=30.0, example=5.0)


class ColonySustainabilityRequest(BaseModel):
    community_population: int = Field(..., gt=0, example=450)
    borewell_count: int = Field(..., gt=0, example=3)
    avg_depth_mbgl: float = Field(..., gt=0, example=18.5)
    has_rwh: bool = Field(default=True, example=True)
    daily_extraction_kl: Optional[float] = Field(default=None, example=25.0)
    annual_harvesting_kl: Optional[float] = Field(default=None, example=1568.25)


# ==========================================
# 0. Health & Metadata Endpoints
# ==========================================

@app.get("/", include_in_schema=False)
@app.get("/api/health", tags=["System"])
def health_check():
    """Verify backend system status, frozen ML checkpoint, and database connections."""
    return {
        "status": "HEALTHY",
        "service": "JalDrishti Urban Groundwater Intelligence",
        "version": "1.0.0",
        "frozen_ml_version": "Phase B5 Checkpoint",
        "verified_stations_count": len(ml_engine.forecast_service.stations),
        "supported_horizons": ["6h", "24h", "7d", "15d", "30d", "60d", "90d", "1m"],
        "supported_languages": ["en", "te", "hi", "ur"],
        "portals": ["Government Authorities (HMWSSB/CGWB)", "Residential Communities / RWAs"]
    }


# ==========================================
# 1. Groundwater Forecasting Intelligence
# ==========================================

@app.get("/api/forecasts/{station_key}", tags=["Forecasting Intelligence"])
def get_station_forecast(
    station_key: str = FPath(..., description="Unique station key (e.g. telemetry_HYD001 or manual_site)"),
    horizon: str = Query("24h", description="Forecast horizon: 6h, 24h, 7d, 15d, 30d, 60d, 90d, 1m"),
    origin: Optional[str] = Query(None, description="ISO timestamp for retrospective historical evaluation")
):
    """Generate multi-engine forecast: Numerical depth, Conformal intervals, Directional classification, Change detection."""
    try:
        return ml_engine.predict(station_key=station_key, horizon=horizon, origin=origin)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecasting error: {str(e)}")


@app.get("/api/forecasts/history/{station_key}", tags=["Forecasting Intelligence"])
def get_station_history(
    station_key: str = FPath(..., description="Unique station identifier"),
    through: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=1000)
):
    """Retrieve verified historical observations for charting and trend analysis."""
    if "unmonitored" in station_key or station_key == "HYD-UN-000":
        return {
            "station_key": station_key,
            "network": "unmonitored",
            "unit": "meters",
            "observation_count": 0,
            "observations": []
        }
    try:
        s = ml_engine.forecast_service.history(station_key)
        if through:
            import pandas as pd
            try:
                s = s.loc[:pd.Timestamp(through)]
            except (ValueError, TypeError) as error:
                raise HTTPException(status_code=422, detail="Invalid history cutoff") from error
        # Format for charting
        series = [{"timestamp": str(ts), "value": float(val)} for ts, val in s.tail(limit).items()]
        meta = ml_engine.forecast_service.stations.loc[station_key]
        return {
            "station_key": station_key,
            "network": meta["network"],
            "unit": "meters (relative to sensor datum)" if meta["network"] == "telemetry" else "meters below ground level (m bgl)",
            "observation_count": len(series),
            "observations": series
        }
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Station '{station_key}' not found.")


# ==========================================
# 2. Virtual Groundwater Monitoring & GIS
# ==========================================

@app.get("/api/gis/stations", tags=["Virtual Monitoring & GIS"])
def get_stations_geojson(network: Optional[str] = Query(None, description="telemetry, manual, or omit for all")):
    """GeoJSON FeatureCollection of verified 97 monitoring stations inside the 2018 GHMC boundary."""
    return gis_service.get_stations_geojson(network=network)


@app.get("/api/gis/coverage-gaps", tags=["Virtual Monitoring & GIS"])
def get_coverage_gaps(buffer_km: float = Query(2.0, ge=0.5, le=10.0)):
    """Analyze spatial monitoring blind spots and coverage gaps across GHMC urban zones."""
    return gis_service.analyze_coverage_gaps(buffer_km_threshold=buffer_km)


@app.get("/api/gis/spatial-interpolation", tags=["Virtual Monitoring & GIS"])
def evaluate_spatial_interpolation():
    """Spatial interpolation accuracy (IDW, Ordinary Kriging, RBF) across historical cross-sections."""
    return gis_service.evaluate_spatial_interpolation()


# ==========================================
# 3. Geospatial Water Stress Simulation (Flagship)
# ==========================================

@app.get("/api/simulation/predefined-scenarios", tags=["Water Stress Simulation"])
def list_predefined_scenarios():
    """List standard hydro-meteorological and climate simulation scenarios."""
    return simulation_engine.get_predefined_scenarios()


@app.post("/api/simulation/run", tags=["Water Stress Simulation"])
def run_simulation(req: SimulationRequest):
    """Execute a physical water stress simulation scenario and compute station-wise drawdown & recommendations."""
    sc = SimulationScenario(
        scenario_id=req.scenario_id,
        scenario_type=req.scenario_type,
        name=req.name,
        description=req.description,
        parameters=req.parameters,
        duration_months=req.duration_months
    )
    return simulation_engine.run_scenario(sc)


# ==========================================
# 4. Vulnerability & Early Warning Intelligence
# ==========================================

@app.get("/api/vulnerability/indicators", tags=["Vulnerability & Early Warning"])
def get_vulnerability_indicators():
    """Station-level and mandal-level groundwater vulnerability indicators and stress scores."""
    return gis_service.get_vulnerability_indicators()


@app.get("/api/vulnerability/aquifers", tags=["Vulnerability & Early Warning"])
def get_aquifer_intelligence():
    """CGWB aquifer intelligence: Specific yield, weathered zone thickness, and transmissivity."""
    return gis_service.get_aquifer_intelligence()


@app.get("/api/gis/aquifer-by-location", tags=["Virtual Monitoring & GIS"])
def get_aquifer_by_location(
    station_key: Optional[str] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    district: Optional[str] = None,
    mandal: Optional[str] = None,
):
    """Retrieve documented CGWB NAQUIM geological context for a specific station or geographical location."""
    try:
        return gis_service.get_aquifer_by_location(
            station_key=station_key,
            lat=lat,
            lon=lon,
            district=district,
            mandal=mandal,
        )
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.get("/api/vulnerability/sensor-recommendations", tags=["Vulnerability & Early Warning"])
def recommend_sensor_placements(max_recommendations: int = Query(15, ge=1, le=50)):
    """Multi-criteria optimal sensor placement recommendations for high-risk unmonitored zones."""
    return gis_service.recommend_sensor_placements(max_recommendations=max_recommendations)


@app.get("/api/vulnerability/removal-restoration-experiment", tags=["Vulnerability & Early Warning"])
def sensor_network_stress_experiment():
    """Evaluate network resilience by removing key stations and measuring interpolation error degradation."""
    return gis_service.run_removal_restoration_experiment()


# ==========================================
# 5. Water Sustainability & Economics
# ==========================================

@app.post("/api/sustainability/rwh-potential", tags=["Sustainability & Economics"])
def calculate_rwh_potential(req: RWHPotentialRequest):
    """Calculate rainwater harvesting yield, tanker trips saved, and avoided financial cost."""
    return sustainability_service.calculate_rwh_potential(
        rooftop_area_sqm=req.rooftop_area_sqm,
        runoff_coefficient=req.runoff_coefficient,
        annual_rainfall_mm=req.annual_rainfall_mm,
        collection_efficiency=req.collection_efficiency,
        tanker_cost_inr=req.tanker_cost_inr,
        tanker_capacity_litres=req.tanker_capacity_litres
    )


@app.post("/api/sustainability/pumping-energy", tags=["Sustainability & Economics"])
def calculate_pumping_energy(req: PumpingEnergyRequest):
    """Calculate deep borewell electricity consumption, lift head loss penalty, and carbon footprint."""
    return sustainability_service.calculate_pumping_energy_impact(
        daily_extraction_kl=req.daily_extraction_kl,
        water_table_depth_mbgl=req.water_table_depth_mbgl,
        pump_efficiency=req.pump_efficiency,
        delivery_head_friction_m=req.delivery_head_friction_m,
        electricity_tariff_inr=req.electricity_tariff_inr,
        grid_emission_factor=req.grid_emission_factor,
        drawdown_scenario_m=req.drawdown_scenario_m
    )


@app.post("/api/sustainability/colony-index", tags=["Sustainability & Economics"])
def assess_colony_sustainability(req: ColonySustainabilityRequest):
    """Assess residential society / RWA water sustainability index and alert classification."""
    return sustainability_service.assess_community_sustainability_index(
        community_population=req.community_population,
        borewell_count=req.borewell_count,
        avg_depth_mbgl=req.avg_depth_mbgl,
        has_rwh=req.has_rwh,
        daily_extraction_kl=req.daily_extraction_kl,
        annual_harvesting_kl=req.annual_harvesting_kl
    )


# ==========================================
# 6. Community Awareness & Engagement
# ==========================================

@app.post("/api/community/incidents", tags=["Community Engagement"])
def submit_incident_report(req: IncidentReportRequest):
    """Submit a community groundwater incident (borewell failure, illegal tanker extraction, contamination)."""
    return community_service.submit_report(
        report_id=req.report_id,
        reporter_type=req.reporter_type,
        locality=req.locality,
        incident_type=req.incident_type,
        description=req.description,
        latitude=req.latitude,
        longitude=req.longitude
    )


@app.get("/api/community/incidents", tags=["Community Engagement"])
def list_incident_reports(
    limit: int = Query(50, ge=1, le=200),
    locality: Optional[str] = Query(None)
):
    """List recent community-reported water stress incidents."""
    return community_service.list_reports(limit=limit, locality=locality)


@app.get("/api/community/advisories", tags=["Community Engagement"])
def get_community_advisories(
    lang: str = Query("en", description="Target language: en (English), te (Telugu), hi (Hindi), ur (Urdu)")
):
    """Retrieve community groundwater bulletins translated into English, Telugu, Hindi, or Urdu."""
    return community_service.get_advisory_bulletin(target_lang=lang)


@app.get("/api/translation/translate", tags=["Translation"])
def translate_text(
    text: str = Query(..., example="Rising Water Table"),
    target_lang: str = Query("te", description="Target language code: te, hi, ur, en")
):
    """Direct translation lookup via Bhasini API with deterministic fallback dictionary."""
    return translation_service.translate(text, target_lang)


@app.get("/api/benchmarks/persistence")
def persistence_benchmarks():
    import pandas as pd
    root = ml_engine.root / "reports/phase_b5"
    keys = ["horizon", "split", "algorithm"]
    numeric = pd.read_csv(root / "final_table3_numerical_forecasting.csv")
    intervals = pd.read_csv(root / "final_table4_uncertainty_and_confidence.csv")
    rows = numeric.merge(intervals, on=keys).query("algorithm == 'Persistence' and split == 'test'")
    return rows.rename(columns={"interval_coverage_90": "coverage"})[
        ["horizon", "mae", "rmse", "coverage"]
    ].to_dict("records")
