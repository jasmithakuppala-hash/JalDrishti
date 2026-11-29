"""Simulation engine for Geospatial Water Stress Simulation in JalDrishti.

Simulates groundwater response under physical and hydrological stress scenarios:
1. Rainfall deficit / surplus scenarios (percentage deviation from normal precipitation)
2. Prolonged drought scenarios (consecutive dry months / monsoon failure)
3. Increased groundwater extraction scenarios (over-abstraction by tankers, summer demand surge)
4. Urbanisation scenarios (impervious surface growth, reduced natural infiltration)
5. Rainwater harvesting and artificial recharge interventions (independent physical recharge in mm)
6. Sensor network modifications (removal, restoration, and optimal addition affecting observability)

Scientifically Defensible Calculations:
- Employs water-table fluctuation principle: Delta_h = (R_net - Q_draft) / (1000 * S_y)
  where S_y is specific yield based on weathered/fractured granitic aquifer properties (0.015 - 0.035).
- Recharge estimation: R_net = P * alpha_recharge * (1 - impervious_fraction) + R_artificial.
- Baseline vs. scenario comparison with station-wise drawdown, spatial impact, sensitivity envelopes,
  and explainable hydro-informatics recommendations.
- Sensor additions/removals strictly affect monitoring coverage and observability, NOT physical groundwater levels.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Hydrogeological constants for Hyderabad Granitic Aquifers (CGWB / NGRI references)
SPECIFIC_YIELD_DEFAULTS = {
    "fractured_granite": 0.015,
    "weathered_granite": 0.025,
    "alluvial_pockets": 0.035,
    "default": 0.025,
}

NATURAL_RECHARGE_COEFF = 0.10  # 10% of precipitation infiltrates in hard-rock granitic terrain
BASELINE_IMPERVIOUS_FRACTION = 0.45  # 45% average urban impervious cover across GHMC
BASE_MONTHLY_DRAFT_MM = 14.0  # Regional draft benchmark (~168 mm/yr, CGWB NAQUIM)


@dataclass
class SimulationScenario:
    scenario_id: str
    scenario_type: str  # rainfall_deficit, drought, extraction_increase, urbanisation, rwh_intervention, sensor_network
    name: str
    description: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    duration_months: int = 6


class SimulationEngine:
    def __init__(self, root: Path = ROOT):
        self.root = Path(root)
        self._load_base_data()

    def _load_base_data(self):
        # Load verified 97 stations (65 telemetry, 32 manual)
        reg_path = self.root / "reports/phase2/verified_station_register.csv"
        df = pd.read_csv(reg_path)
        self.stations = df[
            df.inside_2018 & df.district_agrees & df.identity_sites.eq(1) & df.network.isin(["manual", "telemetry"])
        ].copy()

        # Load annual / seasonal baseline rainfall
        weather_path = self.root / "data/phase2/clean/hyderabad_point_daily.parquet"
        if weather_path.exists():
            w = pd.read_parquet(weather_path)
            w["year"] = pd.to_datetime(w["day"]).dt.year
            # Average annual rainfall (mm) ~812-820 mm in Hyderabad
            self.baseline_annual_rainfall_mm = float(w.groupby("year")["rain_mm"].sum().mean())
            self.baseline_monthly_rainfall_mm = float(self.baseline_annual_rainfall_mm / 12.0)
        else:
            self.baseline_annual_rainfall_mm = 812.0
            self.baseline_monthly_rainfall_mm = 67.67

        # Default aquifer parameters per station
        self.stations["specific_yield"] = SPECIFIC_YIELD_DEFAULTS["default"]

    def run_scenario(self, scenario: SimulationScenario) -> Dict[str, Any]:
        """Execute a physical simulation scenario and compare against baseline.
        
        Equation: Delta_h = (R_net - Q_draft) / (1000 * S_y)
        All physical calculations are dimensionally consistent in meters.
        """
        st = self.stations.copy()
        duration_m = max(1, min(36, scenario.duration_months))
        p = scenario.parameters or {}

        # 1. Baseline Hydrological Period Quantities
        baseline_rain_total = self.baseline_monthly_rainfall_mm * duration_m
        baseline_impervious = BASELINE_IMPERVIOUS_FRACTION
        baseline_recharge_mm = baseline_rain_total * NATURAL_RECHARGE_COEFF * (1.0 - baseline_impervious)
        baseline_draft_mm = BASE_MONTHLY_DRAFT_MM * duration_m

        # 2. Extract and Validate Scenario Parameters
        # A. Rainfall Change (%): range -80% to +50%
        # Supports both 'rainfall_change_pct' and 'deficit_pct'
        if "rainfall_change_pct" in p:
            rainfall_change_pct = float(p["rainfall_change_pct"])
        elif "deficit_pct" in p:
            rainfall_change_pct = -abs(float(p["deficit_pct"]))
        elif scenario.scenario_type == "drought":
            dry_m = float(p.get("dry_months", duration_m))
            rainfall_change_pct = -min(100.0, (dry_m / duration_m) * 85.0)
        else:
            rainfall_change_pct = 0.0

        sim_rain_total = max(0.0, baseline_rain_total * (1.0 + rainfall_change_pct / 100.0))

        # B. Groundwater Extraction Surge (%): range -50% to +100%
        if "extraction_surge_pct" in p:
            extraction_surge_pct = float(p["extraction_surge_pct"])
        elif "consequential_extraction_surge" in p:
            extraction_surge_pct = (float(p["consequential_extraction_surge"]) - 1.0) * 100.0
        else:
            extraction_surge_pct = 0.0

        draft_multiplier = max(0.1, 1.0 + extraction_surge_pct / 100.0)
        sim_draft_mm = baseline_draft_mm * draft_multiplier

        # C. Urban Impervious Fraction (%): range 10% to 95%
        if "impervious_pct" in p:
            effective_impervious = float(p["impervious_pct"]) / 100.0
        elif "impervious_growth_pct" in p:
            effective_impervious = BASELINE_IMPERVIOUS_FRACTION + float(p["impervious_growth_pct"]) / 100.0
        else:
            effective_impervious = BASELINE_IMPERVIOUS_FRACTION
        effective_impervious = float(np.clip(effective_impervious, 0.10, 0.95))

        # D. Additional Artificial Recharge (mm): range 0 to 200 mm
        # Strictly decoupled from sensor count!
        if "assumed_recharge_mm" in p:
            rwh_recharge_mm = max(0.0, float(p["assumed_recharge_mm"]))
        elif "rwh_adoption_pct" in p:
            rwh_recharge_mm = (float(p["rwh_adoption_pct"]) / 100.0) * 90.0
        else:
            rwh_recharge_mm = 0.0

        # E. Specific Yield (Sy): range 0.010 to 0.060
        custom_sy = float(p.get("specific_yield", SPECIFIC_YIELD_DEFAULTS["default"]))
        custom_sy = float(np.clip(custom_sy, 0.010, 0.060))

        # F. Sensor Network Modifications (affecting observability, NOT physical water balance)
        sensors_added_count = int(p.get("sensors_added", 0))
        sensors_removed_count = int(p.get("sensors_removed", 0))
        if "action" in p and p["action"] == "removal":
            sensors_removed_count = int(p.get("count", 5))

        removed_stations = []
        if sensors_removed_count > 0:
            removed_stations = st.sample(min(sensors_removed_count, len(st)), random_state=42)["station_key"].tolist()
            st_active = st[~st["station_key"].isin(removed_stations)].copy()
        else:
            st_active = st.copy()

        added_stations = [f"PROPOSED_DWLR_{i+1:02d}" for i in range(max(0, sensors_added_count))]

        # 3. Water-Balance Physics Calculations
        sim_natural_recharge_mm = sim_rain_total * NATURAL_RECHARGE_COEFF * (1.0 - effective_impervious)
        sim_total_recharge_mm = sim_natural_recharge_mm + rwh_recharge_mm

        # Level change (Delta_h in meters): positive = water level rise, negative = water level decline
        baseline_water_change_m = (baseline_recharge_mm - baseline_draft_mm) / (1000.0 * custom_sy)
        scenario_water_change_m = (sim_total_recharge_mm - sim_draft_mm) / (1000.0 * custom_sy)

        # Drawdown Difference (meters vs baseline):
        # Positive = additional drawdown / stress compared to baseline
        # Negative = net recovery / surplus compared to baseline
        net_drawdown_diff_m = float(baseline_water_change_m - scenario_water_change_m)

        # 4. Sensitivity Range across Hydrogeological Facies
        sy_low = 0.015   # Deep Fractured Hard-Rock Granite
        sy_mid = 0.025   # Standard Weathered Granite Saprolite
        sy_high = 0.035  # Loose Alluvial / Weathered Pockets
        drawdown_sy_low = (baseline_recharge_mm - baseline_draft_mm) / (1000.0 * sy_low) - (sim_total_recharge_mm - sim_draft_mm) / (1000.0 * sy_low)
        drawdown_sy_mid = (baseline_recharge_mm - baseline_draft_mm) / (1000.0 * sy_mid) - (sim_total_recharge_mm - sim_draft_mm) / (1000.0 * sy_mid)
        drawdown_sy_high = (baseline_recharge_mm - baseline_draft_mm) / (1000.0 * sy_high) - (sim_total_recharge_mm - sim_draft_mm) / (1000.0 * sy_high)

        # 5. Station-Wise Impact Attribution
        station_impacts = []
        for _, row in self.stations.iterrows():
            s_key = row["station_key"]
            s_net = row["network"]
            is_active = s_key not in removed_stations
            
            # Regional scenario is applied uniformly; station-level variation reflects monitoring role
            station_impacts.append({
                "station_key": s_key,
                "station_name": str(row.get("site", row.get("station_name", s_key))),
                "network": s_net,
                "latitude": float(row.get("lat", row.get("latitude", 17.385))),
                "longitude": float(row.get("lon", row.get("longitude", 78.486))),
                "baseline_water_delta_m": round(float(baseline_water_change_m), 3),
                "scenario_water_delta_m": round(float(scenario_water_change_m), 3),
                "net_impact_drawdown_m": round(float(net_drawdown_diff_m), 3),
                "stress_severity": "High" if net_drawdown_diff_m > 0.6 else ("Moderate" if net_drawdown_diff_m > 0.2 else "Low"),
                "is_active_in_scenario": is_active,
            })

        # 6. Observability & Coverage Metrics
        total_registered = len(self.stations)
        active_telemetry = len([s for s in station_impacts if s["network"] == "telemetry" and s["is_active_in_scenario"]])
        active_manual = len([s for s in station_impacts if s["network"] == "manual" and s["is_active_in_scenario"]])
        active_total = active_telemetry + active_manual + len(added_stations)

        # 7. Dynamic Conditional Policy Guidance
        recommendations = []
        if rainfall_change_pct <= -25.0:
            recommendations.append(
                f"Rainfall deficit of {abs(rainfall_change_pct):.0f}% simulated: Activate municipal drought contingency protocol and prepare alternative surface tanker logistics for Western & Central corridors."
            )
        if extraction_surge_pct >= 15.0:
            recommendations.append(
                f"Groundwater draft surge (+{extraction_surge_pct:.0f}%) exceeds replenishment: Recommend staggered borewell pumping schedules in high-density residential wards to prevent localized cone-of-depression interference."
            )
        if effective_impervious >= 0.65:
            recommendations.append(
                f"High impervious surface cover ({effective_impervious*100:.0f}%): Prioritize roadside bioswales, pervious pavement retrofits, and storm-runoff diversion into neighborhood recharge shafts."
            )
        if rwh_recharge_mm >= 25.0:
            recommendations.append(
                f"Artificial recharge of +{rwh_recharge_mm:.0f} mm simulated: Potential to mitigate {min(100.0, (rwh_recharge_mm / max(1.0, abs(sim_total_recharge_mm - sim_draft_mm))) * 100):.0f}% of scenario deficit. Ensure first-flush silt filtration to protect granitic fracture permeability."
            )
        if sensors_removed_count > 0:
            recommendations.append(
                f"Observability Alert: Simulated drop of {sensors_removed_count} stations creates spatial monitoring blind spots. Prioritize rapid telemetry diagnostics and mobile manual piezometer logging."
            )
        if sensors_added_count > 0:
            recommendations.append(
                f"Monitoring Enhancement: Proposed deployment of {sensors_added_count} candidate DWLR sensors expands municipal early-warning coverage across previously unmonitored fringe wards."
            )
        if not recommendations:
            recommendations.append(
                "Near-baseline conditions simulated: Maintain routine telemetry monitoring, seasonal recharge shaft inspection, and community water audit compliance."
            )

        # 8. Methodological Disclosures & Scientific Disclaimers
        evidence_limitations = [
            "Physical Water Balance: Computed using regional water-table fluctuation Delta_h = (R_net - Q_draft) / (1000 * Sy).",
            "Hydrogeological Assumption: Aquifer specific yield is treated as a scenario parameter (default Sy = 0.025 for weathered granite, Sy = 0.015 for deep fractured bedrock, Sy = 0.035 for alluvial fill).",
            "Geological Sensitivity Notice: The multi-facies sensitivity envelope presents assumption-based sensitivity ranges, NOT statistical confidence or conformal prediction intervals.",
            "Spatial Resolution Disclosure: Results represent regional hydro-meteorological scenario response; localized hydraulic drawdown varies with fracture anisotropy and unmetered pumping.",
            "Sensor Network Clarification: Adding or removing monitoring stations alters network observability and coverage, not physical groundwater recharge or water levels.",
            "Measurement Datum Notice: Telemetry DWLR readings reflect sensor-relative measurements; manual piezometer measurements reflect surveyed depth below ground level (m bgl)."
        ]

        explanation = (
            f"Regional water balance for a {duration_m}-month horizon: Rainfall change {rainfall_change_pct:+.1f}%, "
            f"extraction surge {extraction_surge_pct:+.1f}%, impervious surface {effective_impervious*100:.0f}%, "
            f"artificial recharge {rwh_recharge_mm:.0f} mm, Sy = {custom_sy:.3f}."
        )

        return {
            "scenario_id": scenario.scenario_id,
            "scenario_type": scenario.scenario_type,
            "name": scenario.name,
            "duration_months": duration_m,
            "explanation": explanation,
            "hydrological_summary": {
                "baseline_rainfall_mm": round(baseline_rain_total, 1),
                "scenario_rainfall_mm": round(sim_rain_total, 1),
                "rainfall_change_pct": round(rainfall_change_pct, 1),
                "baseline_recharge_mm": round(baseline_recharge_mm, 1),
                "scenario_natural_recharge_mm": round(sim_natural_recharge_mm, 1),
                "scenario_artificial_recharge_mm": round(rwh_recharge_mm, 1),
                "scenario_total_recharge_mm": round(sim_total_recharge_mm, 1),
                "baseline_draft_mm": round(baseline_draft_mm, 1),
                "scenario_draft_mm": round(sim_draft_mm, 1),
                "extraction_surge_pct": round(extraction_surge_pct, 1),
                "effective_impervious_fraction": round(effective_impervious, 2),
                "specific_yield_applied": round(custom_sy, 3),
                "baseline_water_change_m": round(baseline_water_change_m, 3),
                "scenario_water_change_m": round(scenario_water_change_m, 3),
                "average_net_drawdown_m": round(net_drawdown_diff_m, 3),
                "peak_localized_drawdown_m": round(net_drawdown_diff_m, 3),
                "sensitivity_envelope_m": {
                    "drawdown_sy_0_015_fractured": round(drawdown_sy_low, 3),
                    "drawdown_sy_0_025_weathered": round(drawdown_sy_mid, 3),
                    "drawdown_sy_0_035_alluvial": round(drawdown_sy_high, 3),
                }
            },
            "sensor_network_state": {
                "total_registered_stations": total_registered,
                "telemetry_stations_count": 65,
                "manual_stations_count": 32,
                "active_stations_count": active_total,
                "active_telemetry_count": active_telemetry,
                "active_manual_count": active_manual,
                "removed_stations": removed_stations,
                "added_stations": added_stations,
                "observability_status": "Degraded" if removed_stations else ("Enhanced" if added_stations else "Standard"),
            },
            "station_impacts_count": len(station_impacts),
            "station_impacts": station_impacts,
            "recommendations": recommendations,
            "evidence_limitations": evidence_limitations,
        }

    def get_predefined_scenarios(self) -> List[Dict[str, Any]]:
        """Return list of standard, verified hydro-meteorological and climate policy scenarios."""
        return [
            {
                "id": "normal_monsoon",
                "type": "rainfall_deficit",
                "name": "Normal Monsoon",
                "description": "Reference southwest monsoon conditions (0% deficit) with baseline urban extraction and 45% impervious surface.",
                "duration_months": 6,
                "parameters": {
                    "rainfall_change_pct": 0.0,
                    "extraction_surge_pct": 0.0,
                    "impervious_pct": 45.0,
                    "assumed_recharge_mm": 0.0,
                    "specific_yield": 0.025,
                    "sensors_added": 0,
                    "sensors_removed": 0
                }
            },
            {
                "id": "deficient_monsoon_30",
                "type": "rainfall_deficit",
                "name": "Deficient Monsoon (-30%)",
                "description": "30% seasonal precipitation deficit over Hyderabad triggering a 15% increase in residential borewell pumping.",
                "duration_months": 6,
                "parameters": {
                    "rainfall_change_pct": -30.0,
                    "extraction_surge_pct": 15.0,
                    "impervious_pct": 45.0,
                    "assumed_recharge_mm": 0.0,
                    "specific_yield": 0.025,
                    "sensors_added": 0,
                    "sensors_removed": 0
                }
            },
            {
                "id": "extended_drought_9m",
                "type": "drought",
                "name": "Extended Drought (9-Month)",
                "description": "Monsoon failure followed by prolonged 9-month dry spell and 30% surge in deep borewell extraction.",
                "duration_months": 9,
                "parameters": {
                    "rainfall_change_pct": -50.0,
                    "extraction_surge_pct": 30.0,
                    "impervious_pct": 45.0,
                    "assumed_recharge_mm": 0.0,
                    "specific_yield": 0.020,
                    "sensors_added": 0,
                    "sensors_removed": 0
                }
            },
            {
                "id": "rapid_urbanisation_75",
                "type": "urbanisation",
                "name": "Rapid Urbanisation (+30% Impervious)",
                "description": "Impervious surface area expands from 45% to 75% in the Western IT corridor, cutting natural recharge alongside a 25% extraction surge.",
                "duration_months": 12,
                "parameters": {
                    "rainfall_change_pct": 0.0,
                    "extraction_surge_pct": 25.0,
                    "impervious_pct": 75.0,
                    "assumed_recharge_mm": 0.0,
                    "specific_yield": 0.025,
                    "sensors_added": 0,
                    "sensors_removed": 0
                }
            },
            {
                "id": "rwh_mandate_50",
                "type": "rwh_intervention",
                "name": "Rainwater Harvesting Mandate (50% Adoption)",
                "description": "Citywide community rooftop capture injecting +45 mm effective recharge, offsetting moderate stress and reducing borewell drafting by 10%.",
                "duration_months": 6,
                "parameters": {
                    "rainfall_change_pct": -15.0,
                    "extraction_surge_pct": -10.0,
                    "impervious_pct": 45.0,
                    "assumed_recharge_mm": 45.0,
                    "specific_yield": 0.025,
                    "sensors_added": 0,
                    "sensors_removed": 0
                }
            },
            {
                "id": "sensor_perturbation_outage",
                "type": "sensor_network",
                "name": "Sensor Perturbation Experiment",
                "description": "Simulates offline outage of 5 key DWLR telemetry stations to evaluate observational coverage and vulnerability detection blind spots.",
                "duration_months": 6,
                "parameters": {
                    "rainfall_change_pct": 0.0,
                    "extraction_surge_pct": 0.0,
                    "impervious_pct": 45.0,
                    "assumed_recharge_mm": 0.0,
                    "specific_yield": 0.025,
                    "sensors_added": 0,
                    "sensors_removed": 5
                }
            }
        ]
