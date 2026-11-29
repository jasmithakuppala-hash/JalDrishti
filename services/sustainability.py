"""Water Sustainability & Economic Impact Intelligence Service for JalDrishti.

Calculates:
1. Rainwater Harvesting (RWH) potential by rooftop footprint, runoff coefficient, and collection efficiency.
2. Avoided economic cost of tanker water purchase (HMWSSB subsidized vs Private Tankers).
3. Hydraulic energy consumption and carbon footprint of deep borewell pumping:
   E (kWh) = (rho * g * V * H) / (eta * 3.6e6)
4. Aquifer drawdown cost penalties under 1m, 3m, 5m and custom water-table decline scenarios.
5. Evidence-based community sustainability index and structured intervention feasibility recommendations.
"""
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Hyderabad Water Economics & Engineering Benchmarks (Verified Reference Benchmarks)
# Sources & Reference Years:
# 1. GOVT_TANKER_COST_5KL: HMWSSB Subsidized Dial-a-Tanker Booking Tariff (2024–2026 Schedule).
# 2. PRIVATE_TANKER_COST_5KL: Commercial Private Tanker Rate Survey, Hyderabad Peri-Urban & IT Corridor (Summer 2024/2025).
# 3. PER_CAPITA_DAILY_WATER_L: CPHEEO / MoHUA "Manual on Water Supply and Treatment" (1999, revised 2021) & BIS 1172:1993
#    Urban Domestic Piped Water Supply Design Reference (135 LPCD for sewered dwellings).
#    *NOTE*: Used strictly as a domestic consumption design reference, NOT a statutory groundwater extraction cap.
# 4. ELECTRICITY_TARIFF_DOMESTIC: TSSPDCL Retail Supply Tariff Schedule FY 2024-25, LT-I Domestic Non-Telescopic Benchmark (INR 6.00/kWh).
# 5. ELECTRICITY_TARIFF_COMMERCIAL: TSSPDCL LT-II/LT-III Commercial Benchmark (INR 8.50/kWh).
# 6. GRID_EMISSION_FACTOR_DEFAULT: Central Electricity Authority (CEA), Ministry of Power, "CO2 Baseline Database for the
#    Indian Power Sector", User Guide Version 19.0 (Published November 2023, Reference Period FY 2022-23),
#    National Grid Weighted Average Operating + Build Margin Emission Factor: 0.82 kg CO2 / kWh.
# 7. DEFAULT_PUMP_EFFICIENCY: Bureau of Energy Efficiency (BEE) Star Rating Standard for Submersible Pump Sets (wire-to-water ~65%).
# 8. DEFAULT_DELIVERY_HEAD_FRICTION_M: Hydraulic riser pipe dynamic friction and overhead storage delivery head allowance (10.0 m).
GOVT_TANKER_COST_5KL = 500.0         # HMWSSB subsidized municipal booking (INR per 5,000 L)
PRIVATE_TANKER_COST_5KL = 1200.0     # Peak commercial private tanker rate (INR per 5,000 L)
DEFAULT_TANKER_CAPACITY_L = 5000.0   # Standard tanker delivery volume in litres
PER_CAPITA_DAILY_WATER_L = 135.0     # CPHEEO urban domestic piped water supply design reference (L/capita/day)
ELECTRICITY_TARIFF_DOMESTIC = 6.0    # TSSPDCL domestic slab average (INR/kWh)
ELECTRICITY_TARIFF_COMMERCIAL = 8.5  # TSSPDCL LT-III / HT commercial tariff (INR/kWh)
GRID_EMISSION_FACTOR_DEFAULT = 0.82  # CEA Baseline Carbon Emission Factor v19.0 (FY 2022-23, kg CO2 / kWh)
DEFAULT_PUMP_EFFICIENCY = 0.65       # Submersible pump wire-to-water efficiency (65%)
DEFAULT_DELIVERY_HEAD_FRICTION_M = 10.0 # Friction and overhead delivery static head (meters)


class SustainabilityService:
    def __init__(self, root: Path = ROOT):
        self.root = Path(root)

    def calculate_rwh_potential(
        self,
        rooftop_area_sqm: float,
        runoff_coefficient: float = 0.85,
        annual_rainfall_mm: float = 820.0,
        collection_efficiency: float = 0.90,
        tanker_cost_inr: float = PRIVATE_TANKER_COST_5KL,
        tanker_capacity_litres: float = DEFAULT_TANKER_CAPACITY_L
    ) -> Dict[str, Any]:
        """Calculate rainwater harvesting yield, tanker trips saved, and avoided financial cost.
        
        Equation:
          Gross Runoff (L) = Area (m2) * Rainfall (mm) * Runoff_Coeff
          Net Collectable (L) = Gross Runoff * Collection_Efficiency
        """
        area = max(10.0, float(rooftop_area_sqm))
        rainfall = max(100.0, float(annual_rainfall_mm))
        rc = float(np.clip(runoff_coefficient, 0.30, 1.00))
        eff = float(np.clip(collection_efficiency, 0.50, 0.99))
        tanker_cost = max(100.0, float(tanker_cost_inr))
        tanker_cap = max(1000.0, float(tanker_capacity_litres))

        # Gross rainfall falling on roof vs net collectable yield
        gross_rooftop_runoff_litres = area * rainfall * rc
        net_collectable_litres = gross_rooftop_runoff_litres * eff
        collection_losses_litres = gross_rooftop_runoff_litres * (1.0 - eff)

        # Seasonal distribution (Monsoon Jun-Sep ~75%, Post-Monsoon Oct-Nov ~15%, Dry Dec-May ~10%)
        monsoon_yield_l = net_collectable_litres * 0.75
        post_monsoon_yield_l = net_collectable_litres * 0.15
        dry_season_yield_l = net_collectable_litres * 0.10

        # Tanker trips equivalent
        tanker_trips_saved = net_collectable_litres / tanker_cap
        economic_savings_private_inr = tanker_trips_saved * tanker_cost
        economic_savings_govt_inr = tanker_trips_saved * GOVT_TANKER_COST_5KL

        # Engineering pit sizing recommendation: designed for a 25 mm peak cloudburst storm
        recommended_pit_volume_cum = area * 0.025 * rc

        return {
            "rooftop_area_sqm": round(area, 1),
            "annual_rainfall_mm": round(rainfall, 1),
            "runoff_coefficient": round(rc, 2),
            "collection_efficiency": round(eff, 2),
            "gross_rooftop_runoff_litres": round(gross_rooftop_runoff_litres, 1),
            "collection_losses_litres": round(collection_losses_litres, 1),
            "annual_harvesting_potential_litres": round(net_collectable_litres, 1),
            "annual_harvesting_potential_kl": round(net_collectable_litres / 1000.0, 2),
            "seasonal_breakdown_litres": {
                "monsoon_jun_sep": round(monsoon_yield_l, 1),
                "post_monsoon_oct_nov": round(post_monsoon_yield_l, 1),
                "dry_season_dec_may": round(dry_season_yield_l, 1),
            },
            "economic_impact": {
                "tanker_capacity_litres": round(tanker_cap, 0),
                "equivalent_5kl_tankers_saved": round(tanker_trips_saved, 1),
                "private_tanker_tariff_inr": round(tanker_cost, 2),
                "avoided_cost_private_tanker_inr": round(economic_savings_private_inr, 2),
                "avoided_cost_govt_tariff_inr": round(economic_savings_govt_inr, 2),
            },
            "engineering_recommendation": {
                "recharge_pit_volume_cum": round(recommended_pit_volume_cum, 2),
                "recommended_desiltation_frequency": "Biannually (Pre-monsoon May & Post-monsoon Nov)",
                "note": "Rooftop collection volume does not equate directly to aquifer recharge. Infiltration requires silt traps and clean injection shafts."
            }
        }

    def calculate_pumping_energy_impact(
        self,
        daily_extraction_kl: float,
        water_table_depth_mbgl: float,
        pump_efficiency: float = DEFAULT_PUMP_EFFICIENCY,
        delivery_head_friction_m: float = DEFAULT_DELIVERY_HEAD_FRICTION_M,
        electricity_tariff_inr: float = ELECTRICITY_TARIFF_DOMESTIC,
        grid_emission_factor: float = GRID_EMISSION_FACTOR_DEFAULT,
        drawdown_scenario_m: float = 5.0,
        days: int = 365
    ) -> Dict[str, Any]:
        """Calculate electrical energy required to lift water from depth and carbon footprint.
        
        Equation:
          Total Dynamic Head H = Depth + Friction_Delivery_Head
          Daily Energy (kWh) = (V * rho * g * H) / (3.6e6 * efficiency)
        """
        daily_vol_m3 = max(0.5, float(daily_extraction_kl))
        depth = max(1.0, float(water_table_depth_mbgl))
        efficiency = float(np.clip(pump_efficiency, 0.30, 0.95))
        friction_head = max(0.0, float(delivery_head_friction_m))
        tariff = max(1.0, float(electricity_tariff_inr))
        emission_factor = max(0.1, float(grid_emission_factor))
        drawdown_scen = max(0.0, float(drawdown_scenario_m))

        total_dynamic_head_m = depth + friction_head
        
        # Hydraulic work: rho = 1000 kg/m3, g = 9.81 m/s2
        # Daily kWh = (daily_vol_m3 * 1000 * 9.81 * total_dynamic_head_m) / (3.6e6 * efficiency)
        daily_kwh = (daily_vol_m3 * 9.81 * total_dynamic_head_m) / (3600.0 * efficiency)
        annual_kwh = daily_kwh * days

        annual_cost_inr = annual_kwh * tariff
        annual_co2_kg = annual_kwh * emission_factor

        # Drawdown penalty calculations (1m, 3m, 5m and custom scenario)
        def compute_extra_kwh(extra_head_m: float) -> float:
            extra_daily = (daily_vol_m3 * 9.81 * extra_head_m) / (3600.0 * efficiency)
            return extra_daily * days

        extra_kwh_custom = compute_extra_kwh(drawdown_scen)
        extra_cost_custom = extra_kwh_custom * tariff
        extra_co2_custom = extra_kwh_custom * emission_factor

        # Conservation benefit: if extraction is reduced by 20%
        saved_extraction_20pct = daily_vol_m3 * 0.20
        saved_kwh_annual = ((saved_extraction_20pct * 9.81 * total_dynamic_head_m) / (3600.0 * efficiency)) * days
        saved_cost_annual = saved_kwh_annual * tariff

        return {
            "daily_extraction_kl": round(daily_vol_m3, 2),
            "water_table_depth_mbgl": round(depth, 2),
            "delivery_head_friction_m": round(friction_head, 1),
            "total_dynamic_head_m": round(total_dynamic_head_m, 2),
            "pump_efficiency_assumed": round(efficiency, 2),
            "electricity_tariff_inr_per_kwh": round(tariff, 2),
            "grid_emission_factor_kg_co2_per_kwh": round(emission_factor, 3),
            "daily_energy_consumption_kwh": round(daily_kwh, 2),
            "annual_energy_consumption_kwh": round(annual_kwh, 1),
            "annual_electricity_cost_inr": round(annual_cost_inr, 2),
            "annual_carbon_footprint_kg_co2": round(annual_co2_kg, 1),
            "depletion_penalty": {
                "drawdown_scenario_m": round(drawdown_scen, 1),
                "additional_energy_kwh": round(extra_kwh_custom, 1),
                "additional_cost_inr": round(extra_cost_custom, 2),
                "additional_carbon_kg_co2": round(extra_co2_custom, 1),
                "benchmark_table": {
                    "drop_1m_inr": round(compute_extra_kwh(1.0) * tariff, 2),
                    "drop_3m_inr": round(compute_extra_kwh(3.0) * tariff, 2),
                    "drop_5m_inr": round(compute_extra_kwh(5.0) * tariff, 2),
                },
                "explanation": f"Lifting water against an additional {drawdown_scen:.1f} m of static head incurs +{extra_cost_custom:,.0f} INR/year in power tariffs."
            },
            "conservation_benefit_20pct": {
                "saved_annual_energy_kwh": round(saved_kwh_annual, 1),
                "saved_annual_cost_inr": round(saved_cost_annual, 2),
                "explanation": "A 20% demand reduction via aerators and smart metering saves substantial electrical expenditure."
            }
        }

    def assess_community_sustainability_index(
        self,
        community_population: int,
        borewell_count: int,
        avg_depth_mbgl: float,
        has_rwh: bool = True,
        daily_extraction_kl: Optional[float] = None,
        annual_harvesting_kl: Optional[float] = None
    ) -> Dict[str, Any]:
        """Assess quantitative sustainability indicators and structured intervention feasibility."""
        pop = max(1, int(community_population))
        wells = max(1, int(borewell_count))
        depth = max(1.0, float(avg_depth_mbgl))

        # Default standard CPHEEO daily demand if extraction not explicitly supplied
        standard_daily_demand_kl = (pop * PER_CAPITA_DAILY_WATER_L) / 1000.0
        daily_ext_kl = float(daily_extraction_kl) if daily_extraction_kl is not None and daily_extraction_kl > 0 else standard_daily_demand_kl
        annual_ext_kl = daily_ext_kl * 365.0

        per_capita_daily_lpcd = (daily_ext_kl * 1000.0) / pop
        avg_extraction_per_well_kl = daily_ext_kl / wells

        # Rainwater substitution ratio
        rwh_kl = float(annual_harvesting_kl) if annual_harvesting_kl is not None and annual_harvesting_kl > 0 else 0.0
        substitution_ratio_pct = (rwh_kl / annual_ext_kl) * 100.0 if annual_ext_kl > 0 else 0.0
        equiv_extraction_days = (rwh_kl / daily_ext_kl) if daily_ext_kl > 0 else 0.0

        # Transparent Individual Quantitative Indicators (Replacing unsupported 0-100 composite index)
        # Note on CPHEEO: 135 LPCD is the national urban domestic piped water supply design standard,
        # not a regulatory groundwater extraction cap or borewell extraction limit.
        status = "Quantitative Indicators Profile (Transparent Benchmarks)"
        alert_level = "LOW_STRESS" if depth <= 15.0 and per_capita_daily_lpcd <= 135.0 else ("MODERATE_STRESS" if depth <= 25.0 else "HIGH_STRESS")

        # Structured, Categorized Intervention Feasibility Recommendations
        interventions = [
            {
                "category": "Water Conservation & Demand Management",
                "recommendation": "Install aerators on domestic taps and individual sub-meters across residential blocks.",
                "reason": f"Current per-capita extraction is {per_capita_daily_lpcd:.1f} L/person/day (for comparison, CPHEEO piped domestic supply design benchmark is 135 LPCD).",
                "conditional_benefit": "Potential 15% to 25% reduction in daily borewell pumping volume.",
                "prerequisites": "RWA consensus on sub-metering and plumbing inspection.",
                "limitations": "Savings depend on resident compliance and leak repairs."
            },
            {
                "category": "Rainwater Harvesting & Rooftop Filtration",
                "recommendation": "Inspect the existing catchment and first-flush filter." if has_rwh else "Install dual-chamber desiltation pits with self-cleaning mesh before injection.",
                "reason": f"Estimated rooftop harvesting potential can substitute {substitution_ratio_pct:.1f}% of annual drafting ({equiv_extraction_days:.1f} equivalent days).",
                "conditional_benefit": "Reduces dependency on private commercial water tankers during monsoon and post-monsoon months.",
                "prerequisites": "Minimum roof terrace clean-catchment hygiene and first-flush diverters.",
                "limitations": "Rooftop capture does not guarantee uninterrupted summer availability without large on-site storage cisterns."
            },
            {
                "category": "Artificial Recharge Feasibility",
                "recommendation": "Conduct site infiltration testing before constructing deep recharge shafts.",
                "reason": f"Local water table is at {depth:.1f} m bgl in hard-rock granitic terrain.",
                "conditional_benefit": "Replenishes unconfined weathered zone and prevents localized cone-of-depression deepening.",
                "prerequisites": "Hydrogeological survey ensuring no shallow subsurface sewage or chemical contamination plumes.",
                "limitations": "Direct injection into fractured granitic bedrock is strictly prohibited without certified water-quality filtration."
            },
            {
                "category": "Staggered Pumping & Borewell Management",
                "recommendation": "Stagger pumping cycles with minimum 4-hour recovery intervals between adjacent wells.",
                "reason": f"Community operates {wells} borewells serving {pop} residents (average {avg_extraction_per_well_kl:.1f} kL/well/day assuming uniform yield).",
                "conditional_benefit": "Reduces dynamic drawdown cone interference and prevents dry-run pump burnout.",
                "prerequisites": "Automated cyclical timer relays and pressure cutoff switches.",
                "limitations": "Uniform extraction is an assumption; individual borewell yields depend on intersecting fracture strike."
            },
            {
                "category": "Alternative & Non-Potable Water Supply",
                "recommendation": "Utilize decentralized Sewage Treatment Plant (STP) treated water for toilet flushing and gardening.",
                "reason": "Gardening and landscaping consume 20-30% of total daily community extraction.",
                "conditional_benefit": "Substitutes fresh groundwater extraction with circular treated wastewater.",
                "prerequisites": "Dual-piping distribution plumbing and daily biological oxygen demand (BOD) monitoring.",
                "limitations": "Treated water must not be directed into artificial groundwater recharge pits."
            },
            {
                "category": "Monitoring & Telemetry Governance",
                "recommendation": "Install ultrasonic or hydrostatic water-level loggers in the deepest society borewell.",
                "reason": "Tracking static vs pumping water levels provides early warning of seasonal aquifer depletion.",
                "conditional_benefit": "Enables predictive tanker scheduling rather than crisis emergency procurement.",
                "prerequisites": "Accessible borewell cap with sensor entry sleeve.",
                "limitations": "Manual dip tapes provide point-in-time reference but cannot log dynamic drawdown recovery curves."
            }
        ]

        # Flat advice summary strings for simple consumption
        advice_strings = [f"[{i['category']}] {i['recommendation']} ({i['conditional_benefit']})" for i in interventions]
        if has_rwh:
            advice_strings.insert(0, "Inspect the existing catchment and first-flush filter.")
        else:
            advice_strings.insert(0, "Prioritise rooftop rainwater harvesting structures.")

        return {
            "community_population": pop,
            "borewell_count": wells,
            "water_table_depth_mbgl": depth,
            "has_rwh": has_rwh,
            "daily_demand_kl": round(standard_daily_demand_kl, 1),
            "actual_daily_extraction_kl": round(daily_ext_kl, 1),
            "annual_extraction_kl": round(annual_ext_kl, 1),
            "per_capita_daily_litres": round(per_capita_daily_lpcd, 1),
            "average_extraction_per_borewell_kl": round(avg_extraction_per_well_kl, 1),
            "annual_rwh_potential_kl": round(rwh_kl, 1),
            "collection_to_extraction_ratio_pct": round(substitution_ratio_pct, 1),
            "equivalent_extraction_days": round(equiv_extraction_days, 1),
            "sustainability_score_0_100": None,  # Excluded: unvalidated composite weights removed in favor of transparent individual indicators
            "status": status,
            "alert_level": alert_level,
            "quantitative_indicators": {
                "per_capita_extraction_lpcd": round(per_capita_daily_lpcd, 1),
                "piped_supply_design_ref_lpcd": PER_CAPITA_DAILY_WATER_L,
                "rwh_substitution_ratio_pct": round(substitution_ratio_pct, 1),
                "static_water_table_mbgl": depth,
                "residents_per_borewell": round(pop / wells, 1),
            },
            "recommendations": advice_strings,
            "structured_interventions": interventions,
            "assumptions_disclosure": [
                "The CPHEEO 135 LPCD benchmark is a national urban domestic piped water supply design reference (CPHEEO Manual on Water Supply and Treatment, 1999/2021), not a statutory or hydrogeological groundwater extraction cap.",
                "Community metrics are presented through unweighted transparent individual quantitative indicators; composite 0-100 scores are excluded to prevent arbitrary weighting bias.",
                "Equal distribution of pumping volume across all borewells is a computational baseline assumption.",
                "Equivalent extraction days represents volumetric equivalence, not guaranteed uninterrupted supply during dry season.",
                "Artificial recharge requires site-specific hydrogeological and water-quality clearance."
            ]
        }
