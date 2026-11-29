/**
 * JalDrishti — Centralized Typed API Client.
 *
 * Connects the React/Vite frontend to the FastAPI backend at http://127.0.0.1:8000/api.
 * Provides strongly typed interfaces for all 18 endpoints across the 6 intelligence modules.
 * Strictly avoids silent fallback to fabricated data; exposes explicit loading, error, and empty states.
 */

const API_BASE_URL = ((import.meta as any).env?.VITE_API_BASE_URL as string) || 'http://127.0.0.1:8000/api';

// ============================================================================
// Types & Interfaces
// ============================================================================

export interface BackendHealth {
  status: string;
  service: string;
  version: string;
  frozen_ml_version: string;
  verified_stations_count: number;
  supported_horizons: string[];
  supported_languages: string[];
  portals: string[];
}

export interface GeoJsonStationProperties {
  station_key: string;
  station_id: string;
  name: string;
  network: 'telemetry' | 'manual' | 'unmonitored';
  is_unmonitored?: boolean;
  latitude: number;
  longitude: number;
  district: string;
  mandal: string;
  station_role: string;
  spatial_group: string | null;
  ward_ids_2018: string;
  zone_ids_2018: string;
  measurement_reference: string;
  unit: string;
  verification_limitations: string[];
  latest_observation: {
    timestamp: string | null;
    value: number | null;
    age_days: number | null;
    freshness_status: 'fresh' | 'stale' | 'dormant' | 'no_data';
    record_count: number;
    mean_level: number | null;
    trend_slope_m_per_year: number | null;
  };
  forecast_metadata: {
    supported_horizons: number[];
    horizon_unit: string;
    approved_model: string;
    version: string;
    interval_widths_m: Record<string, number>;
  };
  disclaimer: string;
}

export interface GeoJsonStationFeature {
  type: 'Feature';
  geometry: {
    type: 'Point';
    coordinates: [number, number]; // [lon, lat]
  };
  properties: GeoJsonStationProperties;
}

export interface GeoJsonStationCollection {
  type: 'FeatureCollection';
  metadata: {
    total_stations: number;
    telemetry_count: number;
    manual_count: number;
  };
  features: GeoJsonStationFeature[];
}

export interface StationForecastResponse {
  station_key: string;
  station_name: string;
  network: string;
  is_unmonitored?: boolean;
  ward_name?: string;
  mandal?: string;
  latitude: number;
  longitude: number;
  horizon: string;
  origin_timestamp: string;
  target_timestamp: string;
  latest_observation_time?: string;
  observation_age_today_days?: number;
  data_age_days?: number | null;
  measurement_type?: string;
  reference_datum?: string;
  datum_note?: string;
  current_value: number | null;
  predicted_delta_m: number | null;
  predicted_level_m: number | null;
  persistence_level_m?: number | null;
  units: string;
  label_terminology: string;
  uncertainty: {
    confidence_level: number;
    interval_lower: number;
    interval_upper: number;
    interval_width: number;
    calibration_method: string;
    hw_80?: number;
    hw_90?: number;
  } | null;
  directional_classification: {
    predicted_class: string;
    probabilities: Record<string, number>;
    threshold_m: number;
    model_name?: string;
  } | null;
  significant_change_detection: {
    event_detected: boolean | null;
    event_probability: number | null;
    delta_magnitude_m: number;
    event_threshold_tau_m: number;
    model_name?: string;
    status?: string;
  } | null;
  advisory: {
    status: 'ACTIVE' | 'SUPPRESSED' | 'WITHHELD';
    message: string;
    alert_level: 'INFO' | 'WARNING' | 'ALERT';
  };
  reliability_flags: string[];
  xai_explanation?: {
    forecasting_rule: string;
    drivers: Array<{
      factor: string;
      contribution_pct: number;
      direction: 'decline' | 'recharge' | 'neutral';
    }>;
  };
  model_metadata: {
    engine_version: string;
    numerical_algorithm: string;
    directional_algorithm?: string;
    event_detector_algorithm?: string;
    event_detector_status?: string;
    conformal_coverage_target: number;
    is_spatial_advisory_enabled: boolean;
    training_samples?: number;
    feature_count?: number;
  };
}

export interface StationHistoryObservation {
  timestamp: string;
  value: number;
}

export interface StationHistoryResponse {
  station_key: string;
  network: string;
  unit: string;
  observation_count: number;
  observations: StationHistoryObservation[];
}

export interface CoverageGapsResponse {
  summary: {
    total_wards: number;
    wards_with_telemetry: number;
    wards_with_manual: number;
    wards_with_both: number;
    wards_with_telemetry_only: number;
    wards_with_manual_only: number;
    wards_unmonitored: number;
    critical_blindspots_gt_3km: number;
    peripheral_gaps_1_5_to_3km: number;
    monitored_within_1_5km: number;
    urban_rain_gauges_inside_ghmc: number;
  };
  geojson: any;
}

export interface SpatialInterpolationResponse {
  manual_depth_mbgl: any;
  telemetry_signed_level_m: any;
  scientific_verdict: {
    interpolation_approved: boolean;
    reasons: string[];
    operational_directive: string;
  };
}

export interface SimulationRequest {
  scenario_id: string;
  scenario_type: string;
  name: string;
  description: string;
  duration_months: number;
  parameters: Record<string, any>;
}

export interface SimulationResponse {
  scenario_id: string;
  scenario_type: string;
  name: string;
  duration_months: number;
  explanation: string;
  hydrological_summary: {
    baseline_rainfall_mm: number;
    scenario_rainfall_mm: number;
    rainfall_change_pct?: number;
    baseline_recharge_mm: number;
    scenario_natural_recharge_mm?: number;
    scenario_artificial_recharge_mm?: number;
    scenario_total_recharge_mm?: number;
    scenario_recharge_mm?: number;
    baseline_draft_mm: number;
    scenario_draft_mm: number;
    extraction_surge_pct?: number;
    effective_impervious_fraction?: number;
    specific_yield_applied?: number;
    baseline_water_change_m?: number;
    scenario_water_change_m?: number;
    average_net_drawdown_m: number;
    peak_localized_drawdown_m: number;
    sensitivity_envelope_m?: {
      drawdown_sy_0_015_fractured: number;
      drawdown_sy_0_025_weathered: number;
      drawdown_sy_0_035_alluvial: number;
    };
  };
  sensor_network_state: {
    total_registered_stations?: number;
    telemetry_stations_count?: number;
    manual_stations_count?: number;
    active_stations_count: number;
    active_telemetry_count?: number;
    active_manual_count?: number;
    removed_stations: string[];
    added_stations: string[];
    observability_status?: string;
  };
  station_impacts_count: number;
  station_impacts: Array<{
    station_key: string;
    station_name: string;
    network: string;
    latitude: number;
    longitude: number;
    baseline_water_delta_m: number;
    scenario_water_delta_m: number;
    net_impact_drawdown_m: number;
    stress_severity: 'High' | 'Moderate' | 'Low';
    is_active_in_scenario?: boolean;
  }>;
  recommendations: string[];
  evidence_limitations: string[];
}

export interface VulnerabilityIndicatorsResponse {
  metadata: any;
  indicators: Array<{
    ward_id: string;
    ward_name: string;
    confirmed_evidence: { coverage_class: string; telemetry_stations_count: number; manual_stations_count: number };
    modeled_estimates: { spatial_interpolation_note: string };
  }>;
}

export interface LocationAquiferResponse {
  station_key?: string;
  station_name: string;
  district: string;
  mandal: string;
  ward_name: string;
  zone_name: string;
  coordinates: { latitude: number; longitude: number };
  geographical_area: string;
  source_report: string;
  publisher: string;
  assessment_year: string;
  citation: string;
  geographical_resolution: string;
  is_regional: boolean;
  aquifer_system: string;
  geological_profile: string;
  fracture_depth_range: string;
  transmissivity_m2_per_day: string;
  extraction_stage: string;
  recharge_mechanism: string;
  management_advice: string;
  evidence_limitations: string;
  specific_yield_assumptions: string;
}

export interface AquiferIntelligenceResponse {
  cgwb_reference: string;
  geology: string;
  hydrogeology: {
    granite_weathered_sy: number;
    granite_fractured_sy: number;
    transmissivity_m2_day: string;
    weathered_zone_depth_m: string;
  };
  policy_directive: string;
}

export interface SensorRecommendationsResponse {
  type: 'FeatureCollection';
  metadata: {
    total_recommendations: number;
    telemetry_piezometers_recommended: number;
    manual_calibration_wells_recommended: number;
    urban_rain_gauges_recommended: number;
    disclaimer: string;
  };
  features: Array<{
    type: 'Feature';
    geometry: { type: 'Point'; coordinates: [number, number] };
    properties: {
      recommendation_id: string;
      sensor_type: string;
      priority: string;
      ward_name?: string;
      zone_focus?: string;
      latitude: number;
      longitude: number;
      rationale: string;
      verification_status: string;
    };
  }>;
}

export interface RWHPotentialRequest {
  rooftop_area_sqm: number;
  runoff_coefficient?: number;
  annual_rainfall_mm?: number;
  collection_efficiency?: number;
  tanker_cost_inr?: number;
  tanker_capacity_litres?: number;
}

export interface RWHPotentialResponse {
  rooftop_area_sqm: number;
  annual_rainfall_mm: number;
  runoff_coefficient: number;
  collection_efficiency?: number;
  gross_rooftop_runoff_litres?: number;
  collection_losses_litres?: number;
  annual_harvesting_potential_litres: number;
  annual_harvesting_potential_kl: number;
  seasonal_breakdown_litres: {
    monsoon_jun_sep: number;
    post_monsoon_oct_nov: number;
    dry_season_dec_may: number;
  };
  economic_impact: {
    tanker_capacity_litres?: number;
    equivalent_5kl_tankers_saved: number;
    private_tanker_tariff_inr?: number;
    avoided_cost_govt_tariff_inr: number;
    avoided_cost_private_tanker_inr: number;
  };
  engineering_recommendation: {
    recharge_pit_volume_cum: number;
    injection_bore_depth_m?: number | null;
    recommended_desiltation_frequency: string;
    note?: string;
  };
}

export interface PumpingEnergyRequest {
  daily_extraction_kl: number;
  water_table_depth_mbgl: number;
  pump_efficiency?: number;
  delivery_head_friction_m?: number;
  electricity_tariff_inr?: number;
  grid_emission_factor?: number;
  drawdown_scenario_m?: number;
}

export interface PumpingEnergyResponse {
  daily_extraction_kl: number;
  water_table_depth_mbgl?: number;
  current_water_depth_mbgl?: number;
  delivery_head_friction_m?: number;
  total_dynamic_head_m: number;
  pump_efficiency_assumed: number;
  electricity_tariff_inr_per_kwh?: number;
  grid_emission_factor_kg_co2_per_kwh?: number;
  daily_energy_consumption_kwh: number;
  annual_energy_consumption_kwh: number;
  annual_electricity_cost_inr: number | {
    domestic_rate: number;
    commercial_rate: number;
  };
  annual_carbon_footprint_kg_co2?: number;
  carbon_footprint_kg_co2_yr?: number;
  depletion_penalty: {
    drawdown_scenario_m?: number;
    additional_energy_kwh?: number;
    additional_cost_inr?: number;
    additional_carbon_kg_co2?: number;
    additional_cost_per_5m_drawdown_inr?: number;
    benchmark_table?: Record<string, number>;
    explanation: string;
  };
  conservation_benefit_20pct?: {
    saved_annual_energy_kwh: number;
    saved_annual_cost_inr: number;
    explanation: string;
  };
}

export interface ColonySustainabilityRequest {
  community_population: number;
  borewell_count: number;
  avg_depth_mbgl: number;
  has_rwh?: boolean;
  daily_extraction_kl?: number;
  annual_harvesting_kl?: number;
}

export interface ColonySustainabilityResponse {
  community_population: number;
  borewell_count?: number;
  water_table_depth_mbgl?: number;
  has_rwh?: boolean;
  daily_demand_kl: number;
  actual_daily_extraction_kl?: number;
  annual_extraction_kl?: number;
  per_capita_daily_litres?: number;
  average_extraction_per_borewell_kl?: number;
  annual_rwh_potential_kl?: number;
  collection_to_extraction_ratio_pct?: number;
  equivalent_extraction_days?: number;
  sustainability_score_0_100: number | null;
  status: string;
  alert_level: string | null;
  score_breakdown: any;
  recommendations: string[];
  structured_interventions?: Array<{
    category: string;
    recommendation: string;
    reason: string;
    conditional_benefit: string;
    prerequisites: string;
    limitations: string;
  }>;
  assumptions_disclosure?: string[];
}

export interface IncidentReportSubmission {
  report_id: string;
  reporter_type: string;
  locality: string;
  incident_type: string;
  description: string;
  latitude?: number;
  longitude?: number;
}

export interface IncidentReportRecord {
  report_id: string;
  created_at: string;
  reporter_type: string;
  locality: string;
  latitude: number | null;
  longitude: number | null;
  incident_type: string;
  description: string;
  status: string;
  verification_count: number;
}

export interface CommunityBulletin {
  id: string;
  category: string;
  severity: string;
  title: string;
  summary: string;
  action: string;
}

export interface CommunityAdvisoriesResponse {
  bulletin_date: string;
  language: string;
  region: string;
  bulletin_count: number;
  bulletins: CommunityBulletin[];
}

// ============================================================================
// API Methods
// ============================================================================

async function fetchJson<T>(endpoint: string, options?: RequestInit): Promise<T> {
  const url = `${API_BASE_URL}${endpoint}`;
  const resp = await fetch(url, {
    headers: {
      'Content-Type': 'application/json',
      ...options?.headers,
    },
    ...options,
  });

  if (!resp.ok) {
    let errorDetail = resp.statusText;
    try {
      const errJson = await resp.json();
      errorDetail = errJson.detail || JSON.stringify(errJson);
    } catch {
      // ignore
    }
    throw new Error(`API Error [${resp.status}]: ${errorDetail}`);
  }

  return resp.json();
}

export const api = {
  getBenchmarks: () => fetchJson<Array<{horizon:string; mae:number; rmse:number; coverage:number}>>("/benchmarks/persistence"),
  // System Health
  getHealth: () => fetchJson<BackendHealth>('/health'),

  // GIS & Monitoring
  getStations: (network?: 'telemetry' | 'manual') =>
    fetchJson<GeoJsonStationCollection>(`/gis/stations${network ? `?network=${network}` : ''}`),
  getCoverageGaps: (bufferKm: number = 2.0) =>
    fetchJson<CoverageGapsResponse>(`/gis/coverage-gaps?buffer_km=${bufferKm}`),
  getSpatialInterpolation: () =>
    fetchJson<SpatialInterpolationResponse>('/gis/spatial-interpolation'),
  getAquiferByLocation: (params: { station_key?: string; lat?: number; lon?: number; district?: string; mandal?: string }) => {
    const q = new URLSearchParams();
    if (params.station_key) q.set('station_key', params.station_key);
    if (params.lat !== undefined) q.set('lat', params.lat.toString());
    if (params.lon !== undefined) q.set('lon', params.lon.toString());
    if (params.district) q.set('district', params.district);
    if (params.mandal) q.set('mandal', params.mandal);
    return fetchJson<LocationAquiferResponse>(`/gis/aquifer-by-location?${q.toString()}`);
  },

  // Forecasting
  getForecast: (stationKey: string, horizon: string = '24h', origin?: string) =>
    fetchJson<StationForecastResponse>(
      `/forecasts/${encodeURIComponent(stationKey)}?horizon=${horizon}${origin ? `&origin=${encodeURIComponent(origin)}` : ''}`
    ),
  getStationHistory: (stationKey: string, limit: number = 100, through?: string) =>
    fetchJson<StationHistoryResponse>(
      `/forecasts/history/${encodeURIComponent(stationKey)}?limit=${limit}${through ? `&through=${encodeURIComponent(through)}` : ""}`
    ),

  // Simulation
  getPredefinedScenarios: () =>
    fetchJson<any[]>('/simulation/predefined-scenarios'),
  runSimulation: (req: SimulationRequest) =>
    fetchJson<SimulationResponse>('/simulation/run', {
      method: 'POST',
      body: JSON.stringify(req),
    }),

  // Vulnerability & Early Warning
  getVulnerabilityIndicators: () =>
    fetchJson<VulnerabilityIndicatorsResponse>('/vulnerability/indicators'),
  getAquiferIntelligence: () =>
    fetchJson<AquiferIntelligenceResponse>('/vulnerability/aquifers'),
  getSensorRecommendations: (maxRecs: number = 15) =>
    fetchJson<SensorRecommendationsResponse>(
      `/vulnerability/sensor-recommendations?max_recommendations=${maxRecs}`
    ),
  getRemovalRestorationExperiment: () =>
    fetchJson<any>('/vulnerability/removal-restoration-experiment'),

  // Sustainability & Economics
  calculateRWH: (req: RWHPotentialRequest) =>
    fetchJson<RWHPotentialResponse>('/sustainability/rwh-potential', {
      method: 'POST',
      body: JSON.stringify(req),
    }),
  calculatePumpingEnergy: (req: PumpingEnergyRequest) =>
    fetchJson<PumpingEnergyResponse>('/sustainability/pumping-energy', {
      method: 'POST',
      body: JSON.stringify(req),
    }),
  assessColonySustainability: (req: ColonySustainabilityRequest) =>
    fetchJson<ColonySustainabilityResponse>('/sustainability/colony-index', {
      method: 'POST',
      body: JSON.stringify(req),
    }),

  // Community & Incidents
  submitIncident: (req: IncidentReportSubmission) =>
    fetchJson<{ report_id: string; status: string; locality: string; message: string }>(
      '/community/incidents',
      {
        method: 'POST',
        body: JSON.stringify(req),
      }
    ),
  getIncidents: (locality?: string, limit: number = 50) =>
    fetchJson<IncidentReportRecord[]>(
      `/community/incidents?limit=${limit}${locality ? `&locality=${encodeURIComponent(locality)}` : ''}`
    ),
  getCommunityAdvisories: (lang: string = 'en') =>
    fetchJson<CommunityAdvisoriesResponse>(`/community/advisories?lang=${lang}`),

  // Translation
  translate: (text: string, targetLang: string = 'te') =>
    fetchJson<{ text: string; language: string; source: string; human_review_required?: boolean }>(
      `/translation/translate?text=${encodeURIComponent(text)}&target_lang=${targetLang}`
    ),
};
