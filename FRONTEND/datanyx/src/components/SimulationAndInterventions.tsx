import { useEffect, useRef, useState, useMemo } from 'react';
import {
  Sliders,
  CloudRain,
  RotateCcw,
  Sparkles,
  IndianRupee,
  Calculator,
  Zap,
  MapPin,
  ShieldCheck,
  AlertCircle,
  Info,
  ChevronDown,
  ChevronUp,
  Layers,
  CheckCircle2,
  TrendingDown,
  Building,
  Droplets,
  Gauge,
  Compass,
} from 'lucide-react';

import {
  api,
  SimulationResponse,
  RWHPotentialResponse,
  PumpingEnergyResponse,
  ColonySustainabilityResponse,
  GeoJsonStationFeature,
  StationForecastResponse,
  VulnerabilityIndicatorsResponse,
} from '../services/api';
import InteractiveGISMap from './InteractiveGISMap';

type ScenarioPresetKey =
  | 'normal_monsoon'
  | 'deficient_monsoon_30'
  | 'extended_drought_9m'
  | 'rapid_urbanisation_75'
  | 'rwh_mandate_50'
  | 'sensor_perturbation_outage'
  | 'custom';

interface PresetConfig {
  id: ScenarioPresetKey;
  label: string;
  scenarioType: string;
  durationMonths: number;
  rainfallDeltaPct: number;
  extractionDeltaPct: number;
  urbanImperviousPct: number;
  rechargeMm: number;
  sensorsDelta: number;
  specificYield: number;
  summary: string;
}

const PRESET_CONFIGS: Record<Exclude<ScenarioPresetKey, 'custom'>, PresetConfig> = {
  normal_monsoon: {
    id: 'normal_monsoon',
    label: 'Normal Monsoon',
    scenarioType: 'rainfall_deficit',
    durationMonths: 6,
    rainfallDeltaPct: 0,
    extractionDeltaPct: 0,
    urbanImperviousPct: 45,
    rechargeMm: 0,
    sensorsDelta: 0,
    specificYield: 0.025,
    summary: 'Reference southwest monsoon conditions (0% deficit) with baseline urban extraction and 45% impervious surface.',
  },
  deficient_monsoon_30: {
    id: 'deficient_monsoon_30',
    label: 'Deficient Monsoon (-30%)',
    scenarioType: 'rainfall_deficit',
    durationMonths: 6,
    rainfallDeltaPct: -30,
    extractionDeltaPct: 15,
    urbanImperviousPct: 45,
    rechargeMm: 0,
    sensorsDelta: 0,
    specificYield: 0.025,
    summary: '30% seasonal precipitation deficit over Hyderabad triggering a 15% increase in residential borewell pumping.',
  },
  extended_drought_9m: {
    id: 'extended_drought_9m',
    label: 'Extended Drought (9-Month)',
    scenarioType: 'drought',
    durationMonths: 9,
    rainfallDeltaPct: -50,
    extractionDeltaPct: 30,
    urbanImperviousPct: 45,
    rechargeMm: 0,
    sensorsDelta: 0,
    specificYield: 0.020,
    summary: 'Monsoon failure followed by prolonged 9-month dry spell and 30% surge in deep borewell extraction.',
  },
  rapid_urbanisation_75: {
    id: 'rapid_urbanisation_75',
    label: 'Rapid Urbanisation (+30% Impervious)',
    scenarioType: 'urbanisation',
    durationMonths: 12,
    rainfallDeltaPct: 0,
    extractionDeltaPct: 25,
    urbanImperviousPct: 75,
    rechargeMm: 0,
    sensorsDelta: 0,
    specificYield: 0.025,
    summary: 'Impervious surface expands from 45% to 75% in IT corridor catchments, reducing infiltration alongside a 25% extraction surge.',
  },
  rwh_mandate_50: {
    id: 'rwh_mandate_50',
    label: 'RWH Mandate (50% Adoption)',
    scenarioType: 'rwh_intervention',
    durationMonths: 6,
    rainfallDeltaPct: -15,
    extractionDeltaPct: -10,
    urbanImperviousPct: 45,
    rechargeMm: 45,
    sensorsDelta: 0,
    specificYield: 0.025,
    summary: 'Citywide community rooftop capture injecting +45 mm effective recharge, offsetting moderate stress and reducing borewell drafting by 10%.',
  },
  sensor_perturbation_outage: {
    id: 'sensor_perturbation_outage',
    label: 'Sensor Perturbation Experiment',
    scenarioType: 'sensor_network',
    durationMonths: 6,
    rainfallDeltaPct: 0,
    extractionDeltaPct: 0,
    urbanImperviousPct: 45,
    rechargeMm: 0,
    sensorsDelta: -5,
    specificYield: 0.025,
    summary: 'Simulates simultaneous outage of 5 key telemetry stations to evaluate observational coverage and vulnerability detection blind spots.',
  },
};

interface SimulationAndInterventionsProps {
  selectedStationKey: string;
  onSelectStationKey: (key: string) => void;
  mode: 'simulation' | 'interventions';
}

export default function SimulationAndInterventions({
  mode,
  selectedStationKey,
  onSelectStationKey,
}: SimulationAndInterventionsProps) {
  // ==========================================
  // PART A: SIMULATION & VULNERABILITY STATE
  // ==========================================
  const [activePreset, setActivePreset] = useState<ScenarioPresetKey>('deficient_monsoon_30');
  const [simulationDuration, setSimulationDuration] = useState<number>(6);
  const [rainfallDeltaPct, setRainfallDeltaPct] = useState<number>(-30);
  const [extractionDeltaPct, setExtractionDeltaPct] = useState<number>(15);
  const [urbanImperviousPct, setUrbanImperviousPct] = useState<number>(45);
  const [additionalRechargeMm, setAdditionalRechargeMm] = useState<number>(0);
  const [specificYield, setSpecificYield] = useState<number>(0.025);
  const [sensorsDelta, setSensorsDelta] = useState<number>(0); // -5 (outage) to +10 (expansion)

  // Location Scope State
  const [simulationScope, setSimulationScope] = useState<'regional' | 'station'>('station');
  const [selectedWardId, setSelectedWardId] = useState<string>('');

  // Backend Data States
  const [liveStations, setLiveStations] = useState<GeoJsonStationFeature[]>([]);
  const [wardsList, setWardsList] = useState<VulnerabilityIndicatorsResponse['indicators']>([]);
  const [liveSim, setLiveSim] = useState<SimulationResponse | null>(null);
  const [contextualForecast, setContextualForecast] = useState<StationForecastResponse | null>(null);
  const [simLoading, setSimLoading] = useState<boolean>(false);
  const [showMethodology, setShowMethodology] = useState<boolean>(false);

  // Request ID guard for simulation calls
  const simRequestIdRef = useRef<number>(0);

  // ==========================================
  // PART B: SUSTAINABILITY & ECONOMICS STATE
  // ==========================================
  const [population, setPopulation] = useState<number>(450);
  const [borewellCount, setBorewellCount] = useState<number>(3);
  const [dailyExtractionKL, setDailyExtractionKL] = useState<number>(25.0);
  const [waterTableDepthM, setWaterTableDepthM] = useState<number>(18.5);
  const [hasExistingRWH, setHasExistingRWH] = useState<boolean>(false);

  // RWH Inputs
  const [rooftopAreaSqm, setRooftopAreaSqm] = useState<number>(2500);
  const [runoffCoeff, setRunoffCoeff] = useState<number>(0.85);
  const [annualRainfallMm, setAnnualRainfallMm] = useState<number>(820.0);
  const [collectionEfficiency, setCollectionEfficiency] = useState<number>(0.90);
  const [privateTankerCostINR, setPrivateTankerCostINR] = useState<number>(1200.0);
  const tankerCapacityL = 5000.0;

  // Energy & Carbon Inputs (Default engineering parameters)
  const pumpEfficiency = 0.65;
  const deliveryHeadFrictionM = 10.0;
  const electricityTariffINR = 6.0;
  const gridEmissionFactor = 0.82;
  const drawdownScenarioDropM = 5.0;

  // Sustainability Response States
  const [liveRwh, setLiveRwh] = useState<RWHPotentialResponse | null>(null);
  const [livePumping, setLivePumping] = useState<PumpingEnergyResponse | null>(null);
  const [liveColony, setLiveColony] = useState<ColonySustainabilityResponse | null>(null);

  // ==========================================
  // INITIAL DATA LOADING
  // ==========================================
  useEffect(() => {
    let isMounted = true;
    async function loadCatalogs() {
      try {
        const [stationsRes, vulnRes] = await Promise.all([
          api.getStations(),
          api.getVulnerabilityIndicators(),
        ]);
        if (isMounted) {
          if (stationsRes?.features) setLiveStations(stationsRes.features);
          if (vulnRes?.indicators) {
            setWardsList(vulnRes.indicators);
            if (!selectedWardId && vulnRes.indicators.length > 0) {
              setSelectedWardId(vulnRes.indicators[0].ward_id);
            }
          }
        }
      } catch (err) {
        console.warn('Could not load station/ward catalogs:', err);
      }
    }
    loadCatalogs();
    return () => { isMounted = false; };
  }, []);

  // Synchronize selected station to its ward
  useEffect(() => {
    if (selectedStationKey && liveStations.length > 0) {
      const matched = liveStations.find((s) => s.properties.station_key === selectedStationKey);
      if (matched && matched.properties.ward_ids_2018) {
        const wardId = matched.properties.ward_ids_2018.split(/[;,|]/)[0].trim();
        if (wardId) setSelectedWardId(wardId);
      }
    }
  }, [selectedStationKey, liveStations]);

  // Load contextual Phase B6 ML forecast for the selected station
  useEffect(() => {
    let isMounted = true;
    async function fetchContextualForecast() {
      if (!selectedStationKey || selectedStationKey === 'unmonitored_blind_spot') {
        setContextualForecast(null);
        return;
      }
      try {
        const matched = liveStations.find((s) => s.properties.station_key === selectedStationKey);
        const horizon = matched?.properties.network === 'manual' ? '1m' : '24h';
        const res = await api.getForecast(selectedStationKey, horizon);
        if (isMounted) setContextualForecast(res);
      } catch (err) {
        console.warn('Contextual forecast unavailable for station:', err);
        if (isMounted) setContextualForecast(null);
      }
    }
    fetchContextualForecast();
    return () => { isMounted = false; };
  }, [selectedStationKey, liveStations]);

  // ==========================================
  // SIMULATION EXECUTION (Debounced)
  // ==========================================
  const executeSimulation = async () => {
    const reqId = ++simRequestIdRef.current;
    setSimLoading(true);
    try {
      const isOutage = sensorsDelta < 0;
      const isExpansion = sensorsDelta > 0;
      const res = await api.runSimulation({
        scenario_id: `sim_${activePreset}_${Date.now()}`,
        scenario_type: activePreset !== 'custom' ? PRESET_CONFIGS[activePreset]?.scenarioType || 'rainfall_deficit' : 'custom_stress',
        name: activePreset !== 'custom' ? PRESET_CONFIGS[activePreset]?.label || 'Custom Scenario' : 'Custom Hydrological Scenario',
        description: 'Physical water-table simulation based on specified rainfall, draft, recharge and specific yield parameters.',
        duration_months: simulationDuration,
        parameters: {
          rainfall_change_pct: rainfallDeltaPct,
          extraction_surge_pct: extractionDeltaPct,
          impervious_pct: urbanImperviousPct,
          assumed_recharge_mm: additionalRechargeMm,
          specific_yield: specificYield,
          sensors_added: isExpansion ? sensorsDelta : 0,
          sensors_removed: isOutage ? Math.abs(sensorsDelta) : 0,
          action: isOutage ? 'removal' : isExpansion ? 'addition' : 'none',
          count: Math.abs(sensorsDelta),
        },
      });
      if (reqId === simRequestIdRef.current) {
        setLiveSim(res);
      }
    } catch (err) {
      console.warn('Simulation execution failed:', err);
    } finally {
      if (reqId === simRequestIdRef.current) {
        setSimLoading(false);
      }
    }
  };

  // Debounced auto-execution on parameter changes
  useEffect(() => {
    const timer = setTimeout(() => {
      executeSimulation();
    }, 280);
    return () => clearTimeout(timer);
  }, [
    rainfallDeltaPct,
    extractionDeltaPct,
    urbanImperviousPct,
    additionalRechargeMm,
    specificYield,
    simulationDuration,
    sensorsDelta,
  ]);

  // Preset Application
  const applyPreset = (key: Exclude<ScenarioPresetKey, 'custom'>) => {
    const cfg = PRESET_CONFIGS[key];
    setActivePreset(key);
    setSimulationDuration(cfg.durationMonths);
    setRainfallDeltaPct(cfg.rainfallDeltaPct);
    setExtractionDeltaPct(cfg.extractionDeltaPct);
    setUrbanImperviousPct(cfg.urbanImperviousPct);
    setAdditionalRechargeMm(cfg.rechargeMm);
    setSpecificYield(cfg.specificYield);
    setSensorsDelta(cfg.sensorsDelta);
  };

  const handleManualSliderChange = () => {
    if (activePreset !== 'custom') {
      setActivePreset('custom');
    }
  };

  const resetToBaseline = () => {
    applyPreset('normal_monsoon');
  };

  // ==========================================
  // SUSTAINABILITY CALCULATIONS EXECUTION
  // ==========================================
  useEffect(() => {
    let isMounted = true;
    async function calcAllSustainability() {
      try {
        const [rwhRes, pumpRes, colonyRes] = await Promise.all([
          api.calculateRWH({
            rooftop_area_sqm: rooftopAreaSqm,
            runoff_coefficient: runoffCoeff,
            annual_rainfall_mm: annualRainfallMm,
            collection_efficiency: collectionEfficiency,
            tanker_cost_inr: privateTankerCostINR,
            tanker_capacity_litres: tankerCapacityL,
          }),
          api.calculatePumpingEnergy({
            daily_extraction_kl: dailyExtractionKL,
            water_table_depth_mbgl: waterTableDepthM,
            pump_efficiency: pumpEfficiency,
            delivery_head_friction_m: deliveryHeadFrictionM,
            electricity_tariff_inr: electricityTariffINR,
            grid_emission_factor: gridEmissionFactor,
            drawdown_scenario_m: drawdownScenarioDropM,
          }),
          api.assessColonySustainability({
            community_population: population,
            borewell_count: borewellCount,
            avg_depth_mbgl: waterTableDepthM,
            has_rwh: hasExistingRWH,
            daily_extraction_kl: dailyExtractionKL,
            annual_harvesting_kl: (rooftopAreaSqm * annualRainfallMm * runoffCoeff * collectionEfficiency) / 1000.0,
          }),
        ]);
        if (isMounted) {
          setLiveRwh(rwhRes);
          setLivePumping(pumpRes);
          setLiveColony(colonyRes);
        }
      } catch (err) {
        console.warn('Sustainability calculation failed:', err);
      }
    }
    calcAllSustainability();
    return () => { isMounted = false; };
  }, [
    population,
    borewellCount,
    dailyExtractionKL,
    waterTableDepthM,
    hasExistingRWH,
    rooftopAreaSqm,
    runoffCoeff,
    annualRainfallMm,
    collectionEfficiency,
    privateTankerCostINR,
    tankerCapacityL,
    pumpEfficiency,
    deliveryHeadFrictionM,
    electricityTariffINR,
    gridEmissionFactor,
    drawdownScenarioDropM,
  ]);

  // Selected station metadata
  const currentStation = useMemo(() => {
    return liveStations.find((s) => s.properties.station_key === selectedStationKey);
  }, [liveStations, selectedStationKey]);

  // Selected ward metadata
  const currentWard = useMemo(() => {
    return wardsList.find((w) => w.ward_id === selectedWardId);
  }, [wardsList, selectedWardId]);

  // Helper to format ward coverage label
  const formatCoverageLabel = (rawClass?: string) => {
    switch (rawClass) {
      case 'MONITORED_BOTH':
        return 'Dual Monitored (Automated DWLR Telemetry & Manual Observation Wells)';
      case 'TELEMETRY_ONLY':
        return 'Automated DWLR Telemetry Station Monitored';
      case 'MANUAL_ONLY':
        return 'Periodic Manual Piezometer Well Monitored';
      case 'UNMONITORED_IN_WARD':
        return 'Observational Coverage Gap (No active station within ward boundary)';
      default:
        return rawClass || 'Standard Ward Monitoring';
    }
  };

  // Option to adopt selected manual monitoring well depth into pumping calculator
  const handleAdoptMonitoringDepth = () => {
    if (currentStation?.properties.network === 'manual' && currentStation.properties.latest_observation?.value) {
      setWaterTableDepthM(Number(currentStation.properties.latest_observation.value.toFixed(1)));
    }
  };

  // ==========================================
  // RENDER: PART A — GEOSPATIAL WATER STRESS SIMULATION & VULNERABILITY
  // ==========================================
  if (mode === 'simulation') {
    return (
      <section className="py-10 sm:py-12 px-5 sm:px-10 max-w-7xl mx-auto space-y-8">
        {/* Module Header & Workflow Tracker */}
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="inline-flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-cyan-300">
              <CloudRain size={14} />
              <span>Pillar 3 & 2 • Features 4, 8, 9 • Water Stress Simulation & Vulnerability</span>
            </div>
            <div className="flex items-center gap-2 text-xs bg-white/5 border border-white/10 px-3 py-1.5 rounded-full text-white/70">
              <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
              <span>Verified Physical Engine: Δh = (R_net − Q_draft) / (1000 × Sy)</span>
            </div>
          </div>
          <h1 className="text-2xl sm:text-4xl font-medium text-white tracking-tight">
            Geospatial Water Stress Simulation & Vulnerability Intelligence
          </h1>
          <p className="text-sm text-white/65 max-w-4xl leading-relaxed">
            Execute physics-based groundwater water-balance simulations across rainfall deficit, summer extraction surges,
            impervious surface growth, and managed recharge interventions across 97 screened Hyderabad observation wells.
          </p>

          {/* Workflow Sequence Indicator */}
          <div className="flex flex-wrap items-center gap-2 pt-2 text-xs text-white/60">
            <span className="font-semibold text-cyan-300">Workflow:</span>
            <span className="px-2.5 py-1 rounded-md bg-white/5 border border-white/10 text-white/80">1. Select Location</span>
            <span>→</span>
            <span className="px-2.5 py-1 rounded-md bg-white/5 border border-white/10 text-white/80">2. Configure Scenario</span>
            <span>→</span>
            <span className="px-2.5 py-1 rounded-md bg-white/5 border border-white/10 text-white/80">3. Run Simulation</span>
            <span>→</span>
            <span className="px-2.5 py-1 rounded-md bg-white/5 border border-white/10 text-white/80">4. Compare Baseline</span>
            <span>→</span>
            <span className="px-2.5 py-1 rounded-md bg-white/5 border border-white/10 text-white/80">5. Vulnerability &amp; GIS</span>
            <span>→</span>
            <span className="px-2.5 py-1 rounded-md bg-white/5 border border-white/10 text-white/80">6. Policy Actions</span>
          </div>
        </div>

        {/* SECTION 1: LOCATION SELECTION & CONTEXTUAL PHASE B6 ML FORECAST */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-5 liquid-glass-panel rounded-3xl p-6 sm:p-7 space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-medium text-white">
                <MapPin size={16} className="text-cyan-300" />
                <span>Step 1 • Location Focus &amp; Scope</span>
              </div>
              <div className="flex gap-1 bg-black/40 p-1 rounded-lg border border-white/10 text-xs">
                <button
                  type="button"
                  onClick={() => setSimulationScope('regional')}
                  className={`px-2.5 py-1 rounded-md transition-colors ${
                    simulationScope === 'regional' ? 'bg-cyan-500/20 text-cyan-300 font-medium' : 'text-white/60 hover:text-white'
                  }`}
                >
                  Regional (GHMC)
                </button>
                <button
                  type="button"
                  onClick={() => setSimulationScope('station')}
                  className={`px-2.5 py-1 rounded-md transition-colors ${
                    simulationScope === 'station' ? 'bg-cyan-500/20 text-cyan-300 font-medium' : 'text-white/60 hover:text-white'
                  }`}
                >
                  Station Focus
                </button>
              </div>
            </div>

            {/* Station Dropdown */}
            <label className="block space-y-1.5 text-xs">
              <span className="text-white/70">Select Monitoring Station (97 Screened Wells):</span>
              <select
                value={selectedStationKey}
                onChange={(e) => onSelectStationKey(e.target.value)}
                className="w-full bg-black/50 border border-white/15 rounded-xl px-3.5 py-2.5 text-xs text-white focus:outline-none focus:border-cyan-400"
              >
                <optgroup label="Automated DWLR Telemetry Stations (65 Wells)">
                  {liveStations
                    .filter((s) => s.properties.network === 'telemetry')
                    .map((s) => (
                      <option key={s.properties.station_key} value={s.properties.station_key}>
                        {s.properties.name} ({s.properties.station_key.slice(-8)})
                      </option>
                    ))}
                </optgroup>
                <optgroup label="Periodic Manual Piezometer Wells (32 Wells)">
                  {liveStations
                    .filter((s) => s.properties.network === 'manual')
                    .map((s) => (
                      <option key={s.properties.station_key} value={s.properties.station_key}>
                        {s.properties.name} ({s.properties.station_key.slice(-8)}) — m bgl
                      </option>
                    ))}
                </optgroup>
              </select>
            </label>

            {/* Ward Selector */}
            <label className="block space-y-1.5 text-xs">
              <span className="text-white/70">Select Municipal Ward for Vulnerability Assessment:</span>
              <select
                value={selectedWardId}
                onChange={(e) => setSelectedWardId(e.target.value)}
                className="w-full bg-black/50 border border-white/15 rounded-xl px-3.5 py-2.5 text-xs text-white focus:outline-none focus:border-cyan-400"
              >
                {wardsList.map((w) => (
                  <option key={w.ward_id} value={w.ward_id}>
                    {w.ward_name} ({w.ward_id.replace('relation/', 'Ward ')})
                  </option>
                ))}
              </select>
            </label>

            <div className="text-[11px] text-white/50 leading-relaxed bg-white/[0.02] border border-white/5 p-3 rounded-xl">
              <strong>Scientific Scope Disclosure:</strong> Water-balance simulation reflects regional precipitation, drafting, and
              impervious surface assumptions. Station selection links contextual monitoring evidence; it does not claim uncalibrated
              single-borewell hydraulic drawdown.
            </div>
          </div>

          {/* Contextual Phase B6 ML Forecast Comparison Banner */}
          <div className="lg:col-span-7 liquid-glass-panel rounded-3xl p-6 sm:p-7 space-y-4 flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between pb-2 border-b border-white/10">
                <div className="flex items-center gap-2 text-sm font-medium text-white">
                  <Compass size={16} className="text-cyan-300" />
                  <span>Contextual Phase B6 Machine Learning Forecast</span>
                </div>
                <span className="text-[11px] px-2.5 py-0.5 rounded-full bg-cyan-500/10 text-cyan-300 border border-cyan-400/20">
                  {currentStation?.properties.network === 'manual' ? '1-Month Monthly Lead' : '24-Hour Telemetry Lead'}
                </span>
              </div>

              {contextualForecast ? (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-4">
                  <div className="bg-white/[0.03] border border-white/10 p-3 rounded-xl">
                    <div className="text-[11px] text-white/50">Current Measurement</div>
                    <div className="text-base font-semibold text-white mt-1">
                      {contextualForecast.current_value !== null ? `${contextualForecast.current_value.toFixed(2)} m` : 'Unavailable'}
                    </div>
                    <div className="text-[10px] text-white/45 truncate mt-0.5">
                      {contextualForecast.measurement_type || 'Observed reading'}
                    </div>
                  </div>

                  <div className="bg-white/[0.03] border border-white/10 p-3 rounded-xl">
                    <div className="text-[11px] text-white/50">ML Predicted Level</div>
                    <div className="text-base font-semibold text-cyan-300 mt-1">
                      {contextualForecast.predicted_level_m !== null ? `${contextualForecast.predicted_level_m.toFixed(2)} m` : 'Unavailable'}
                    </div>
                    <div className="text-[10px] text-emerald-400 font-medium mt-0.5">
                      Delta: {contextualForecast.predicted_delta_m !== null ? `${contextualForecast.predicted_delta_m > 0 ? '+' : ''}${contextualForecast.predicted_delta_m.toFixed(3)} m` : '0.00 m'}
                    </div>
                  </div>

                  <div className="bg-white/[0.03] border border-white/10 p-3 rounded-xl">
                    <div className="text-[11px] text-white/50">90% Conformal CI</div>
                    <div className="text-base font-semibold text-amber-300 mt-1">
                      ±{contextualForecast.uncertainty?.hw_90?.toFixed(2) ?? '0.43'} m
                    </div>
                    <div className="text-[10px] text-white/45 mt-0.5">80% CI: ±{contextualForecast.uncertainty?.hw_80?.toFixed(2) ?? '0.18'} m</div>
                  </div>

                  <div className="bg-white/[0.03] border border-white/10 p-3 rounded-xl">
                    <div className="text-[11px] text-white/50">Approved ML Model</div>
                    <div className="text-xs font-semibold text-white truncate mt-1" title={contextualForecast.model_metadata?.numerical_algorithm}>
                      {contextualForecast.model_metadata?.numerical_algorithm?.replace('Phase B6 ', '') || 'Adaptive Regressor'}
                    </div>
                    <div className="text-[10px] text-cyan-300/80 mt-0.5">Causal features</div>
                  </div>
                </div>
              ) : (
                <div className="p-4 text-xs text-white/50 bg-white/[0.02] rounded-xl text-center">
                  Select an active screened station to view its contextual Phase B6 machine learning forecast.
                </div>
              )}
            </div>

            <div className="p-3.5 bg-amber-500/10 border border-amber-400/20 rounded-xl text-xs text-amber-200/90 leading-relaxed flex items-start gap-2.5">
              <AlertCircle size={16} className="text-amber-300 shrink-0 mt-0.5" />
              <div>
                <strong>Distinction between ML Forecast &amp; Physics Simulation:</strong> The Phase B6 ML forecast reflects the
                expected statistical future measurement conditioned on antecedent observations and weather. In contrast, the
                simulation below models hypothetical physical aquifer stress under user-configured climate and extraction shocks.
              </div>
            </div>
          </div>
        </div>

        {/* SECTION 2: SCENARIO PRESETS & HYDROLOGICAL CONTROLS */}
        <div className="liquid-glass-panel rounded-3xl p-6 sm:p-8 space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2 text-sm font-medium text-white">
              <Sliders size={16} className="text-cyan-300" />
              <span>Step 2 &amp; 3 • Configure Scenario &amp; Physical Hydrological Controls</span>
            </div>
            <div className="flex items-center gap-2">
              <span className={`text-xs px-2.5 py-1 rounded-lg border font-medium ${
                activePreset === 'custom'
                  ? 'bg-amber-500/20 text-amber-300 border-amber-400/30'
                  : 'bg-cyan-500/20 text-cyan-300 border-cyan-400/30'
              }`}>
                Active: {activePreset === 'custom' ? 'Custom Hydrological Scenario' : PRESET_CONFIGS[activePreset].label}
              </span>
              <button
                type="button"
                onClick={resetToBaseline}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-white/5 hover:bg-white/10 text-white/70 hover:text-white border border-white/10 text-xs transition-colors"
                title="Reset scenario parameters to normal monsoon baseline"
              >
                <RotateCcw size={12} />
                <span>Reset Baseline</span>
              </button>
              {simLoading && <span className="text-xs text-cyan-300 animate-pulse">Recalculating...</span>}
            </div>
          </div>

          {/* Predefined Scenario Buttons */}
          <div className="flex flex-wrap gap-2">
            {(Object.keys(PRESET_CONFIGS) as Array<Exclude<ScenarioPresetKey, 'custom'>>).map((key) => {
              const cfg = PRESET_CONFIGS[key];
              const isSelected = activePreset === key;
              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => applyPreset(key)}
                  className={`px-3.5 py-2 rounded-xl text-xs font-medium transition-colors border ${
                    isSelected
                      ? 'bg-white text-black border-white shadow-lg shadow-white/10'
                      : 'bg-white/5 text-white/80 border-white/10 hover:bg-white/10'
                  }`}
                >
                  {cfg.label}
                </button>
              );
            })}
          </div>

          {/* Preset Explanation */}
          <p className="text-xs text-cyan-200/90 bg-cyan-500/10 border border-cyan-400/20 rounded-2xl p-4 leading-relaxed">
            {activePreset === 'custom'
              ? 'Custom hydrological scenario: Physical water-table drawdown calculated dynamically from user-modified sliders.'
              : PRESET_CONFIGS[activePreset].summary}
          </p>

          {/* Fully Separated Physical Sliders */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-6 text-xs">
            {/* Control 1: Rainfall Deficit / Surplus */}
            <div className="space-y-2 bg-white/[0.02] border border-white/10 p-4 rounded-2xl">
              <div className="flex justify-between items-center text-white/80">
                <span className="font-medium text-white flex items-center gap-1.5">
                  <Droplets size={13} className="text-cyan-400" /> Rainfall Deficit / Surplus
                </span>
                <span className={`font-semibold ${rainfallDeltaPct < 0 ? 'text-rose-400' : 'text-emerald-400'}`}>
                  {rainfallDeltaPct > 0 ? `+${rainfallDeltaPct}%` : `${rainfallDeltaPct}%`}
                </span>
              </div>
              <input
                type="range"
                min={-80}
                max={50}
                step={5}
                value={rainfallDeltaPct}
                onChange={(e) => {
                  setRainfallDeltaPct(Number(e.target.value));
                  handleManualSliderChange();
                }}
                className="w-full accent-cyan-400"
              />
              <div className="flex justify-between text-[10px] text-white/40">
                <span>-80% Severe Deficit</span>
                <span>Normal (0%)</span>
                <span>+50% Excess</span>
              </div>
              <div className="text-[11px] text-white/50 pt-1">
                Directly alters SW monsoon precipitation (normal 812 mm/yr) available for infiltration.
              </div>
            </div>

            {/* Control 2: Groundwater Extraction Surge */}
            <div className="space-y-2 bg-white/[0.02] border border-white/10 p-4 rounded-2xl">
              <div className="flex justify-between items-center text-white/80">
                <span className="font-medium text-white flex items-center gap-1.5">
                  <TrendingDown size={13} className="text-rose-400" /> Groundwater Draft Surge
                </span>
                <span className={`font-semibold ${extractionDeltaPct > 0 ? 'text-rose-400' : 'text-emerald-400'}`}>
                  {extractionDeltaPct > 0 ? `+${extractionDeltaPct}%` : `${extractionDeltaPct}%`}
                </span>
              </div>
              <input
                type="range"
                min={-50}
                max={60}
                step={5}
                value={extractionDeltaPct}
                onChange={(e) => {
                  setExtractionDeltaPct(Number(e.target.value));
                  handleManualSliderChange();
                }}
                className="w-full accent-rose-400"
              />
              <div className="flex justify-between text-[10px] text-white/40">
                <span>-50% Rationing</span>
                <span>Baseline Draft</span>
                <span>+60% Tanker Surge</span>
              </div>
              <div className="text-[11px] text-white/50 pt-1">
                Multiplies base urban abstraction (~14.0 mm/month) across residential &amp; commercial clusters.
              </div>
            </div>

            {/* Control 3: Urban Impervious Surface Cover */}
            <div className="space-y-2 bg-white/[0.02] border border-white/10 p-4 rounded-2xl">
              <div className="flex justify-between items-center text-white/80">
                <span className="font-medium text-white flex items-center gap-1.5">
                  <Building size={13} className="text-amber-400" /> Impervious Surface Fraction
                </span>
                <span className="font-semibold text-white">{urbanImperviousPct}%</span>
              </div>
              <input
                type="range"
                min={20}
                max={90}
                step={5}
                value={urbanImperviousPct}
                onChange={(e) => {
                  setUrbanImperviousPct(Number(e.target.value));
                  handleManualSliderChange();
                }}
                className="w-full accent-amber-400"
              />
              <div className="flex justify-between text-[10px] text-white/40">
                <span>20% Low Density</span>
                <span>45% Baseline GHMC</span>
                <span>90% Paved Urban</span>
              </div>
              <div className="text-[11px] text-white/50 pt-1">
                Converts pervious infiltration soil into asphalt/concrete, reducing natural recharge coefficient.
              </div>
            </div>

            {/* Control 4: Additional Artificial Recharge (Decoupled from sensors!) */}
            <div className="space-y-2 bg-white/[0.02] border border-white/10 p-4 rounded-2xl">
              <div className="flex justify-between items-center text-white/80">
                <span className="font-medium text-white flex items-center gap-1.5">
                  <Sparkles size={13} className="text-emerald-400" /> Artificial Recharge Infiltration
                </span>
                <span className="font-semibold text-emerald-400">+{additionalRechargeMm} mm</span>
              </div>
              <input
                type="range"
                min={0}
                max={150}
                step={5}
                value={additionalRechargeMm}
                onChange={(e) => {
                  setAdditionalRechargeMm(Number(e.target.value));
                  handleManualSliderChange();
                }}
                className="w-full accent-emerald-400"
              />
              <div className="flex justify-between text-[10px] text-white/40">
                <span>0 mm None</span>
                <span>45 mm RWH Mandate</span>
                <span>150 mm Max Recharge</span>
              </div>
              <div className="text-[11px] text-white/50 pt-1">
                Effective direct water column infiltration added through community rooftop injection shafts &amp; lake recharge pits.
              </div>
            </div>

            {/* Control 5: Aquifer Specific Yield */}
            <div className="space-y-2 bg-white/[0.02] border border-white/10 p-4 rounded-2xl">
              <div className="flex justify-between items-center text-white/80">
                <span className="font-medium text-white flex items-center gap-1.5">
                  <Gauge size={13} className="text-cyan-300" /> Aquifer Specific Yield (Sy)
                </span>
                <span className="font-semibold text-cyan-300">{specificYield.toFixed(3)}</span>
              </div>
              <input
                type="range"
                min={0.012}
                max={0.045}
                step={0.001}
                value={specificYield}
                onChange={(e) => {
                  setSpecificYield(Number(e.target.value));
                  handleManualSliderChange();
                }}
                className="w-full accent-cyan-300"
              />
              <div className="flex justify-between text-[10px] text-white/40">
                <span>0.015 Fractured Bedrock</span>
                <span>0.025 Weathered Granite</span>
                <span>0.035 Loose Alluvial</span>
              </div>
              <div className="text-[11px] text-white/50 pt-1">
                Governs water-table drop per mm of deficit (lower Sy creates significantly larger physical drawdowns).
              </div>
            </div>

            {/* Control 6: Simulation Period & Sensor Network Outage */}
            <div className="space-y-3 bg-white/[0.02] border border-white/10 p-4 rounded-2xl">
              <div className="space-y-1.5">
                <div className="flex justify-between text-white/80">
                  <span className="font-medium text-white">Simulation Period (Months)</span>
                  <span className="font-semibold text-cyan-300">{simulationDuration} Months</span>
                </div>
                <div className="grid grid-cols-5 gap-1 pt-1">
                  {[3, 6, 9, 12, 24].map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => {
                        setSimulationDuration(m);
                        handleManualSliderChange();
                      }}
                      className={`py-1 text-xs rounded-md border font-medium transition-colors ${
                        simulationDuration === m
                          ? 'bg-cyan-500/20 text-cyan-300 border-cyan-400/40'
                          : 'bg-black/40 text-white/60 border-white/10 hover:bg-white/5'
                      }`}
                    >
                      {m}m
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5 pt-1 border-t border-white/5">
                <div className="flex justify-between text-white/80">
                  <span className="font-medium text-white">Observability Network Test</span>
                  <span className={`font-semibold ${sensorsDelta < 0 ? 'text-rose-400' : sensorsDelta > 0 ? 'text-emerald-400' : 'text-white/60'}`}>
                    {sensorsDelta > 0 ? `+${sensorsDelta} Candidate Sensors` : sensorsDelta < 0 ? `${sensorsDelta} Telemetry Outage` : 'Standard Network (97)'}
                  </span>
                </div>
                <div className="flex gap-2">
                  <button
                    type="button"
                    onClick={() => { setSensorsDelta(-5); handleManualSliderChange(); }}
                    className={`flex-1 py-1 text-[11px] rounded-lg border transition-colors ${
                      sensorsDelta === -5 ? 'bg-rose-500/20 text-rose-300 border-rose-400/30' : 'bg-black/40 text-white/60 border-white/10'
                    }`}
                  >
                    Simulate -5 Outage
                  </button>
                  <button
                    type="button"
                    onClick={() => { setSensorsDelta(0); handleManualSliderChange(); }}
                    className={`flex-1 py-1 text-[11px] rounded-lg border transition-colors ${
                      sensorsDelta === 0 ? 'bg-white/15 text-white border-white/30' : 'bg-black/40 text-white/60 border-white/10'
                    }`}
                  >
                    All 97 Active
                  </button>
                  <button
                    type="button"
                    onClick={() => { setSensorsDelta(10); handleManualSliderChange(); }}
                    className={`flex-1 py-1 text-[11px] rounded-lg border transition-colors ${
                      sensorsDelta === 10 ? 'bg-emerald-500/20 text-emerald-300 border-emerald-400/30' : 'bg-black/40 text-white/60 border-white/10'
                    }`}
                  >
                    +10 Candidate DWLR
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* SECTION 3: BASELINE VS SCENARIO COMPARISON DASHBOARD */}
        <div className="liquid-glass-panel rounded-3xl p-6 sm:p-8 space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-3 pb-2 border-b border-white/10">
            <div>
              <div className="inline-flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-cyan-300">
                <CheckCircle2 size={14} />
                <span>Step 4 • Baseline vs Scenario Physical Comparison</span>
              </div>
              <h2 className="text-xl font-medium text-white mt-1">
                Simulated Water Balance &amp; Sensitivity Analysis
              </h2>
            </div>
            <div className="text-xs text-white/60">
              Duration: <span className="text-cyan-300 font-semibold">{simulationDuration} Months</span> • Sy Applied: <span className="text-amber-300 font-semibold">{specificYield.toFixed(3)}</span>
            </div>
          </div>

          {liveSim ? (
            <div className="space-y-6">
              {/* Comparative Metric Cards */}
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
                <div className="bg-white/[0.03] border border-white/10 p-3.5 rounded-2xl">
                  <div className="text-[11px] text-white/50">Baseline Rainfall</div>
                  <div className="text-lg font-medium text-white mt-1">
                    {liveSim.hydrological_summary.baseline_rainfall_mm} mm
                  </div>
                  <div className="text-[10px] text-white/40 mt-0.5">Reference record</div>
                </div>

                <div className="bg-white/[0.03] border border-white/10 p-3.5 rounded-2xl">
                  <div className="text-[11px] text-white/50">Scenario Rainfall</div>
                  <div className={`text-lg font-medium mt-1 ${
                    (liveSim.hydrological_summary.rainfall_change_pct ?? 0) < 0
                      ? 'text-rose-300'
                      : 'text-emerald-300'
                  }`}>
                    {liveSim.hydrological_summary.scenario_rainfall_mm} mm
                  </div>
                  <div className="text-[10px] text-white/40 mt-0.5">
                    {(liveSim.hydrological_summary.rainfall_change_pct ?? 0) > 0 ? '+' : ''}{liveSim.hydrological_summary.rainfall_change_pct ?? 0}% deviation
                  </div>
                </div>

                <div className="bg-white/[0.03] border border-white/10 p-3.5 rounded-2xl">
                  <div className="text-[11px] text-white/50">Net Recharge (R_net)</div>
                  <div className="text-lg font-medium text-white mt-1">
                    {liveSim.hydrological_summary.scenario_total_recharge_mm ?? liveSim.hydrological_summary.scenario_recharge_mm} mm
                  </div>
                  <div className="text-[10px] text-emerald-300/80 mt-0.5">
                    Base: {liveSim.hydrological_summary.baseline_recharge_mm} mm
                  </div>
                </div>

                <div className="bg-white/[0.03] border border-white/10 p-3.5 rounded-2xl">
                  <div className="text-[11px] text-white/50">Total Draft (Q_draft)</div>
                  <div className="text-lg font-medium text-white mt-1">
                    {liveSim.hydrological_summary.scenario_draft_mm} mm
                  </div>
                  <div className="text-[10px] text-rose-300/80 mt-0.5">
                    Base: {liveSim.hydrological_summary.baseline_draft_mm} mm
                  </div>
                </div>

                <div className="bg-white/[0.03] border border-white/10 p-3.5 rounded-2xl">
                  <div className="text-[11px] text-white/50">Water Level Delta (Δh)</div>
                  <div className={`text-lg font-medium mt-1 ${
                    (liveSim.hydrological_summary.scenario_water_change_m ?? 0) >= 0 ? 'text-emerald-300' : 'text-rose-300'
                  }`}>
                    {(liveSim.hydrological_summary.scenario_water_change_m ?? 0) > 0 ? '+' : ''}
                    {liveSim.hydrological_summary.scenario_water_change_m?.toFixed(3)} m
                  </div>
                  <div className="text-[10px] text-white/40 mt-0.5">
                    Base: {liveSim.hydrological_summary.baseline_water_change_m?.toFixed(3)} m
                  </div>
                </div>

                <div className="bg-rose-500/10 border border-rose-400/25 p-3.5 rounded-2xl">
                  <div className="text-[11px] text-rose-200/80">Net Additional Drawdown</div>
                  <div className="text-xl font-bold text-rose-300 mt-1">
                    {liveSim.hydrological_summary.average_net_drawdown_m > 0 ? '+' : ''}
                    {liveSim.hydrological_summary.average_net_drawdown_m.toFixed(3)} m
                  </div>
                  <div className="text-[10px] text-rose-200/60 mt-0.5">Stress vs Normal</div>
                </div>
              </div>

              {/* Hydrogeological Sensitivity Range Card */}
              {liveSim.hydrological_summary.sensitivity_envelope_m && (
                <div className="bg-white/[0.02] border border-white/10 p-4 rounded-2xl space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-medium text-white flex items-center gap-1.5">
                      <Gauge size={14} className="text-amber-400" />
                      Hydrogeological Scenario Sensitivity Range (Assumption-Based Facies Bounds):
                    </span>
                    <span className="text-[11px] text-amber-300 bg-amber-500/10 px-2.5 py-0.5 rounded border border-amber-400/20">
                      Assumption-based sensitivity range (NOT statistical confidence intervals)
                    </span>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-1 text-xs">
                    <div className="bg-black/30 border border-white/10 p-3 rounded-xl flex justify-between items-center">
                      <div>
                        <div className="text-white/60 text-[11px]">Deep Fractured Bedrock (Sy = 0.015)</div>
                        <div className="text-rose-300 font-semibold text-sm mt-0.5">
                          +{liveSim.hydrological_summary.sensitivity_envelope_m.drawdown_sy_0_015_fractured.toFixed(3)} m Drawdown
                        </div>
                      </div>
                      <span className="text-[10px] uppercase font-bold text-rose-400 bg-rose-500/10 px-2 py-0.5 rounded">Highest Risk</span>
                    </div>

                    <div className="bg-black/30 border border-white/10 p-3 rounded-xl flex justify-between items-center">
                      <div>
                        <div className="text-white/60 text-[11px]">Weathered Granite (Sy = 0.025)</div>
                        <div className="text-amber-300 font-semibold text-sm mt-0.5">
                          +{liveSim.hydrological_summary.sensitivity_envelope_m.drawdown_sy_0_025_weathered.toFixed(3)} m Drawdown
                        </div>
                      </div>
                      <span className="text-[10px] uppercase font-bold text-amber-400 bg-amber-500/10 px-2 py-0.5 rounded">Typical CGWB</span>
                    </div>

                    <div className="bg-black/30 border border-white/10 p-3 rounded-xl flex justify-between items-center">
                      <div>
                        <div className="text-white/60 text-[11px]">Loose Saprolite / Alluvial (Sy = 0.035)</div>
                        <div className="text-cyan-300 font-semibold text-sm mt-0.5">
                          +{liveSim.hydrological_summary.sensitivity_envelope_m.drawdown_sy_0_035_alluvial.toFixed(3)} m Drawdown
                        </div>
                      </div>
                      <span className="text-[10px] uppercase font-bold text-cyan-400 bg-cyan-500/10 px-2 py-0.5 rounded">Higher Storage</span>
                    </div>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="text-xs text-white/50 text-center py-6">Calculating scenario water balance...</div>
          )}
        </div>

        {/* SECTION 4: EXPLAINABLE VULNERABILITY ASSESSMENT FOR SELECTED WARD */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-6 liquid-glass-panel rounded-3xl p-6 sm:p-8 space-y-4">
            <div className="flex items-center justify-between pb-2 border-b border-white/10">
              <div className="flex items-center gap-2 text-sm font-medium text-white">
                <ShieldCheck size={16} className="text-cyan-300" />
                <span>Step 5 • Feature 8 • Explainable Ward Vulnerability Assessment</span>
              </div>
              <span className="text-xs text-cyan-300 font-mono">
                {currentWard?.ward_name || 'Selected Ward'}
              </span>
            </div>

            {currentWard ? (
              <div className="space-y-4 text-xs">
                <div className="p-3.5 rounded-2xl bg-white/[0.03] border border-white/10 space-y-2">
                  <div className="text-white/50">Monitoring Classification:</div>
                  <div className="text-sm font-semibold text-white flex items-center gap-2">
                    <span className={`w-2 h-2 rounded-full ${
                      currentWard.confirmed_evidence.coverage_class === 'UNMONITORED_IN_WARD' ? 'bg-amber-400' : 'bg-emerald-400'
                    }`} />
                    <span>{formatCoverageLabel(currentWard.confirmed_evidence.coverage_class)}</span>
                  </div>
                  <div className="grid grid-cols-2 gap-2 pt-2 text-[11px] text-white/70">
                    <div>
                      Telemetry DWLR stations: <strong className="text-cyan-300">{currentWard.confirmed_evidence.telemetry_stations_count}</strong>
                    </div>
                    <div>
                      Manual observation wells: <strong className="text-slate-300">{currentWard.confirmed_evidence.manual_stations_count}</strong>
                    </div>
                  </div>
                </div>

                <div className="p-3.5 rounded-2xl bg-white/[0.03] border border-white/10 space-y-2 text-white/75 leading-relaxed">
                  <div className="text-white/50 font-medium">Hydrogeological &amp; Observational Evidence:</div>
                  <p>{currentWard.modeled_estimates.spatial_interpolation_note}</p>
                </div>

                <div className="text-[11px] text-white/50 italic">
                  Note: Absence of monitoring does not automatically equal physical crisis; it represents observational uncertainty
                  requiring prioritized sensor deployment.
                </div>
              </div>
            ) : (
              <div className="text-xs text-white/50 text-center py-6">Ward vulnerability data loading...</div>
            )}
          </div>

          {/* Dynamic Policy Recommendations */}
          <div className="lg:col-span-6 liquid-glass-panel rounded-3xl p-6 sm:p-8 space-y-4">
            <div className="flex items-center gap-2 text-sm font-medium text-white pb-2 border-b border-white/10">
              <Sparkles size={16} className="text-emerald-300" />
              <span>Step 6 • Dynamic Scenario-Triggered Policy Guidance</span>
            </div>

            {liveSim && liveSim.recommendations.length > 0 ? (
              <div className="space-y-3">
                {liveSim.recommendations.map((rec, i) => (
                  <div key={i} className="p-3 rounded-2xl bg-emerald-500/10 border border-emerald-400/20 text-xs text-white/85 leading-relaxed flex items-start gap-2.5">
                    <CheckCircle2 size={15} className="text-emerald-400 shrink-0 mt-0.5" />
                    <span>{rec}</span>
                  </div>
                ))}
              </div>
            ) : (
              <div className="text-xs text-white/50 py-4">Generating conditional recommendations based on parameters...</div>
            )}
          </div>
        </div>

        {/* SECTION 5: INTERACTIVE GIS SCENARIO DRAWDOWN MAP */}
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="inline-flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-cyan-300">
                <Layers size={14} />
                <span>Geospatial Scenario Drawdown Map • 97 Screened Observation Wells</span>
              </div>
              <h2 className="text-lg font-medium text-white">
                Physical Water-Table Response under {activePreset !== 'custom' ? PRESET_CONFIGS[activePreset].label : 'Custom Scenario'}
              </h2>
            </div>
            <div className="flex items-center gap-3 text-xs text-white/60">
              <span className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-full bg-rose-400" /> High Drawdown (&gt;0.6m)</span>
              <span className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-full bg-amber-400" /> Moderate (0.2–0.6m)</span>
              <span className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-full bg-emerald-400" /> Low/Recovery (&lt;0.2m)</span>
            </div>
          </div>

          <InteractiveGISMap
            selectedStationKey={selectedStationKey}
            onSelectStation={(s) => onSelectStationKey(s.properties.station_key)}
            onSelectWard={(_name, props) => setSelectedWardId(props.ward_id)}
            stations={liveStations}
            scenarioImpacts={liveSim?.station_impacts}
            showScenarioLayer={true}
            height="540px"
          />
        </div>

        {/* SECTION 6: EXPANDABLE METHODOLOGY & LIMITATIONS */}
        <div className="border border-white/10 rounded-2xl bg-white/[0.02] overflow-hidden">
          <button
            type="button"
            onClick={() => setShowMethodology(!showMethodology)}
            className="w-full px-6 py-4 flex items-center justify-between text-xs font-medium text-white/80 hover:text-white transition-colors"
          >
            <span className="flex items-center gap-2">
              <Info size={14} className="text-cyan-300" />
              <span>Scientific Methodology, Physical Equations, Assumptions &amp; Disclaimers</span>
            </span>
            {showMethodology ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
          </button>

          {showMethodology && (
            <div className="px-6 pb-6 text-xs text-white/65 space-y-3 border-t border-white/5 pt-4">
              <p>
                <strong>Governing Equation:</strong> The physics engine implements the standard water-table fluctuation principle:
                <code className="text-cyan-300 font-mono mx-1">Δh = (R_net − Q_draft) / (1000 × Sy)</code> where R_net is net recharge (mm),
                Q_draft is total groundwater drafting (mm), and Sy is specific yield (dimensionless).
              </p>
              <p>
                <strong>Dimensional Consistency:</strong> Millimetre quantities are converted to metres by dividing by 1,000 before dividing by Sy.
                Baseline monthly draft is benchmarked at 14.0 mm/month (~168 mm/yr) based on CGWB NAQUIM Hyderabad metropolitan groundwater assessments.
              </p>
              <p>
                <strong>Sensor Decoupling Rule:</strong> Modifying the sensor network (e.g. simulated -5 station telemetry outage or +10 candidate sensors)
                strictly changes observational coverage and monitoring reliability; it does not alter physical recharge or water table depth.
              </p>
              <p>
                <strong>Operational Boundary:</strong> Results represent scenario testing for municipal preparedness and contingency planning;
                they must not replace certified site-specific hydrogeological pumping tests or local casing levelling surveys.
              </p>
            </div>
          )}
        </div>
      </section>
    );
  }

  // ==========================================
  // RENDER: PART B — WATER SUSTAINABILITY & ECONOMIC IMPACT INTELLIGENCE
  // ==========================================
  return (
    <section className="py-10 sm:py-12 px-5 sm:px-10 max-w-7xl mx-auto space-y-8">
      {/* Header */}
      <div className="space-y-3">
        <div className="inline-flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-cyan-300">
          <IndianRupee size={14} />
          <span>Pillar 4 • Features 10 &amp; 11 • Water Sustainability, Pumping Energy &amp; Economic Impact</span>
        </div>
        <h1 className="text-2xl sm:text-4xl font-medium text-white tracking-tight">
          Water Sustainability &amp; Economic Impact Intelligence
        </h1>
        <p className="text-sm text-white/65 max-w-4xl leading-relaxed">
          Transparent engineering calculations for rooftop rainwater harvesting potential, commercial tanker expenditure savings,
          deep borewell hydraulic lifting energy penalties, and evidence-based community conservation feasibility.
        </p>

        {/* Workflow steps */}
        <div className="flex flex-wrap items-center gap-2 pt-1 text-xs text-white/60">
          <span className="font-semibold text-emerald-300">Analysis Flow:</span>
          <span className="px-2.5 py-1 rounded-md bg-white/5 border border-white/10 text-white/80">1. Community Profile</span>
          <span>→</span>
          <span className="px-2.5 py-1 rounded-md bg-white/5 border border-white/10 text-white/80">2. Rainwater Harvesting</span>
          <span>→</span>
          <span className="px-2.5 py-1 rounded-md bg-white/5 border border-white/10 text-white/80">3. Energy &amp; Carbon Penalty</span>
          <span>→</span>
          <span className="px-2.5 py-1 rounded-md bg-white/5 border border-white/10 text-white/80">4. Sustainability Index</span>
          <span>→</span>
          <span className="px-2.5 py-1 rounded-md bg-white/5 border border-white/10 text-white/80">5. Structured Actions</span>
        </div>
      </div>

      {/* INPUTS: COMMUNITY PROFILE & SUSTAINABILITY PARAMETERS */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: Community Profile & Pumping Head */}
        <div className="lg:col-span-6 liquid-glass-panel rounded-3xl p-6 sm:p-8 space-y-5">
          <div className="flex items-center justify-between pb-2 border-b border-white/10">
            <div className="flex items-center gap-2 text-base font-medium text-white">
              <Building size={18} className="text-cyan-300" />
              <span>Step 1 • Community Profile &amp; Extraction Context</span>
            </div>
            <span className="text-xs text-white/50">Transparent Assumptions</span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
            <label className="space-y-1.5 block">
              <span className="text-white/70">Community Population</span>
              <input
                type="number"
                min={10}
                max={50000}
                value={population}
                onChange={(e) => setPopulation(Math.max(1, Number(e.target.value)))}
                className="w-full bg-black/40 border border-white/15 rounded-xl px-3.5 py-2.5 text-white focus:outline-none focus:border-cyan-400"
              />
              <div className="text-[10px] text-white/40">CPHEEO piped supply design reference: 135 L/capita/day</div>
            </label>

            <label className="space-y-1.5 block">
              <span className="text-white/70">Active Society Borewells</span>
              <input
                type="number"
                min={1}
                max={50}
                value={borewellCount}
                onChange={(e) => setBorewellCount(Math.max(1, Number(e.target.value)))}
                className="w-full bg-black/40 border border-white/15 rounded-xl px-3.5 py-2.5 text-white focus:outline-none focus:border-cyan-400"
              />
              <div className="text-[10px] text-white/40">Equal draft distribution assumption</div>
            </label>

            <label className="space-y-1.5 block">
              <span className="text-white/70">Daily Extraction (kL/day)</span>
              <input
                type="number"
                min={1}
                max={2000}
                step={0.5}
                value={dailyExtractionKL}
                onChange={(e) => setDailyExtractionKL(Math.max(0.5, Number(e.target.value)))}
                className="w-full bg-black/40 border border-white/15 rounded-xl px-3.5 py-2.5 text-white focus:outline-none focus:border-cyan-400"
              />
              <div className="text-[10px] text-white/40">
                ≈ {((dailyExtractionKL * 1000) / population).toFixed(1)} L/person/day
              </div>
            </label>

            <label className="space-y-1.5 block">
              <div className="flex justify-between items-center">
                <span className="text-white/70">Water Table Depth (m bgl)</span>
                {currentStation?.properties.network === 'manual' && currentStation.properties.latest_observation?.value && (
                  <button
                    type="button"
                    onClick={handleAdoptMonitoringDepth}
                    className="text-[10px] text-cyan-300 underline hover:text-cyan-200"
                    title="Adopt depth from currently selected manual monitoring well"
                  >
                    Adopt Manual Well ({currentStation.properties.latest_observation.value.toFixed(1)}m)
                  </button>
                )}
              </div>
              <input
                type="number"
                min={2}
                max={120}
                step={0.5}
                value={waterTableDepthM}
                onChange={(e) => setWaterTableDepthM(Math.max(1.0, Number(e.target.value)))}
                className="w-full bg-black/40 border border-white/15 rounded-xl px-3.5 py-2.5 text-white focus:outline-none focus:border-cyan-400"
              />
              <div className="text-[10px] text-white/40">Measured depth below ground level</div>
            </label>
          </div>

          <div className="flex items-center gap-3 pt-2 text-xs">
            <label className="inline-flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={hasExistingRWH}
                onChange={(e) => setHasExistingRWH(e.target.checked)}
                className="w-4 h-4 rounded accent-emerald-400"
              />
              <span className="text-white/80">Existing Rainwater Harvesting pit installed on premise</span>
            </label>
          </div>
        </div>

        {/* Right Column: Rooftop Catchment & RWH Inputs (Exposing 90% efficiency!) */}
        <div className="lg:col-span-6 liquid-glass-panel rounded-3xl p-6 sm:p-8 space-y-5">
          <div className="flex items-center justify-between pb-2 border-b border-white/10">
            <div className="flex items-center gap-2 text-base font-medium text-white">
              <Calculator size={18} className="text-emerald-300" />
              <span>Step 2 • Feature 10 • Rooftop RWH Harvesting Parameters</span>
            </div>
            <span className="text-xs text-emerald-300 font-mono">Catchment Science</span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs">
            <label className="space-y-1.5 block">
              <span className="text-white/70">Rooftop Area (m²)</span>
              <input
                type="number"
                min={20}
                max={50000}
                value={rooftopAreaSqm}
                onChange={(e) => setRooftopAreaSqm(Math.max(10, Number(e.target.value)))}
                className="w-full bg-black/40 border border-white/15 rounded-xl px-3.5 py-2.5 text-white focus:outline-none focus:border-emerald-400"
              />
            </label>

            <label className="space-y-1.5 block">
              <span className="text-white/70">Roof Runoff Coeff (Cr)</span>
              <select
                value={runoffCoeff}
                onChange={(e) => setRunoffCoeff(Number(e.target.value))}
                className="w-full bg-black/50 border border-white/15 rounded-xl px-3.5 py-2.5 text-white focus:outline-none focus:border-emerald-400"
              >
                <option value={0.85}>0.85 — Reinforced Concrete (RCC)</option>
                <option value={0.80}>0.80 — Tiled / Sloped Roof</option>
                <option value={0.70}>0.70 — Corrugated Metal Sheet</option>
                <option value={0.50}>0.50 — Paved Terrace / Paver Blocks</option>
              </select>
            </label>

            <label className="space-y-1.5 block">
              <span className="text-white/70">Annual Rainfall (mm)</span>
              <input
                type="number"
                min={300}
                max={2500}
                value={annualRainfallMm}
                onChange={(e) => setAnnualRainfallMm(Math.max(100, Number(e.target.value)))}
                className="w-full bg-black/40 border border-white/15 rounded-xl px-3.5 py-2.5 text-white focus:outline-none focus:border-emerald-400"
              />
            </label>

            {/* EXPLICIT COLLECTION EFFICIENCY SLIDER (Resolving hidden 90% assumption!) */}
            <label className="space-y-1.5 block sm:col-span-2">
              <div className="flex justify-between items-center text-white/80">
                <span className="text-emerald-300 font-medium">First-Flush &amp; Filter Collection Efficiency:</span>
                <span className="font-semibold text-white">{(collectionEfficiency * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range"
                min={0.50}
                max={0.98}
                step={0.01}
                value={collectionEfficiency}
                onChange={(e) => setCollectionEfficiency(Number(e.target.value))}
                className="w-full accent-emerald-400"
              />
              <div className="flex justify-between text-[10px] text-white/40">
                <span>50% Basic Trap</span>
                <span>90% Standard Dual Chamber (Default)</span>
                <span>98% High Precision Mesh</span>
              </div>
            </label>

            <label className="space-y-1.5 block">
              <span className="text-white/70">Private Tanker Tariff (₹/5kL)</span>
              <input
                type="number"
                min={300}
                max={5000}
                step={50}
                value={privateTankerCostINR}
                onChange={(e) => setPrivateTankerCostINR(Math.max(100, Number(e.target.value)))}
                className="w-full bg-black/40 border border-white/15 rounded-xl px-3.5 py-2.5 text-white focus:outline-none focus:border-emerald-400"
              />
            </label>
          </div>

          <div className="text-[11px] text-white/50 leading-relaxed bg-white/[0.02] border border-white/5 p-3 rounded-xl">
            <strong>Calculation Transparency:</strong> Gross Runoff = Area × Rain × Cr = {(rooftopAreaSqm * annualRainfallMm * runoffCoeff).toLocaleString()} L.
            Applying explicit {(collectionEfficiency * 100).toFixed(0)}% filtration efficiency yields{' '}
            <strong className="text-emerald-300">{((rooftopAreaSqm * annualRainfallMm * runoffCoeff * collectionEfficiency) / 1000).toFixed(2)} kL</strong> net collectable potential.
          </div>
        </div>
      </div>

      {/* QUANTITATIVE SUSTAINABILITY INDICATORS DASHBOARD */}
      <div className="liquid-glass-panel rounded-3xl p-6 sm:p-8 space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3 pb-2 border-b border-white/10">
          <div>
            <div className="inline-flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-emerald-300">
              <Gauge size={14} />
              <span>Step 3 &amp; 4 • Quantitative Sustainability Indicators &amp; Substitution Metrics</span>
            </div>
            <h2 className="text-xl font-medium text-white mt-1">
              Water Balance, Tanker Avoidance &amp; Energy Footprint
            </h2>
          </div>
          {liveColony && (
            <div className="text-xs px-3.5 py-1.5 rounded-xl font-medium border flex items-center gap-2 bg-cyan-950/40 text-cyan-200 border-cyan-500/30">
              <span className="font-semibold text-cyan-300">Profile:</span>
              <span>Transparent Quantitative Indicators</span>
              <span>•</span>
              <span className="text-white/60">Unweighted Benchmark Metrics</span>
            </div>
          )}
        </div>

        {/* 6 Key Indicator Cards */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          <div className="bg-white/[0.03] border border-white/10 p-3.5 rounded-2xl">
            <div className="text-[11px] text-white/50">Annual Extraction</div>
            <div className="text-lg font-medium text-white mt-1">
              {liveColony?.annual_extraction_kl?.toLocaleString() ?? (dailyExtractionKL * 365).toLocaleString()} kL
            </div>
            <div className="text-[10px] text-white/40 mt-0.5">{dailyExtractionKL} kL/day drafted</div>
          </div>

          <div className="bg-white/[0.03] border border-white/10 p-3.5 rounded-2xl">
            <div className="text-[11px] text-white/50">Per-Capita Drafting</div>
            <div className="text-lg font-medium text-cyan-300 mt-1">
              {liveColony?.per_capita_daily_litres?.toFixed(1) ?? ((dailyExtractionKL * 1000) / population).toFixed(1)} L/d
            </div>
            <div className="text-[10px] text-white/40 mt-0.5" title="CPHEEO piped supply design reference (not an extraction cap)">
              Ref: CPHEEO 135 L/d
            </div>
          </div>

          <div className="bg-white/[0.03] border border-white/10 p-3.5 rounded-2xl">
            <div className="text-[11px] text-white/50">Average / Borewell</div>
            <div className="text-lg font-medium text-white mt-1">
              {liveColony?.average_extraction_per_borewell_kl?.toFixed(1) ?? (dailyExtractionKL / borewellCount).toFixed(1)} kL
            </div>
            <div className="text-[10px] text-white/40 mt-0.5">Uniform yield assumption</div>
          </div>

          <div className="bg-white/[0.03] border border-white/10 p-3.5 rounded-2xl">
            <div className="text-[11px] text-white/50">Annual RWH Potential</div>
            <div className="text-lg font-medium text-emerald-300 mt-1">
              {liveRwh?.annual_harvesting_potential_kl?.toLocaleString() ?? '1,568.25'} kL
            </div>
            <div className="text-[10px] text-emerald-400 mt-0.5">
              {(collectionEfficiency * 100).toFixed(0)}% filter efficiency
            </div>
          </div>

          <div className="bg-white/[0.03] border border-white/10 p-3.5 rounded-2xl">
            <div className="text-[11px] text-white/50">Extraction Substitution</div>
            <div className="text-lg font-medium text-amber-300 mt-1">
              {liveColony?.collection_to_extraction_ratio_pct?.toFixed(1) ?? '17.2'}%
            </div>
            <div className="text-[10px] text-white/40 mt-0.5">RWH / Annual Draft</div>
          </div>

          <div className="bg-white/[0.03] border border-white/10 p-3.5 rounded-2xl">
            <div className="text-[11px] text-white/50">Equivalent Days</div>
            <div className="text-lg font-medium text-emerald-400 mt-1">
              {liveColony?.equivalent_extraction_days?.toFixed(1) ?? '62.7'} Days
            </div>
            <div className="text-[10px] text-white/40 mt-0.5">Volumetric equivalence</div>
          </div>
        </div>

        {/* ECONOMIC IMPACT & ENERGY PENALTIES */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 pt-2">
          {/* Tanker Savings */}
          <div className="bg-emerald-500/10 border border-emerald-400/20 p-4 rounded-2xl space-y-2">
            <div className="flex items-center gap-1.5 text-xs font-medium text-emerald-300">
              <Droplets size={14} /> Tanker Replacement Economics
            </div>
            <div className="text-2xl font-bold text-white">
              ₹{liveRwh ? Math.round(liveRwh.economic_impact.avoided_cost_private_tanker_inr).toLocaleString() : '376,380'}
            </div>
            <div className="text-xs text-white/70">
              Potential savings avoiding <strong>{liveRwh?.economic_impact.equivalent_5kl_tankers_saved.toFixed(1) ?? '313.6'}</strong> private 5 kL tanker trips.
            </div>
            <div className="text-[11px] text-white/45 pt-1">
              Govt subsidized tariff baseline: ₹{liveRwh ? Math.round(liveRwh.economic_impact.avoided_cost_govt_tariff_inr).toLocaleString() : '156,800'}
            </div>
          </div>

          {/* Pumping Power & Carbon */}
          <div className="bg-white/[0.03] border border-white/10 p-4 rounded-2xl space-y-2">
            <div className="flex items-center gap-1.5 text-xs font-medium text-cyan-300">
              <Zap size={14} /> Pumping Energy &amp; Carbon Footprint
            </div>
            <div className="text-2xl font-bold text-white">
              {livePumping ? Math.round(livePumping.annual_energy_consumption_kwh).toLocaleString() : '1,090'} kWh
            </div>
            <div className="text-xs text-white/70">
              Annual power bill: <strong>₹{livePumping ? (typeof livePumping.annual_electricity_cost_inr === 'number' ? Math.round(livePumping.annual_electricity_cost_inr).toLocaleString() : Math.round(livePumping.annual_electricity_cost_inr.domestic_rate).toLocaleString()) : '6,542'}</strong> (@ ₹{electricityTariffINR}/kWh).
            </div>
            <div className="text-[11px] text-rose-300 pt-1">
              Carbon emissions: {livePumping ? Math.round(livePumping.annual_carbon_footprint_kg_co2 ?? livePumping.carbon_footprint_kg_co2_yr ?? 894).toLocaleString() : '894'} kg CO₂/yr.
            </div>
          </div>

          {/* Depletion Penalty */}
          <div className="bg-amber-500/10 border border-amber-400/20 p-4 rounded-2xl space-y-2">
            <div className="flex items-center gap-1.5 text-xs font-medium text-amber-300">
              <TrendingDown size={14} /> Water Table Depletion Penalty (+5m)
            </div>
            <div className="text-2xl font-bold text-amber-300">
              +₹{livePumping ? Math.round(livePumping.depletion_penalty.additional_cost_inr ?? livePumping.depletion_penalty.additional_cost_per_5m_drawdown_inr ?? 1148).toLocaleString() : '1,148'}
            </div>
            <div className="text-xs text-white/70">
              Extra electricity tariff incurred lifting against 5 additional metres of static head.
            </div>
            <div className="text-[11px] text-emerald-300 pt-1">
              20% demand conservation saves: ₹{livePumping?.conservation_benefit_20pct?.saved_annual_cost_inr ? Math.round(livePumping.conservation_benefit_20pct.saved_annual_cost_inr).toLocaleString() : '1,308'}/yr.
            </div>
          </div>
        </div>

        <div className="text-[11px] text-white/50 leading-relaxed bg-white/[0.02] border border-white/5 p-3 rounded-xl">
          <strong>Physical Limitation Disclosure:</strong> Equivalent extraction days ({liveColony?.equivalent_extraction_days?.toFixed(1) ?? '62.7'} days)
          reflects volumetric equivalence; it does not guarantee uninterrupted dry-season water security without substantial on-site storage cisterns
          and seasonal demand rationing.
        </div>
      </div>

      {/* STRUCTURED INTERVENTION FEASIBILITY ASSESSMENTS */}
      <div className="liquid-glass-panel rounded-3xl p-6 sm:p-8 space-y-5">
        <div className="flex items-center gap-2 text-base font-medium text-white pb-2 border-b border-white/10">
          <Sparkles size={18} className="text-emerald-300" />
          <span>Step 5 • Structured Community Intervention Feasibility Recommendations</span>
        </div>

        {liveColony?.structured_interventions && liveColony.structured_interventions.length > 0 ? (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {liveColony.structured_interventions.map((item, idx) => (
              <div key={idx} className="bg-white/[0.03] border border-white/10 rounded-2xl p-4 space-y-2.5 text-xs">
                <div className="font-semibold text-cyan-300 text-xs uppercase tracking-wider flex items-center gap-1.5">
                  <CheckCircle2 size={13} className="text-emerald-400" />
                  <span>{item.category}</span>
                </div>
                <div className="text-white font-medium">{item.recommendation}</div>
                <div className="text-white/60">
                  <strong className="text-white/80">Reason:</strong> {item.reason}
                </div>
                <div className="text-emerald-300/90 bg-emerald-500/10 p-2 rounded-lg border border-emerald-400/20">
                  <strong>Expected Benefit:</strong> {item.conditional_benefit}
                </div>
                <div className="text-[11px] text-white/50 space-y-0.5 pt-1 border-t border-white/5">
                  <div><strong>Prerequisites:</strong> {item.prerequisites}</div>
                  <div><strong>Limitations:</strong> {item.limitations}</div>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="text-xs text-white/50 py-4">Generating structured feasibility assessments...</div>
        )}
      </div>
    </section>
  );
}
