import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Brain,
  CheckCircle2,
  ChevronDown,
  Clock,
  Info,
  MapPin,
  Search,
  ShieldAlert,
  TrendingDown,
  X,
} from 'lucide-react';
import {

  HorizonKey,
} from '../data/jaldrishtiData';
import {
  api,
  StationForecastResponse,
  StationHistoryResponse,
  GeoJsonStationFeature,
} from '../services/api';

const ALL_HORIZONS: { key: HorizonKey; label: string; desc: string }[] = [
  { key: '6h', label: '6h', desc: '6-Hour Telemetry (DWLR)' },
  { key: '24h', label: '24h', desc: '24-Hour Telemetry (DWLR)' },
  { key: '7d', label: '7d', desc: '7-Day Telemetry (DWLR)' },
  { key: '15d', label: '15d', desc: '15-Day Telemetry (DWLR)' },
  { key: '30d', label: '30d', desc: '30-Day Telemetry (DWLR)' },
  { key: '60d', label: '60d', desc: '60-Day Telemetry (Advisory Suppressed)' },
  { key: '90d', label: '90d', desc: '90-Day Telemetry (Advisory Suppressed)' },
  { key: 'monthly', label: 'Monthly', desc: '1-Month Manual Survey (Sounder)' },
];

const UNMONITORED_STATION_KEY = 'unmonitored_blind_spot';

type SubTab = 'forecast' | 'warnings' | 'validation';
type NetworkFilter = 'all' | 'telemetry' | 'manual';

interface ForecastAndWarningsProps {
  selectedStationKey?: string;
  onSelectStationKey?: (key: string) => void;
}

export default function ForecastAndWarnings({
  selectedStationKey: propSelectedStationKey,
  onSelectStationKey: propOnSelectStationKey,
}: ForecastAndWarningsProps = {}) {
  const [subTab, setSubTab] = useState<SubTab>('forecast');
  
  // Single Authoritative Station Selection State
  const [internalSelectedKey, setInternalSelectedKey] = useState<string>('telemetry-cfab90d5d8d98424');
  const selectedStationKey = propSelectedStationKey || internalSelectedKey;
  
  const setSelectedStationKey = (key: string) => {
    setInternalSelectedKey(key);
    propOnSelectStationKey?.(key);
  };

  const [selectedHorizon, setSelectedHorizon] = useState<HorizonKey>('24h');
  const [warningFilter, setWarningFilter] = useState<string>('All');

  // Search & Filter States
  const [stationSearch, setStationSearch] = useState<string>('');
  const [networkFilter, setNetworkFilter] = useState<NetworkFilter>('all');
  const [selectedMandal, setSelectedMandal] = useState<string>('all');
  const [selectedDistrict, setSelectedDistrict] = useState<string>('all');
  const [isStationDropdownOpen, setIsStationDropdownOpen] = useState<boolean>(false);

  // Live Backend Data States
  const [stationsList, setStationsList] = useState<GeoJsonStationFeature[]>([]);
  const [liveForecast, setLiveForecast] = useState<StationForecastResponse | null>(null);
  const [liveHistory, setLiveHistory] = useState<StationHistoryResponse | null>(null);
  const [loadingForecast, setLoadingForecast] = useState<boolean>(false);
  const [apiNotice, setApiNotice] = useState<string | null>(null);

  const [benchmarks, setBenchmarks] = useState<Awaited<ReturnType<typeof api.getBenchmarks>>>([]);
  useEffect(() => { api.getBenchmarks().then(setBenchmarks).catch(() => setBenchmarks([])); }, []);

  // Request ID ref for preventing asynchronous race conditions
  const activeReqId = useRef<number>(0);

  // Load exactly the 97 screened stations from backend
  useEffect(() => {
    let isMounted = true;
    async function fetchStations() {
      try {
        const res = await api.getStations();
        if (isMounted && res.features.length > 0) {
          setStationsList(res.features);
          // If current selection is not valid and not unmonitored, default to first station
          const valid = res.features.some((f) => f.properties.station_key === selectedStationKey);
          if (!valid && selectedStationKey !== UNMONITORED_STATION_KEY) {
            setSelectedStationKey(res.features[0].properties.station_key);
          }
        }
      } catch (err: any) {
        console.warn('Backend stations offline:', err);
      }
    }
    fetchStations();
    return () => {
      isMounted = false;
    };
  }, []);

  const isUnmonitored = selectedStationKey === UNMONITORED_STATION_KEY;

  // Selected station metadata derived from station catalog
  const currentStation = useMemo(() => {
    if (isUnmonitored) {
      return {
        properties: {
          station_key: UNMONITORED_STATION_KEY,
          station_id: 'HYD-UN-000',
          name: 'Unmonitored location',
          network: 'unmonitored',
          district: 'Unavailable',
          mandal: 'Unavailable',
          latitude: null,
          longitude: null,
          station_role: 'observational_gap',
          measurement_reference: 'No Sensor Deployed',
        },
        geometry: { coordinates: [] },
      } as any;
    }
    return stationsList.find((s) => s.properties.station_key === selectedStationKey) || stationsList[0] || null;
  }, [stationsList, selectedStationKey, isUnmonitored]);

  const currentNetwork = currentStation?.properties.network || 'telemetry';

  // Extract unique mandals and districts for filters
  const uniqueMandals = useMemo(() => {
    const s = new Set<string>();
    stationsList.forEach((st) => {
      if (st.properties.mandal) s.add(st.properties.mandal.trim());
    });
    return Array.from(s).sort();
  }, [stationsList]);

  const uniqueDistricts = useMemo(() => {
    const s = new Set<string>();
    stationsList.forEach((st) => {
      if (st.properties.district) s.add(st.properties.district.trim());
    });
    return Array.from(s).sort();
  }, [stationsList]);

  // Filtered operational station catalogue (exactly 97 stations screened)
  const filteredStations = useMemo(() => {
    return stationsList.filter((s) => {
      if (networkFilter !== 'all' && s.properties.network !== networkFilter) return false;
      if (selectedMandal !== 'all' && s.properties.mandal !== selectedMandal) return false;
      if (selectedDistrict !== 'all' && s.properties.district !== selectedDistrict) return false;
      if (stationSearch.trim()) {
        const term = stationSearch.toLowerCase();
        const nameMatch = s.properties.name.toLowerCase().includes(term);
        const idMatch = s.properties.station_id.toLowerCase().includes(term);
        const mandalMatch = (s.properties.mandal || '').toLowerCase().includes(term);
        const distMatch = (s.properties.district || '').toLowerCase().includes(term);
        return nameMatch || idMatch || mandalMatch || distMatch;
      }
      return true;
    });
  }, [stationsList, networkFilter, selectedMandal, selectedDistrict, stationSearch]);

  // Check supported horizons
  const isHorizonSupported = (h: HorizonKey): boolean => {
    if (isUnmonitored) return false;
    if (currentNetwork === 'manual') return h === 'monthly';
    if (currentNetwork === 'telemetry') return h !== 'monthly';
    return false;
  };

  // Enforce supported horizon when network changes
  useEffect(() => {
    if (isUnmonitored) return;
    if (currentNetwork === 'manual' && selectedHorizon !== 'monthly') {
      setSelectedHorizon('monthly');
    } else if (currentNetwork === 'telemetry' && selectedHorizon === 'monthly') {
      setSelectedHorizon('24h');
    }
  }, [currentNetwork, isUnmonitored]);

  // Race-Condition-Proof Forecast and History Loading
  useEffect(() => {
    if (!selectedStationKey) return;

    const reqId = ++activeReqId.current;
    setLoadingForecast(true);
    setLiveForecast(null); // Clear stale forecast immediately
    setLiveHistory(null);  // Clear stale history immediately

    const queryHorizon = selectedHorizon === 'monthly' ? 'monthly' : selectedHorizon;

    api.getForecast(selectedStationKey, queryHorizon).then(async fc => [fc, await api.getStationHistory(selectedStationKey, 12, fc.is_unmonitored ? undefined : fc.latest_observation_time)] as const)
      .then(([fc, hist]) => {
        if (reqId === activeReqId.current) {
          setLiveForecast(fc);
          setLiveHistory(hist);
          setLoadingForecast(false);
          setApiNotice(null);
        }
      })
      .catch((err: any) => {
        if (reqId === activeReqId.current) {
          setLoadingForecast(false);
          setApiNotice(err.message || 'Error communicating with JalDrishti Intelligence API');
        }
      });
  }, [selectedStationKey, selectedHorizon]);

  const warnings = useMemo(() => {
    if (!liveForecast) return [];
    const stale = (currentStation?.properties.latest_observation?.freshness_status || 'no_data') !== 'fresh';
    const category = isUnmonitored ? 'Coverage Gap' : stale ? 'Stale Monitoring Data' :
      liveForecast.significant_change_detection?.event_detected ? 'Concerning Predicted Change' : 'Measurement Reliability';
    const action = isUnmonitored || stale ? 'Authorities: obtain a current field measurement before changing extraction or supply. Residents: report changes in well availability.' :
      liveForecast.significant_change_detection?.event_detected ? 'Verify the change locally. Review pumping schedules and alternative supply if a decline is confirmed.' :
      'Continue routine monitoring and household conservation.';
    return [{id: selectedStationKey, category, location: liveForecast.station_name,
      evidence: liveForecast.advisory.message, uncertainty: liveForecast.datum_note,
      severity: liveForecast.advisory.alert_level === 'WARNING' || stale ? 'Warning' : 'Information', recommendedAction: action}];
  }, [liveForecast, currentStation, selectedStationKey, isUnmonitored]);
  const filteredWarnings = warnings.filter(w => warningFilter === 'All' || w.category === warningFilter);

  // SVG Chart Geometry constructed from genuine observations and conformal intervals
  const chartGeometry = useMemo(() => {
    if (isUnmonitored || !liveForecast || liveForecast.current_value === null || !liveHistory) {
      return null;
    }

    const observations = liveHistory.observations || [];
    if (observations.length === 0) return null;

    const width = 680;
    const height = 260;
    const padX = 55;
    const padY = 30;

    const observedPoints = observations.map((o) => o.value);
    const meanForecast = [liveForecast.predicted_level_m ?? liveForecast.current_value];

    if (liveForecast.uncertainty?.hw_80 == null) return null;
    const hw90 = liveForecast.uncertainty.interval_width / 2;
    const hw80 = liveForecast.uncertainty.hw_80;

    const ci90Low = [meanForecast[0] - hw90];
    const ci90High = [meanForecast[0] + hw90];
    const ci80Low = [meanForecast[0] - hw80];
    const ci80High = [meanForecast[0] + hw80];

    const fcLabel = selectedHorizon === 'monthly' ? '+1 Month' : `+${selectedHorizon}`;

    const allPoints = [...observedPoints, ...ci90Low, ...ci90High, ...meanForecast];
    const minVal = Math.floor(Math.min(...allPoints) - 0.5);
    const maxVal = Math.ceil(Math.max(...allPoints) + 0.5);
    const span = Math.max(1, maxVal - minVal);

    const totalCount = observedPoints.length + 1;
    const xAt = (idx: number) => padX + (idx / Math.max(1, totalCount - 1)) * (width - padX * 2);
    const yAt = (val: number) => padY + ((val - minVal) / span) * (height - padY * 2);

    const obsCoords = observations.map((obs, i) => ({
      x: xAt(i),
      y: yAt(obs.value),
      label: obs.timestamp ? obs.timestamp.slice(5, 10) : `T-${observations.length - i}`,
      val: obs.value,
    }));

    const lastObs = obsCoords[obsCoords.length - 1] || { x: padX, y: height / 2, val: liveForecast.current_value };
    const fcX = xAt(observedPoints.length);

    const fcCoords = [
      {
        x: fcX,
        yMean: yAt(meanForecast[0]),
        y80Low: yAt(ci80Low[0]),
        y80High: yAt(ci80High[0]),
        y90Low: yAt(ci90Low[0]),
        y90High: yAt(ci90High[0]),
        label: fcLabel,
        mean: meanForecast[0],
      },
    ];

    const obsPath = obsCoords.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x} ${p.y}`).join(' ');
    const fcPath = `M ${lastObs.x} ${lastObs.y} L ${fcCoords[0].x} ${fcCoords[0].yMean}`;

    const ci90Polygon = `${lastObs.x},${lastObs.y} ${fcCoords[0].x},${fcCoords[0].y90Low} ${fcCoords[0].x},${fcCoords[0].y90High}`;
    const ci80Polygon = `${lastObs.x},${lastObs.y} ${fcCoords[0].x},${fcCoords[0].y80Low} ${fcCoords[0].x},${fcCoords[0].y80High}`;

    return {
      width,
      height,
      minVal,
      maxVal,
      obsCoords,
      fcCoords,
      obsPath,
      fcPath,
      ci90Polygon,
      ci80Polygon,
      lastObs,
    };
  }, [isUnmonitored, liveForecast, liveHistory, selectedHorizon]);

  return (
    <section className="py-10 sm:py-12 px-5 sm:px-10 max-w-7xl mx-auto space-y-8">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6">
        <div className="space-y-2">
          <div className="inline-flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-cyan-300">
            <Activity size={14} />
            <span>Pillar 1 • P0 Essential • Features 1, 2, 13, 15, 18</span>
          </div>
          <h1 className="text-2xl sm:text-4xl font-medium text-white tracking-tight">
            Groundwater Forecasting, Uncertainty & Early Warnings
          </h1>
          <p className="text-sm text-white/65 max-w-2xl leading-relaxed">
            Station-specific multi-horizon forecasts with 80% and 90% split-conformal prediction intervals,
            live data freshness indicators, model-derived XAI reasoning, and transparent scientific validation.
          </p>
        </div>

        {/* Sub-Navigation Tabs */}
        <div className="inline-flex liquid-glass-panel rounded-full p-1 self-start">
          <button
            type="button"
            onClick={() => setSubTab('forecast')}
            className={`px-4 py-2 rounded-full text-xs font-medium transition-colors ${
              subTab === 'forecast' ? 'bg-white text-black font-semibold' : 'text-white/75 hover:text-white'
            }`}
          >
            Forecast & XAI
          </button>
          <button
            type="button"
            onClick={() => setSubTab('warnings')}
            className={`px-4 py-2 rounded-full text-xs font-medium transition-colors ${
              subTab === 'warnings' ? 'bg-white text-black font-semibold' : 'text-white/75 hover:text-white'
            }`}
          >
            Early Warnings ({warnings.length})
          </button>
          <button
            type="button"
            onClick={() => setSubTab('validation')}
            className={`px-4 py-2 rounded-full text-xs font-medium transition-colors ${
              subTab === 'validation' ? 'bg-white text-black font-semibold' : 'text-white/75 hover:text-white'
            }`}
          >
            Model Validation
          </button>
        </div>
      </div>

      {/* Model Attribution & Datum Transparency Banner */}
      <div className="liquid-glass-panel rounded-2xl px-5 py-3.5 text-xs text-cyan-200/90 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5">
        <div className="flex items-center gap-2">
          <Info size={16} className="shrink-0 text-cyan-300" />
          <span>
            {isUnmonitored ? (
              <span className="text-amber-200">
                Forecast withheld for a location without a screened monitoring station.
              </span>
            ) : liveForecast ? (
              <span>
                <strong className="text-white">Numerical Engine:</strong> {liveForecast.model_metadata.numerical_algorithm} •{' '}
                <strong className="text-white">Directional Classifier:</strong> {liveForecast.directional_classification?.model_name || 'Unavailable'} •{' '}
                <strong className="text-white">Vertical Datum:</strong> {liveForecast.reference_datum}
              </span>
            ) : (
              apiNotice || 'Connecting to JalDrishti Intelligence API...'
            )}
          </span>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          {isUnmonitored ? (
            <span className="bg-amber-500/20 text-amber-200 border border-amber-400/30 px-2.5 py-0.5 rounded-full text-[11px] font-medium">
              Forecast Withheld
            </span>
          ) : liveForecast?.advisory.status === 'SUPPRESSED' ? (
            <span className="bg-amber-500/20 text-amber-200 border border-amber-400/30 px-2.5 py-0.5 rounded-full text-[11px] font-medium">
              Spatial Advisory Suppressed ({liveForecast.horizon})
            </span>
          ) : (
            <span className="bg-cyan-500/20 text-cyan-200 border border-cyan-400/30 px-2.5 py-0.5 rounded-full text-[11px] font-medium">
              {liveForecast ? "Calibrated 90% prediction interval" : "Forecast unavailable"}
            </span>
          )}
        </div>
      </div>

      {subTab === 'forecast' && (
        <div className="liquid-glass-panel rounded-3xl p-6 sm:p-8 space-y-8">
          {/* Primary Station Architecture: Searchable 97-Station Catalogue + Blind Spot Link */}
          <div className="space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div>
                <h3 className="text-sm font-semibold text-white uppercase tracking-wider flex items-center gap-2">
                  <MapPin size={16} className="text-cyan-300" />
                  Screened Monitoring Stations (97 Registered Wells)
                </h3>
                <p className="text-xs text-white/50 mt-0.5">
                  65 Digital Pressure Transducers (DWLR) + 32 Monthly Sounder Observation Wells
                </p>
              </div>

              <div className="flex items-center gap-2 self-start sm:self-auto">
                <button
                  type="button"
                  onClick={() => setIsStationDropdownOpen(!isStationDropdownOpen)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-cyan-400 text-slate-950 font-semibold text-xs transition-colors hover:bg-cyan-300 shadow-md shadow-cyan-400/20"
                >
                  <Search size={13} />
                  <span>Search & Switch Station</span>
                  <ChevronDown size={14} className={`transform transition-transform ${isStationDropdownOpen ? 'rotate-180' : ''}`} />
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setSelectedStationKey(UNMONITORED_STATION_KEY);
                    setIsStationDropdownOpen(false);
                  }}
                  className={`px-3 py-1.5 rounded-xl border text-xs font-medium transition-colors ${
                    isUnmonitored
                      ? 'bg-amber-400 text-slate-950 border-amber-300 font-semibold shadow-md shadow-amber-400/20'
                      : 'bg-amber-500/10 text-amber-200 border-amber-400/30 hover:bg-amber-500/20'
                  }`}
                >
                  Inspect Blind Spot
                </button>
              </div>
            </div>

            {/* Currently Active Station Display Card */}
            {currentStation && (
              <div className="rounded-2xl bg-white/[0.04] border border-white/10 p-4 flex flex-wrap items-center justify-between gap-4">
                <div className="space-y-1">
                  <div className="flex items-center gap-2.5">
                    <span className="text-base font-semibold text-white">
                      {currentStation.properties.name}
                    </span>
                    <span
                      className={`px-2 py-0.5 rounded text-[10px] font-semibold uppercase tracking-wider ${
                        isUnmonitored
                          ? 'bg-amber-500/20 text-amber-200 border border-amber-400/30'
                          : currentNetwork === 'telemetry'
                          ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-400/30'
                          : 'bg-indigo-500/20 text-indigo-200 border border-indigo-400/30'
                      }`}
                    >
                      {isUnmonitored ? 'Observational Blind Spot' : currentNetwork}
                    </span>
                    <span className="text-white/40 font-mono text-xs">
                      #{currentStation.properties.station_id || currentStation.properties.station_key}
                    </span>
                  </div>
                  <div className="text-xs text-white/60">
                    Mandal: <strong className="text-white/85">{currentStation.properties.mandal || 'N/A'}</strong> • 
                    District: <strong className="text-white/85">{currentStation.properties.district || 'Unavailable'}</strong> • 
                    Coordinates (lat, lon): <strong className="text-white/85">
                      {isUnmonitored ? "Unavailable" : currentStation.geometry.coordinates.slice().reverse().map((v: number) => v.toFixed(4)).join(", ")}
                    </strong>
                  </div>
                </div>

                <div className="flex items-center gap-2">
                  <div className="text-right text-xs">
                    <div className="text-white/50 text-[11px]">Measurement Reference</div>
                    <div className="font-mono text-cyan-300 text-[11px]">
                      {isUnmonitored ? 'No Sensor Deployed' : (currentNetwork === 'telemetry' ? 'Sensor Datum Unverified' : 'Ground Surface (m bgl)')}
                    </div>
                  </div>
                </div>
              </div>
            )}

            {/* Searchable Station Selector Popover */}
            {isStationDropdownOpen && (
              <div className="rounded-2xl bg-slate-950/95 border border-cyan-500/30 p-4 space-y-3.5 shadow-2xl backdrop-blur-xl animate-in fade-in duration-150">
                {/* Search Bar & Network Filters */}
                <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-3">
                  <div className="relative flex-1">
                    <Search size={14} className="absolute left-3 top-1/2 transform -translate-y-1/2 text-white/40" />
                    <input
                      type="text"
                      placeholder="Search 97 monitoring stations by name, ID, mandal, district..."
                      value={stationSearch}
                      onChange={(e) => setStationSearch(e.target.value)}
                      className="w-full bg-black/60 border border-white/15 rounded-xl pl-9 pr-8 py-2 text-xs text-white placeholder-white/40 focus:outline-none focus:border-cyan-400"
                    />
                    {stationSearch && (
                      <button
                        type="button"
                        onClick={() => setStationSearch('')}
                        className="absolute right-2.5 top-1/2 transform -translate-y-1/2 text-white/40 hover:text-white"
                      >
                        <X size={13} />
                      </button>
                    )}
                  </div>

                  <div className="inline-flex rounded-xl bg-white/5 p-1 text-xs shrink-0">
                    <button
                      type="button"
                      onClick={() => setNetworkFilter('all')}
                      className={`px-3 py-1.5 rounded-lg transition-colors ${
                        networkFilter === 'all' ? 'bg-white text-black font-semibold' : 'text-white/60 hover:text-white'
                      }`}
                    >
                      All (97)
                    </button>
                    <button
                      type="button"
                      onClick={() => setNetworkFilter('telemetry')}
                      className={`px-3 py-1.5 rounded-lg transition-colors ${
                        networkFilter === 'telemetry' ? 'bg-cyan-400 text-slate-950 font-semibold' : 'text-white/60 hover:text-white'
                      }`}
                    >
                      Telemetry (65)
                    </button>
                    <button
                      type="button"
                      onClick={() => setNetworkFilter('manual')}
                      className={`px-3 py-1.5 rounded-lg transition-colors ${
                        networkFilter === 'manual' ? 'bg-indigo-400 text-slate-950 font-semibold' : 'text-white/60 hover:text-white'
                      }`}
                    >
                      Manual (32)
                    </button>
                  </div>
                </div>

                {/* Mandal & District Filter Row */}
                <div className="flex flex-wrap items-center gap-3 text-xs">
                  <div className="flex items-center gap-1.5">
                    <span className="text-white/50">Mandal:</span>
                    <select
                      value={selectedMandal}
                      onChange={(e) => setSelectedMandal(e.target.value)}
                      className="bg-black/60 border border-white/15 rounded-lg px-2.5 py-1 text-xs text-white focus:outline-none focus:border-cyan-400"
                    >
                      <option value="all">All Mandals ({uniqueMandals.length})</option>
                      {uniqueMandals.map((m) => (
                        <option key={m} value={m}>{m}</option>
                      ))}
                    </select>
                  </div>

                  <div className="flex items-center gap-1.5">
                    <span className="text-white/50">District:</span>
                    <select
                      value={selectedDistrict}
                      onChange={(e) => setSelectedDistrict(e.target.value)}
                      className="bg-black/60 border border-white/15 rounded-lg px-2.5 py-1 text-xs text-white focus:outline-none focus:border-cyan-400"
                    >
                      <option value="all">All Districts ({uniqueDistricts.length})</option>
                      {uniqueDistricts.map((d) => (
                        <option key={d} value={d}>{d}</option>
                      ))}
                    </select>
                  </div>
                </div>

                {/* Stations List Grid */}
                <div className="max-h-64 overflow-y-auto divide-y divide-white/5 pr-1 text-xs">
                  {filteredStations.length === 0 ? (
                    <div className="py-6 text-center text-white/50">
                      No screened monitoring stations match &ldquo;{stationSearch}&rdquo;.
                    </div>
                  ) : (
                    filteredStations.map((st) => {
                      const isSelected = st.properties.station_key === selectedStationKey;
                      const net = st.properties.network;
                      return (
                        <button
                          key={st.properties.station_key}
                          type="button"
                          onClick={() => {
                            setSelectedStationKey(st.properties.station_key);
                            setIsStationDropdownOpen(false);
                          }}
                          className={`w-full py-2.5 px-3 rounded-lg flex items-center justify-between transition-colors text-left ${
                            isSelected ? 'bg-cyan-500/20 text-cyan-200' : 'hover:bg-white/5 text-white/80'
                          }`}
                        >
                          <div className="space-y-0.5">
                            <div className="font-medium text-white flex items-center gap-2">
                              <span>{st.properties.name}</span>
                              <span className="text-[10px] text-white/40">#{st.properties.station_id}</span>
                            </div>
                            <div className="text-[11px] text-white/50">
                              {st.properties.mandal || 'N/A'}, {st.properties.district || 'Unavailable'}
                            </div>
                          </div>
                          <div className="flex items-center gap-2">
                            <span
                              className={`px-2 py-0.5 rounded text-[10px] font-semibold uppercase tracking-wider ${
                                net === 'telemetry'
                                  ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-400/30'
                                  : 'bg-indigo-500/20 text-indigo-300 border border-indigo-400/30'
                              }`}
                            >
                              {net}
                            </span>
                          </div>
                        </button>
                      );
                    })
                  )}
                </div>
              </div>
            )}
          </div>

          {/* Horizon Selection Bar */}
          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs text-white/60">
              <span>Forecast Horizon Selection:</span>
              <span className="text-white/40 text-[11px]">
                {isUnmonitored
                  ? 'All horizons withheld for unmonitored blind spot'
                  : currentNetwork === 'manual'
                  ? 'Manual wells operate exclusively on 1-month survey cycle'
                  : 'Telemetry wells support 6h through 90d horizons'}
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              {ALL_HORIZONS.map((h) => {
                const supported = isHorizonSupported(h.key);
                const active = selectedHorizon === h.key && supported;
                return (
                  <button
                    key={h.key}
                    type="button"
                    disabled={!supported}
                    title={!supported ? `Not available for ${currentNetwork} network` : h.desc}
                    onClick={() => setSelectedHorizon(h.key)}
                    className={`px-3.5 py-2 rounded-xl text-xs font-medium transition-colors ${
                      !supported
                        ? 'bg-white/[0.03] text-white/20 cursor-not-allowed border border-transparent'
                        : active
                        ? 'bg-cyan-400 text-slate-950 font-semibold shadow-md shadow-cyan-400/20'
                        : 'bg-white/10 text-white/80 hover:bg-white/15 border border-white/10'
                    }`}
                  >
                    {h.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* 4 Spacious KPI Summary Cards with Strict Measurement Semantics */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {/* Card 1: Latest Recorded Sensor Reading */}
            <div className="rounded-2xl bg-white/[0.04] border border-white/10 p-5 flex flex-col justify-between">
              <div>
                <div className="text-xs text-white/50">Latest Recorded Sensor Reading</div>
                <div className="text-xl font-semibold text-white mt-1.5 font-mono">
                  {isUnmonitored || liveForecast?.current_value === null || liveForecast?.current_value === undefined
                    ? 'Unavailable'
                    : `${liveForecast.current_value.toFixed(2)} m`}
                </div>
                <div className="text-xs text-cyan-300 font-medium mt-1">
                  {liveForecast?.measurement_type || (currentNetwork === 'telemetry' ? 'Pressure Transducer (DWLR)' : 'Graduated Sounder')}
                </div>
              </div>
              <div className="mt-3 pt-2 border-t border-white/10">
                <span className={`inline-block font-mono text-[10px] px-2 py-0.5 rounded border ${
                  isUnmonitored
                    ? 'bg-amber-500/10 text-amber-300 border-amber-400/30'
                    : currentNetwork === 'telemetry'
                    ? 'bg-amber-500/10 text-amber-200 border-amber-400/30'
                    : 'bg-cyan-500/10 text-cyan-200 border-cyan-400/30'
                }`}>
                  {liveForecast?.reference_datum || (currentNetwork === 'telemetry' ? 'Sensor Datum Unverified' : 'Ground Surface (m bgl)')}
                </span>
                <div className="text-[10px] text-white/45 mt-1 leading-snug">
                  {liveForecast?.datum_note || 'Datum reference note.'}
                </div>
              </div>
            </div>

            {/* Card 2: Predicted Sensor Change */}
            <div className="rounded-2xl bg-white/[0.04] border border-white/10 p-5 flex flex-col justify-between">
              <div>
                <div className="text-xs text-white/50">
                  Predicted Sensor Change ({selectedHorizon === 'monthly' ? 'Monthly' : selectedHorizon})
                </div>
                <div className="text-xl font-semibold text-white mt-1.5 font-mono">
                  {isUnmonitored || liveForecast?.predicted_delta_m === null || liveForecast?.predicted_delta_m === undefined ? (
                    <span className="text-amber-300">Unavailable</span>
                  ) : (
                    <span>
                      {liveForecast.predicted_delta_m >= 0 ? '+' : ''}
                      {liveForecast.predicted_delta_m.toFixed(2)} m
                    </span>
                  )}
                </div>
                <div className="text-xs text-white/85 font-medium mt-1">
                  Predicted Level: <span className="text-cyan-300 font-mono font-semibold">
                    {liveForecast?.predicted_level_m !== null && liveForecast?.predicted_level_m !== undefined
                      ? `${liveForecast.predicted_level_m.toFixed(2)} m`
                      : 'Unavailable'}
                  </span>
                  {liveForecast?.persistence_level_m !== undefined && liveForecast?.persistence_level_m !== null && (
                    <span className="text-white/45 text-[10px] ml-1.5">
                      (Pers: {liveForecast.persistence_level_m.toFixed(2)}m)
                    </span>
                  )}
                </div>
              </div>
              <div className="mt-3 pt-2 border-t border-white/10 text-[11px] text-white/50">
                Algo: <strong className="text-cyan-200">{liveForecast?.model_metadata?.numerical_algorithm || 'Unavailable'}</strong>
                {liveForecast?.directional_classification?.probabilities && (
                  <div className="text-[10px] text-white/40 mt-0.5">
                    Direction: <span className="text-white/70">{liveForecast.directional_classification.predicted_class}</span> (P: {Object.entries(liveForecast.directional_classification.probabilities).map(([k, v]) => `${k.split(' ')[0]}: ${Math.round(v*100)}%`).join(' • ')})
                  </div>
                )}
              </div>
            </div>

            {/* Card 3: Observation Timestamp & Freshness */}
            <div className="rounded-2xl bg-white/[0.04] border border-white/10 p-5 flex flex-col justify-between">
              <div>
                <div className="text-xs text-white/50 flex items-center gap-1.5">
                  <Clock size={13} /> Observation Timestamp
                </div>
                <div className="text-sm font-semibold text-white mt-2 leading-snug font-mono">
                  {isUnmonitored
                    ? 'No Sensor Deployed'
                    : liveForecast?.latest_observation_time
                    ? liveForecast.latest_observation_time.replace('T', ' ')
                    : 'Loading Timestamp...'}
                </div>
                <div className="text-xs text-white/55 mt-1">
                  {isUnmonitored
                    ? 'Observational Blind Spot'
                    : liveForecast?.data_age_days !== undefined && liveForecast?.data_age_days !== null
                    ? `${liveForecast.data_age_days} days before forecast origin; ${liveForecast.observation_age_today_days ?? "unavailable"} days before today`
                    : 'Unavailable'}
                </div>
              </div>
              <div className="mt-3 pt-2 border-t border-white/10 text-[10px] text-white/50 font-mono">
                Flags: {liveForecast?.reliability_flags?.join(', ') || 'Unavailable'}
              </div>
            </div>

            {/* Card 4: Conformal Prediction Uncertainty */}
            <div className="rounded-2xl bg-white/[0.04] border border-white/10 p-5 flex flex-col justify-between">
              <div>
                <div className="text-xs text-white/50">Forecast Uncertainty (90% CI)</div>
                <div
                  className={`text-xl font-semibold mt-1.5 font-mono ${
                    isUnmonitored || !liveForecast?.uncertainty ? 'text-amber-300' : 'text-cyan-300'
                  }`}
                >
                  {isUnmonitored || !liveForecast?.uncertainty
                    ? 'Unavailable'
                    : `±${(liveForecast.uncertainty.interval_width / 2).toFixed(2)} m`}
                </div>
                <div className="text-xs text-white/60 mt-1">
                  {isUnmonitored ? 'No empirical calibration' : 'Split-Conformal Validation'}
                </div>
              </div>
              <div className="mt-3 pt-2 border-t border-white/10 text-[11px] text-white/50">
                {liveForecast?.uncertainty && (
                  <span>
                    80% CI: ±{liveForecast.uncertainty.hw_80?.toFixed(2) || 'Unavailable'} m • 
                    90% CI: ±{liveForecast.uncertainty.hw_90?.toFixed(2) || (liveForecast.uncertainty.interval_width/2).toFixed(2)} m
                  </span>
                )}
              </div>
            </div>
          </div>

          {/* Chart & Explainable AI */}
          {isUnmonitored || liveForecast?.advisory?.status === 'WITHHELD' ? (
            <div className="rounded-2xl border border-amber-400/30 bg-amber-500/10 p-7 flex items-start gap-4">
              <AlertTriangle className="text-amber-300 shrink-0 mt-0.5" size={24} />
              <div className="space-y-2">
                <h3 className="text-base font-medium text-white">
                  Forecast Withheld — Unmonitored Area / Observational Blind Spot
                </h3>
                <p className="text-sm text-white/75 leading-relaxed max-w-2xl">
                  No screened station is selected here. Estimates require local observations.
                </p>
                <div className="pt-2 text-xs text-amber-200/90 font-medium">
                  Recommendation: Prioritize deploying automated piezometric telemetry transducer (Feature 5: Intelligent Sensor Placement).
                </div>
              </div>
            </div>
          ) : !chartGeometry ? (
            <div className="rounded-2xl border border-white/10 bg-white/5 p-8 text-center text-white/60 text-sm">
              {loadingForecast ? 'Executing genuine model inference on station features...' : 'Loading station trajectory...'}
            </div>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              {/* SVG Depth Chart */}
              <div className="lg:col-span-8 rounded-2xl bg-black/35 border border-white/10 p-6 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="text-sm font-medium text-white">
                    Observed vs Predicted Level ({liveForecast?.units || 'meters'})
                  </div>
                  <div className="flex flex-wrap items-center gap-4 text-xs text-white/70">
                    <span className="flex items-center gap-1.5">
                      <span className="h-2 w-4 rounded bg-white inline-block" /> Observed
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="h-2 w-4 rounded bg-cyan-400 inline-block" /> Mean Forecast
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-3 rounded bg-cyan-400/35 inline-block" /> 80% CI
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-3 rounded bg-cyan-400/15 inline-block border border-cyan-400/30" /> 90% CI
                    </span>
                  </div>
                </div>

                <svg
                  viewBox={`0 0 ${chartGeometry.width} ${chartGeometry.height}`}
                  className="w-full h-auto overflow-visible"
                >
                  {/* Grid Lines */}
                  {[0, 0.25, 0.5, 0.75, 1].map((tVal) => {
                    const y = 30 + tVal * (chartGeometry.height - 60);
                    const depthLabel = (
                      chartGeometry.minVal +
                      tVal * (chartGeometry.maxVal - chartGeometry.minVal)
                    ).toFixed(1);
                    return (
                      <g key={tVal}>
                        <line
                          x1={55}
                          x2={chartGeometry.width - 55}
                          y1={y}
                          y2={y}
                          stroke="rgba(255,255,255,0.08)"
                          strokeDasharray="4 4"
                        />
                        <text
                          x={46}
                          y={y + 4}
                          textAnchor="end"
                          fill="rgba(255,255,255,0.5)"
                          fontSize="10.5"
                        >
                          {depthLabel}m
                        </text>
                      </g>
                    );
                  })}

                  {/* Vertical origin divider */}
                  <line
                    x1={chartGeometry.lastObs.x}
                    x2={chartGeometry.lastObs.x}
                    y1={20}
                    y2={chartGeometry.height - 24}
                    stroke="rgba(255,255,255,0.22)"
                    strokeDasharray="3 3"
                  />

                  {/* Uncertainty Polygons */}
                  <polygon points={chartGeometry.ci90Polygon} fill="rgba(34,211,238,0.14)" />
                  <polygon points={chartGeometry.ci80Polygon} fill="rgba(34,211,238,0.28)" />

                  {/* Paths */}
                  <path d={chartGeometry.obsPath} fill="none" stroke="#ffffff" strokeWidth="2.5" />
                  <path
                    d={chartGeometry.fcPath}
                    fill="none"
                    stroke="#22d3ee"
                    strokeWidth="2.5"
                    strokeDasharray="6 4"
                  />

                  {/* Observed Circles */}
                  {chartGeometry.obsCoords.map((p, idx) => (
                    <g key={`obs-${p.label}-${idx}`}>
                      <circle cx={p.x} cy={p.y} r="3.5" fill="#ffffff" />
                      <text
                        x={p.x}
                        y={chartGeometry.height - 6}
                        textAnchor="middle"
                        fill="rgba(255,255,255,0.55)"
                        fontSize="9.5"
                      >
                        {p.label}
                      </text>
                    </g>
                  ))}

                  {/* Forecast Circle & Point */}
                  {chartGeometry.fcCoords.map((p, idx) => (
                    <g key={`fc-${p.label}-${idx}`}>
                      <circle cx={p.x} cy={p.yMean} r="4.5" fill="#22d3ee" stroke="#ffffff" strokeWidth="1.5" />
                      <text
                        x={p.x}
                        y={p.yMean - 10}
                        textAnchor="middle"
                        fill="#a5f3fc"
                        fontSize="11"
                        fontWeight="600"
                      >
                        {p.mean.toFixed(2)}m
                      </text>
                      <text
                        x={p.x}
                        y={chartGeometry.height - 6}
                        textAnchor="middle"
                        fill="#22d3ee"
                        fontSize="10.5"
                        fontWeight="600"
                      >
                        {p.label}
                      </text>
                    </g>
                  ))}
                </svg>

                <p className="text-xs text-white/65 leading-relaxed">
                  <span className="text-white font-medium">Interpretation: </span>
                  {liveForecast?.advisory.message || 'Unavailable'}
                </p>
              </div>

              {/* Explainable AI Panel (Model-Derived Drivers) */}
              <div className="lg:col-span-4 rounded-2xl bg-black/35 border border-white/10 p-6 flex flex-col justify-between gap-6">
                <div className="space-y-4">
                  <div className="flex items-center gap-2 text-sm font-medium text-cyan-300">
                    <Brain size={16} />
                    <span>Explainable AI (Model-Derived Drivers)</span>
                  </div>
                  <p className="text-xs text-white/60 leading-relaxed">
                    Change in predicted-class probability when each observed input is hidden (percentage points). Model{' '}
                    <strong className="text-white/80">{liveForecast?.directional_classification?.model_name || 'Unavailable'}</strong>:
                  </p>
                  
                  {liveForecast?.xai_explanation?.drivers && liveForecast.xai_explanation.drivers.length > 0 ? (
                    <div className="space-y-3.5">
                      {liveForecast.xai_explanation.drivers.map((f) => (
                        <div key={f.factor}>
                          <div className="flex justify-between text-xs mb-1.5">
                            <span className="text-white/85 text-[11px] leading-tight pr-2">{f.factor}</span>
                            <span className="text-white/65 shrink-0 font-medium font-mono">{f.contribution_pct} pp</span>
                          </div>
                          <div className="h-2 w-full rounded-full bg-white/10 overflow-hidden">
                            <div
                              className={`h-full rounded-full ${
                                f.direction === 'decline'
                                  ? 'bg-rose-400'
                                  : f.direction === 'recharge'
                                  ? 'bg-emerald-400'
                                  : 'bg-cyan-400'
                              }`}
                              style={{ width: `${Math.min(100, f.contribution_pct)}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="text-xs text-white/40 italic py-4">Explanation unavailable for this horizon.</div>
                  )}
                </div>

                <div className="pt-4 border-t border-white/10 text-xs text-white/55 leading-relaxed space-y-1.5">
                  <div>
                    <strong className="text-white/80">Numerical Rule: </strong>
                    {liveForecast?.xai_explanation?.forecasting_rule || 'Persistence Baseline (y(t+h) = y(t)) calibrated via empirical conformal residuals.'}
                  </div>
                  <div className="text-[11px] text-white/45">
                    <strong className="text-white/65">Methodology: </strong>
                    Feature importances reflect empirical tree split frequencies across training folds. Model associations do not imply proven single-well causal hydrogeological mechanics.
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {subTab === 'warnings' && (
        <div className="liquid-glass-panel rounded-3xl p-6 sm:p-8 space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-2.5">
              <ShieldAlert size={20} className="text-amber-300" />
              <h2 className="text-xl font-medium text-white">
                Feature 13 • Evidence-Based Early Warning Feed
              </h2>
            </div>

            <select
              value={warningFilter}
              onChange={(e) => setWarningFilter(e.target.value)}
              className="bg-black/50 border border-white/15 rounded-xl px-4 py-2 text-xs text-white focus:outline-none"
            >
              <option value="All">All Alert Categories ({warnings.length})</option>
              <option value="Significant Decline">Significant Decline</option>
              <option value="Concerning Predicted Change">Concerning Predicted Change</option>
              <option value="High Forecast Uncertainty">High Forecast Uncertainty</option>
              <option value="Stale Monitoring Data">Stale Monitoring Data</option>
              <option value="Coverage Gap">Coverage Gap</option>
              <option value="Measurement Reliability">Measurement Reliability</option>
            </select>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            {!filteredWarnings.length && <p>No station advisory available for this filter.</p>}
            {filteredWarnings.map((w) => (
              <div
                key={w.id}
                className="rounded-2xl bg-white/[0.04] border border-white/10 p-5 space-y-3"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span
                    className={`px-2.5 py-0.5 rounded-full text-[11px] font-medium ${
                      String(w.severity) === 'Critical'
                        ? 'bg-rose-500/20 text-rose-200 border border-rose-400/30'
                        : w.severity === 'Warning'
                        ? 'bg-amber-500/20 text-amber-200 border border-amber-400/30'
                        : 'bg-cyan-500/20 text-cyan-200 border border-cyan-400/30'
                    }`}
                  >
                    {w.severity} • {w.category}
                  </span>
                  <span className="text-xs text-white/55">{w.location}</span>
                </div>

                <p className="text-xs text-white/80 leading-relaxed">
                  <span className="text-white/50">Evidence: </span>
                  {w.evidence}
                </p>
                <p className="text-xs text-amber-200/85 leading-relaxed">
                  <span className="text-white/50">Uncertainty: </span>
                  {w.uncertainty}
                </p>
                <div className="text-xs text-cyan-200 flex items-start gap-2 pt-1">
                  <CheckCircle2 size={15} className="shrink-0 mt-0.5" />
                  <span>{w.recommendedAction}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {subTab === 'validation' && (
        <div className="liquid-glass-panel rounded-3xl p-6 sm:p-8 space-y-6">
          <div className="flex items-center gap-2.5">
            <TrendingDown size={20} className="text-cyan-300" />
            <h2 className="text-xl font-medium text-white">
              Feature 18 • Model Transparency & Scientific Validation (Phase B5 Freeze)
            </h2>
          </div>

          <p className="text-sm text-white/65 max-w-3xl leading-relaxed">
            Saved temporal test benchmarks from the Phase B5 numerical and interval tables.
          </p>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="rounded-2xl bg-black/40 border border-white/10 p-5 text-xs space-y-3">
              <div className="flex justify-between">
                <span className="text-white/55">Algorithm Status</span>
                <span className="text-white font-medium">Phase B5 Architecture Freeze</span>
              </div>
              <div className="flex justify-between">
                <span className="text-white/55">Numerical Forecasting Engine</span>
                <span className="text-cyan-300 font-medium">Persistence Baseline (y(t+h) = y(t))</span>
              </div>
              <div className="flex justify-between">
                <span className="text-white/55">Directional Classifiers</span>
                <span className="text-white font-medium">HistGradientBoosting / CatBoost</span>
              </div>
              <div className="flex justify-between">
                <span className="text-white/55">Event Detection</span>
                <span className="text-white font-medium">B5_Dedicated_Event_Detector (τ threshold)</span>
              </div>
              <div className="flex justify-between">
                <span className="text-white/55">Screened Monitoring Network</span>
                <span className="text-white">TSGWD & CGWB (97 physical stations screened)</span>
              </div>
              <div className="flex justify-between">
                <span className="text-white/55">Interval Calibration</span>
                <span className="text-cyan-300">80% & 90% Split Conformal Coverage</span>
              </div>
              <div className="flex justify-between">
                <span className="text-white/55">Spatial Generalization Policy</span>
                <span className="text-amber-300 font-medium">60d/90d Spatial Advisories Suppressed</span>
              </div>
            </div>

            <div className="rounded-2xl bg-black/40 border border-white/10 p-5 overflow-x-auto">
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="border-b border-white/10 text-white/50">
                    <th className="py-2 font-medium">Horizon</th>
                    <th className="py-2 font-medium">Algorithm</th>
                    <th className="py-2 font-medium">MAE (m)</th>
                    <th className="py-2 font-medium">RMSE (m)</th>
                    <th className="py-2 font-medium">90% Cov.</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5 text-white/80">
                  {benchmarks.map(r => <tr key={r.horizon}><td>{r.horizon}</td><td>Persistence</td><td>{r.mae}</td><td>{r.rmse}</td><td>{r.coverage}%</td></tr>)}
                  {!benchmarks.length && <tr><td colSpan={5}>Benchmark unavailable</td></tr>}
                </tbody>
              </table>
              <div className="mt-3 text-[11px] text-white/40">
                *Advisories suppressed for 60d/90d due to high spatial variance. Conformal intervals strictly maintained.
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
