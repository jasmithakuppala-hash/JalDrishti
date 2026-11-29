import { useEffect, useState } from 'react';
import {
  Compass,
  MapPin,
  Radio,
  ShieldCheck,
  AlertCircle,
  Sliders,
} from 'lucide-react';
import { api, GeoJsonStationFeature, LocationAquiferResponse } from '../services/api';
import InteractiveGISMap from './InteractiveGISMap';

interface VirtualMonitoringAndGISProps {
  selectedStationKey?: string;
  onSelectStationKey?: (key: string) => void;
  onNavigateToForecast?: (key: string) => void;
}

export default function VirtualMonitoringAndGIS({
  selectedStationKey,
  onSelectStationKey,
  onNavigateToForecast,
}: VirtualMonitoringAndGISProps = {}) {
  const [selectedStation, setSelectedStation] = useState<GeoJsonStationFeature | null>(null);
  const [locationAquifer, setLocationAquifer] = useState<LocationAquiferResponse | null>(null);
  const [isAquiferLoading, setIsAquiferLoading] = useState<boolean>(false);

  // Configurable Specific Yield Evidence State
  const [syWeathered, setSyWeathered] = useState<number>(0.025);
  const [syFractured, setSyFractured] = useState<number>(0.015);

  // Live Backend Data States
  const [liveStations, setLiveStations] = useState<GeoJsonStationFeature[]>([]);
  const [liveSensors, setLiveSensors] = useState<any[]>([]);
  const [coverageSummary, setCoverageSummary] = useState<any>(null);
  const [apiError, setApiError] = useState<string | null>(null);

  useEffect(() => {
    let isMounted = true;
    async function loadData() {
      try {
        const [stationsRes, sensorRecsRes, gapsRes] = await Promise.all([
          api.getStations(),
          api.getSensorRecommendations(15),
          api.getCoverageGaps(2.0),
        ]);
        if (isMounted) {
          setLiveStations(stationsRes.features || []);
          setLiveSensors(sensorRecsRes.features || []);
          setCoverageSummary(gapsRes.summary || null);
          if (stationsRes.features?.length > 0) {
            const matched = selectedStationKey
              ? stationsRes.features.find((f) => f.properties.station_key === selectedStationKey)
              : null;
            setSelectedStation(matched || stationsRes.features[0]);
          }
          setApiError(null);
        }
      } catch (err: any) {
        if (isMounted) {
          console.warn('Backend unavailable, showing verified baseline stations:', err);
          setApiError(err.message || 'Unable to connect to live GIS endpoint');
        }
      }
    }
    loadData();
    return () => {
      isMounted = false;
    };
  }, []);

  // Synchronize external selectedStationKey changes to internal selectedStation
  useEffect(() => {
    if (selectedStationKey && liveStations.length > 0) {
      const matched = liveStations.find((f) => f.properties.station_key === selectedStationKey);
      if (matched && matched.properties.station_key !== selectedStation?.properties?.station_key) {
        setSelectedStation(matched);
      }
    }
  }, [selectedStationKey, liveStations, selectedStation]);

  // Fetch documented hydrogeological intelligence dynamically for the selected station
  useEffect(() => {
    let isMounted = true;
    async function fetchAquiferIntelligence() {
      const targetStation = selectedStation || (selectedStationKey ? liveStations.find(f => f.properties.station_key === selectedStationKey) : null);
      if (!targetStation) return;

      setLocationAquifer(null);
      setIsAquiferLoading(true);
      try {
        const res = await api.getAquiferByLocation({
          station_key: targetStation.properties.station_key,
          lat: targetStation.geometry.coordinates[1],
          lon: targetStation.geometry.coordinates[0],
          mandal: targetStation.properties.mandal
        });
        if (isMounted) {
          setLocationAquifer(res);
          setIsAquiferLoading(false);
        }
      } catch (err) {
        console.warn('Aquifer intelligence lookup error:', err);
        if (isMounted) setIsAquiferLoading(false);
      }
    }
    fetchAquiferIntelligence();
    return () => {
      isMounted = false;
    };
  }, [selectedStation?.properties?.station_key, selectedStationKey, liveStations]);

  const baselineCoveragePct = coverageSummary
    ? Math.round((coverageSummary.monitored_within_1_5km / coverageSummary.total_wards) * 100)
    : 'Unavailable';

  const handleWardSelect = (_name: string, properties: {ward_id: string}) => {
    const station = liveStations.find(st => st.properties.ward_ids_2018.split(/[;,|]/).includes(properties.ward_id));
    setSelectedStation(station || null);
    setLocationAquifer(null);
    onSelectStationKey?.(station?.properties.station_key || 'unmonitored_blind_spot');
  };

  return (
    <section className="py-10 sm:py-12 px-5 sm:px-10 max-w-7xl mx-auto space-y-8">
      {/* View Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-5">
        <div className="space-y-2">
          <div className="inline-flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-cyan-300">
            <Compass size={14} />
            <span>Pillar 2 • P0 Essential • Features 3, 5, 6, 7</span>
          </div>
          <h1 className="text-2xl sm:text-4xl font-medium text-white tracking-tight">
            Interactive GIS & Virtual Groundwater Monitoring
          </h1>
          <p className="text-sm text-white/65 max-w-3xl leading-relaxed">
            High-fidelity interactive GIS canvas rendering actual 2018 GHMC municipal ward polygons, 97 screened
            monitoring stations, unmonitored coverage gaps, and candidate sensor placements.
          </p>
          {apiError && (
            <div className="inline-flex items-center gap-2 text-xs text-amber-300 bg-amber-400/10 px-3 py-1.5 rounded-lg border border-amber-400/20">
              <AlertCircle size={13} />
              <span>Backend notice: {apiError}. Rendering baseline snapshot.</span>
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs text-white/70 bg-white/[0.04] p-2.5 rounded-2xl border border-white/10">
          <span>Total Stations: <strong className="text-cyan-300 font-semibold">{liveStations.length || 'Unavailable'}</strong></span>
          <span>•</span>
          <span>Ward centres within 1.5 km: <strong className="text-emerald-300 font-semibold">{baselineCoveragePct}%</strong></span>
          <span>•</span>
          <span className="text-white/50">Continuous raster surfaces masked</span>
        </div>
      </div>

      {/* Main Interactive Map & Intelligence Layout */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Full Interactive Leaflet Canvas */}
        <div className="lg:col-span-8 space-y-4">
          <InteractiveGISMap
            stations={liveStations}
            selectedStationKey={selectedStation?.properties.station_key || selectedStationKey}
            onSelectStation={(st) => {
              setSelectedStation(st);
              onSelectStationKey?.(st.properties.station_key);
            }}
            onSelectWard={handleWardSelect}
            candidateSensors={liveSensors}
            height="560px"
          />

          {/* Interactive Selected Station Intelligence Bar */}
          {selectedStation && (
            <div className="liquid-glass-panel rounded-2xl p-4 flex flex-wrap items-center justify-between gap-4 text-xs">
              <div className="space-y-0.5">
                <div className="flex items-center gap-2">
                  <span className="font-semibold text-sm text-white">{selectedStation.properties.name}</span>
                  <span className="text-[10px] px-2 py-0.5 rounded-full bg-cyan-500/20 text-cyan-200 border border-cyan-400/30 uppercase font-medium">
                    {selectedStation.properties.network}
                  </span>
                  <span className="text-white/50 font-mono text-[11px]">{selectedStation.properties.station_key}</span>
                </div>
                <div className="text-white/60">
                  Mandal: <strong className="text-white/80">{selectedStation.properties.mandal}</strong> • 
                  Coordinates: <strong className="text-white/80">{selectedStation.geometry.coordinates[1].toFixed(4)}°N, {selectedStation.geometry.coordinates[0].toFixed(4)}°E</strong> • 
                  Freshness: <strong className="text-cyan-300 capitalize">{selectedStation.properties.latest_observation?.freshness_status}</strong>
                </div>
              </div>

              <div className="flex items-center gap-3">
                <div className="text-right">
                  <div className="text-white/50 text-[11px]">Latest Reading</div>
                  <div className="font-medium text-white text-base">
                    {selectedStation.properties.latest_observation?.value !== null
                      ? `${selectedStation.properties.latest_observation?.value?.toFixed(2)} m`
                      : 'Unavailable'}
                  </div>
                </div>
                <div className="text-[10px] text-white/50 max-w-xs border-l border-white/10 pl-3 italic">
                  {selectedStation.properties.measurement_reference}
                </div>
                {onNavigateToForecast && (
                  <button
                    type="button"
                    onClick={() => onNavigateToForecast(selectedStation.properties.station_key)}
                    className="ml-2 px-3 py-2 rounded-xl bg-cyan-400 hover:bg-cyan-300 text-slate-950 font-semibold text-xs transition-colors shadow-md shadow-cyan-400/20"
                  >
                    View Multi-Horizon Forecast →
                  </button>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Aquifer Intelligence & Configurable Hydrogeology */}
        <div className="lg:col-span-4 space-y-6">
          <div className="liquid-glass-panel rounded-3xl p-6 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-medium text-cyan-300">
                <ShieldCheck size={15} />
                <span>Feature 7 • Aquifer-Aware Intelligence</span>
              </div>
              <span
                className={`px-2.5 py-0.5 rounded-full text-[11px] font-medium ${
                  (locationAquifer?.extraction_stage || '').toLowerCase().includes('over-exploited')
                    ? 'bg-rose-500/20 text-rose-200'
                    : 'bg-cyan-500/20 text-cyan-200'
                }`}
              >
                {locationAquifer?.extraction_stage || 'Unavailable'}
              </span>
            </div>

            <div>
              <h2 className="text-xl font-medium text-white flex items-center gap-2">
                {isAquiferLoading
                  ? <span className="text-white/50 animate-pulse text-base">Loading aquifer intelligence…</span>
                  : (locationAquifer?.geographical_area || (selectedStation ? `${selectedStation.properties.name} Hydrogeology` : 'Aquifer unavailable'))}
              </h2>
              <p className="text-xs text-white/55 mt-0.5">
                {locationAquifer ? `${locationAquifer.ward_name} • ${locationAquifer.mandal}` : (selectedStation ? `${selectedStation.properties.mandal || 'Urban Basin'} • ${selectedStation.properties.district || 'Hyderabad Urban Core'}` : 'Location unavailable')}
              </p>
            </div>

            <div className="space-y-2.5 text-xs bg-black/30 rounded-2xl p-4 border border-white/10 leading-relaxed">
              <div>
                <span className="text-white/50">Aquifer System: </span>
                <span className="text-white/90">{locationAquifer?.aquifer_system || 'Unavailable'}</span>
              </div>
              <div>
                <span className="text-white/50">Geological Profile: </span>
                <span className="text-white/85">{locationAquifer?.geological_profile || 'Unavailable'}</span>
              </div>
              <div>
                <span className="text-white/50">Fracture Zone Depth: </span>
                <span className="text-white/90">{locationAquifer?.fracture_depth_range || 'Unavailable'}</span>
              </div>
              <div>
                <span className="text-white/50">Transmissivity: </span>
                <span className="text-white/90">{locationAquifer?.transmissivity_m2_per_day || 'Unavailable'}</span>
              </div>
              <div>
                <span className="text-white/50">Recharge Mechanism: </span>
                <span className="text-white/85">{locationAquifer?.recharge_mechanism || 'Unavailable'}</span>
              </div>
            </div>

            {/* Authoritative CGWB Assessment Citation Box */}
            {locationAquifer && (
              <div className="rounded-2xl bg-cyan-950/40 border border-cyan-500/20 p-3.5 space-y-1.5 text-xs text-cyan-200/90">
                <div className="flex items-center justify-between text-cyan-300 font-semibold text-[11px]">
                  <span>Authoritative Citation:</span>
                  <span className="text-[10px] bg-cyan-400/20 px-2 py-0.5 rounded text-cyan-200">{locationAquifer.assessment_year}</span>
                </div>
                <p className="text-[11px] leading-relaxed text-white/80">
                  {locationAquifer.source_report} ({locationAquifer.publisher})
                </p>
                <p className="text-[10px] text-cyan-300/70 font-mono">
                  Ref: {locationAquifer.citation} • {locationAquifer.geographical_resolution}
                </p>
              </div>
            )}

            {/* Evidence Limitations Box */}
            <div className="rounded-2xl bg-amber-500/10 border border-amber-400/20 p-3.5 space-y-1 text-xs text-amber-200/90 leading-relaxed">
              <div className="flex items-center gap-1.5 font-semibold text-amber-300 text-[11px]">
                <AlertCircle size={13} />
                <span>Evidence Limitation & Resolution Notice:</span>
              </div>
              <p className="text-[11px] text-white/75">
                {locationAquifer?.evidence_limitations ||
                  'Unavailable'}
              </p>
            </div>

            {/* Configurable Specific Yield Control */}
            <div className="rounded-2xl bg-white/[0.03] border border-white/10 p-3.5 space-y-3 text-xs">
              <div className="flex items-center justify-between text-white/80 font-medium">
                <span className="flex items-center gap-1.5"><Sliders size={13} className="text-cyan-300" /> Specific Yield Assumptions (Sy)</span>
                <span className="text-cyan-300 font-mono">W: {syWeathered.toFixed(3)} • F: {syFractured.toFixed(3)}</span>
              </div>
              <div className="space-y-1">
                <div className="flex justify-between text-[11px] text-white/50">
                  <span>Weathered Granite (0.015 - 0.035):</span>
                  <span>{syWeathered.toFixed(3)}</span>
                </div>
                <input
                  type="range"
                  min={0.015}
                  max={0.035}
                  step={0.001}
                  value={syWeathered}
                  onChange={(e) => setSyWeathered(Number(e.target.value))}
                  className="w-full accent-cyan-400"
                />
              </div>
              <div className="space-y-1">
                <div className="flex justify-between text-[11px] text-white/50">
                  <span>Deep Fractured Hard-Rock (0.010 - 0.025):</span>
                  <span>{syFractured.toFixed(3)}</span>
                </div>
                <input
                  type="range"
                  min={0.010}
                  max={0.025}
                  step={0.001}
                  value={syFractured}
                  onChange={(e) => setSyFractured(Number(e.target.value))}
                  className="w-full accent-amber-400"
                />
              </div>
              <p className="text-[10px] text-white/45 italic leading-snug">
                {locationAquifer?.specific_yield_assumptions ||
                  'Unavailable'}
              </p>
            </div>

            <div className="text-xs text-cyan-200 bg-cyan-500/10 border border-cyan-400/20 rounded-2xl p-3.5 leading-relaxed">
              <strong className="text-cyan-300">Aquifer Management Directive: </strong>
              {locationAquifer?.management_advice || 'Unavailable'}
            </div>
          </div>

          {/* Sensor Placement Recommendations */}
          <div className="liquid-glass-panel rounded-3xl p-6 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-medium text-emerald-300">
                <Radio size={15} />
                <span>Feature 5 • Intelligent Sensor Recommendations</span>
              </div>
              <span className="text-xs text-emerald-300 font-medium">
                {liveSensors.length || 'Unavailable'} Candidate Sites
              </span>
            </div>

            <div className="space-y-2.5 max-h-[220px] overflow-y-auto pr-1">
              {liveSensors.slice(0, 5).map((cs: any) => {
                const recId = cs.properties?.recommendation_id || cs.id;
                const loc = cs.properties?.ward_name || cs.location || 'Municipal Ward';
                const kind = cs.properties?.sensor_type || cs.kind || 'Telemetry Sensor';
                const rat = cs.properties?.rationale || cs.rationale;
                return (
                  <div
                    key={recId}
                    className="rounded-2xl bg-white/[0.04] border border-white/10 p-3 text-xs space-y-1 hover:bg-white/[0.08] transition-colors"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium text-white flex items-center gap-1.5">
                        <MapPin size={13} className="text-emerald-300 shrink-0" />
                        {recId}: {loc}
                      </span>
                    </div>
                    <div className="text-[11px] text-cyan-200/80">{kind}</div>
                    <p className="text-[11px] text-white/65 leading-snug">{rat}</p>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
