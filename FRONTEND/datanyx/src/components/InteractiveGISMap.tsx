import { useEffect, useState, useMemo } from 'react';
import {
  MapContainer,
  TileLayer,
  GeoJSON,
  CircleMarker,
  Tooltip,
  Popup,
  useMap,
} from 'react-leaflet';
import 'leaflet/dist/leaflet.css';
import {
  Maximize2,
  Minimize2,
  RotateCcw,
  Search,
} from 'lucide-react';
import { api, GeoJsonStationFeature } from '../services/api';

// Center of Hyderabad Metropolitan Area
const HYDERABAD_CENTER: [number, number] = [17.4065, 78.4772];
const DEFAULT_ZOOM = 11;

// Basemap: OpenStreetMap Standard with Dark Filter (no API key required, 100% reliable)
const DARK_TILE_URL = 'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png';
const TILE_ATTRIBUTION =
  '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors';

interface InteractiveGISMapProps {
  stations: GeoJsonStationFeature[];
  selectedStationKey?: string | null;
  onSelectStation?: (station: GeoJsonStationFeature) => void;
  onSelectWard?: (wardName: string, properties: any) => void;
  scenarioImpacts?: Array<{
    station_key: string;
    net_impact_drawdown_m: number;
    stress_severity: string;
  }>;
  candidateSensors?: any[];
  height?: string;
  showScenarioLayer?: boolean;
}

// Controller component to reset map view
function MapViewController({ center, zoom }: { center: [number, number]; zoom: number }) {
  const map = useMap();
  useEffect(() => {
    map.setView(center, zoom);
    // Invalidate map size on view updates to prevent blank grey tiles during tab switches or dynamic layout shifts
    const timer = setTimeout(() => {
      map.invalidateSize();
    }, 100);
    return () => clearTimeout(timer);
  }, [center, zoom, map]);
  return null;
}

export default function InteractiveGISMap({
  stations,
  selectedStationKey,
  onSelectStation,
  onSelectWard,
  scenarioImpacts,
  candidateSensors = [],
  height = '500px',
  showScenarioLayer = false,
}: InteractiveGISMapProps) {
  const [wardsData, setWardsData] = useState<any>(null);
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);

  // Layer Visibility Controls
  const [showTelemetry, setShowTelemetry] = useState<boolean>(true);
  const [showManual, setShowManual] = useState<boolean>(true);
  const [showWards, setShowWards] = useState<boolean>(true);
  const [showCandidateSensors, setShowCandidateSensors] = useState<boolean>(true);
  const [showLabels, setShowLabels] = useState<boolean>(false);

  // Map View State
  const [mapCenter, setMapCenter] = useState<[number, number]>(HYDERABAD_CENTER);
  const [mapZoom, setMapZoom] = useState<number>(DEFAULT_ZOOM);

  // Load actual GHMC 2018 Ward Boundaries GeoJSON
  useEffect(() => {
    let isMounted = true;
    api.getCoverageGaps().then(res => res.geojson)
      .then((data) => {
        if (isMounted) setWardsData(data);
      })
      .catch((err) => console.warn('Could not load /ghmc-wards.geojson:', err));
    return () => {
      isMounted = false;
    };
  }, []);

  // Filter stations based on search query
  const filteredStations = useMemo(() => {
    if (!searchQuery.trim()) return stations;
    const q = searchQuery.toLowerCase();
    return stations.filter(
      (s) =>
        s.properties.name.toLowerCase().includes(q) ||
        s.properties.station_key.toLowerCase().includes(q) ||
        s.properties.mandal.toLowerCase().includes(q)
    );
  }, [stations, searchQuery]);

  // Scenario impact lookup map
  const impactMap = useMemo(() => {
    const map = new Map<string, { drawdown: number; severity: string }>();
    if (scenarioImpacts) {
      for (const imp of scenarioImpacts) {
        map.set(imp.station_key, {
          drawdown: imp.net_impact_drawdown_m,
          severity: imp.stress_severity,
        });
      }
    }
    return map;
  }, [scenarioImpacts]);

  // Handle Ward Styling
  const wardStyle = (feature: any) => {
    const isUnmonitored = feature.properties?.coverage_type === 'UNMONITORED_IN_WARD';
    return {
      fillColor: isUnmonitored ? '#f59e0b' : '#38bdf8',
      fillOpacity: isUnmonitored ? 0.08 : 0.04,
      color: isUnmonitored ? '#d97706' : 'rgba(255,255,255,0.22)',
      weight: 1,
      dashArray: isUnmonitored ? '3, 4' : undefined,
    };
  };

  const handleResetView = () => {
    setMapCenter(HYDERABAD_CENTER);
    setMapZoom(DEFAULT_ZOOM);
    setSearchQuery('');
  };

  const handleStationClick = (st: GeoJsonStationFeature) => {
    const [lon, lat] = st.geometry.coordinates;
    setMapCenter([lat, lon]);
    setMapZoom(13);
    if (onSelectStation) onSelectStation(st);
  };

  return (
    <div
      className={`relative rounded-3xl overflow-hidden border border-white/10 bg-[#070d16] flex flex-col ${
        isFullscreen ? 'fixed inset-4 z-50 shadow-2xl' : ''
      }`}
      style={{ height: isFullscreen ? 'calc(100vh - 32px)' : height }}
    >
      {/* Top Map Toolbar */}
      <div className="bg-[#05080d]/90 backdrop-blur-md border-b border-white/10 px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 z-[400] text-xs">
        <div className="flex items-center gap-2 flex-1 max-w-sm">
          <div className="relative w-full">
            <Search size={13} className="absolute left-3 top-2.5 text-white/40" />
            <input
              type="text"
              placeholder="Search station, mandal or ID..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="w-full bg-white/[0.06] border border-white/15 rounded-xl pl-8 pr-3 py-1.5 text-white placeholder:text-white/40 text-xs focus:outline-none focus:border-cyan-400"
            />
          </div>
        </div>

        {/* Layer Visibility Toggles */}
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => setShowTelemetry((v) => !v)}
            className={`px-2.5 py-1 rounded-lg font-medium transition-colors border ${
              showTelemetry
                ? 'bg-cyan-500/20 text-cyan-200 border-cyan-400/40'
                : 'bg-white/5 text-white/40 border-white/10'
            }`}
          >
            Telemetry
          </button>
          <button
            type="button"
            onClick={() => setShowManual((v) => !v)}
            className={`px-2.5 py-1 rounded-lg font-medium transition-colors border ${
              showManual
                ? 'bg-slate-400/20 text-slate-200 border-slate-300/40'
                : 'bg-white/5 text-white/40 border-white/10'
            }`}
          >
            Manual Wells
          </button>
          <button
            type="button"
            onClick={() => setShowWards((v) => !v)}
            className={`px-2.5 py-1 rounded-lg font-medium transition-colors border ${
              showWards
                ? 'bg-blue-500/20 text-blue-200 border-blue-400/40'
                : 'bg-white/5 text-white/40 border-white/10'
            }`}
          >
            Wards (2018)
          </button>
          <button
            type="button"
            onClick={() => setShowCandidateSensors((v) => !v)}
            className={`px-2.5 py-1 rounded-lg font-medium transition-colors border ${
              showCandidateSensors
                ? 'bg-emerald-500/20 text-emerald-200 border-emerald-400/40'
                : 'bg-white/5 text-white/40 border-white/10'
            }`}
          >
            Sensors (+Recs)
          </button>
          <button
            type="button"
            onClick={() => setShowLabels((v) => !v)}
            className={`px-2.5 py-1 rounded-lg font-medium transition-colors border ${
              showLabels
                ? 'bg-purple-500/20 text-purple-200 border-purple-400/40'
                : 'bg-white/5 text-white/40 border-white/10'
            }`}
          >
            Labels {showLabels ? 'ON' : 'OFF'}
          </button>
        </div>

        {/* Controls */}
        <div className="flex items-center gap-1">
          <button
            type="button"
            title="Reset Map View"
            onClick={handleResetView}
            className="p-1.5 rounded-lg bg-white/5 hover:bg-white/10 text-white/70 hover:text-white transition-colors"
          >
            <RotateCcw size={14} />
          </button>
          <button
            type="button"
            title={isFullscreen ? 'Exit Fullscreen' : 'Fullscreen Map'}
            onClick={() => setIsFullscreen((v) => !v)}
            className="p-1.5 rounded-lg bg-white/5 hover:bg-white/10 text-white/70 hover:text-white transition-colors"
          >
            {isFullscreen ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
          </button>
        </div>
      </div>

      {/* Main Leaflet Map Canvas */}
      <div className="flex-1 w-full h-full relative">
        <MapContainer
          center={mapCenter}
          zoom={mapZoom}
          scrollWheelZoom={true}
          className="dark-tiles"
          style={{ width: '100%', height: '100%', background: '#070d16' }}
        >
          <MapViewController center={mapCenter} zoom={mapZoom} />

          {/* Clean CartoDB Dark Matter Tiles */}
          <TileLayer url={DARK_TILE_URL} attribution={TILE_ATTRIBUTION} maxZoom={18} minZoom={9} />

          {/* Actual 2018 GHMC Municipal Ward Polygons */}
          {showWards && wardsData && (
            <GeoJSON
              data={wardsData}
              style={wardStyle}
              onEachFeature={(feature, layer) => {
                const name = feature.properties?.name || feature.properties?.ward_name || 'GHMC Ward';
                layer.on({
                  click: () => {
                    if (onSelectWard) onSelectWard(name, feature.properties);
                  },
                });
                layer.bindTooltip(
                  `<div class="text-xs font-sans"><strong>${name}</strong><br/><span style="color:#94a3b8">Historical 2018 Municipal Footprint</span></div>`,
                  { sticky: true, opacity: 0.9 }
                );
              }}
            />
          )}

          {/* Screened Stations Layer (97 Verified Locations) */}
          {filteredStations.map((st) => {
            const isTelemetry = st.properties.network === 'telemetry';
            if (isTelemetry && !showTelemetry) return null;
            if (!isTelemetry && !showManual) return null;

            const [lon, lat] = st.geometry.coordinates;
            const isSelected = selectedStationKey === st.properties.station_key;
            const impact = impactMap.get(st.properties.station_key);

            // Determine Marker Color
            let fillColor = isTelemetry ? '#22d3ee' : '#cbd5e1';
            let strokeColor = isSelected ? '#ffffff' : isTelemetry ? '#0891b2' : '#64748b';
            let radius = isSelected ? 8 : 5.5;

            if (showScenarioLayer && impact) {
              if (impact.severity === 'High') {
                fillColor = '#f43f5e';
                strokeColor = '#fda4af';
              } else if (impact.severity === 'Moderate') {
                fillColor = '#fb923c';
                strokeColor = '#fed7aa';
              } else {
                fillColor = '#34d399';
                strokeColor = '#a7f3d0';
              }
            }

            return (
              <CircleMarker
                key={st.properties.station_key}
                center={[lat, lon]}
                radius={radius}
                pathOptions={{
                  fillColor,
                  fillOpacity: 0.85,
                  color: strokeColor,
                  weight: isSelected ? 3 : 1.5,
                }}
                eventHandlers={{
                  click: () => handleStationClick(st),
                }}
              >
                {/* Station Tooltip / Label */}
                {(showLabels || isSelected) && (
                  <Tooltip direction="top" offset={[0, -6]} permanent={showLabels}>
                    <span className="font-mono text-[10px] text-slate-900 font-semibold">
                      {st.properties.name || st.properties.station_key.split('-')[1]?.slice(0, 8)}
                    </span>
                  </Tooltip>
                )}

                {/* Rich Station Intelligence Popup */}
                <Popup className="station-popup">
                  <div className="p-1 space-y-2 text-xs font-sans text-slate-900 max-w-xs">
                    <div className="border-b pb-1.5">
                      <div className="font-semibold text-sm text-cyan-950 flex items-center justify-between">
                        <span>{st.properties.name}</span>
                        <span className="text-[10px] uppercase px-1.5 py-0.5 rounded bg-cyan-100 text-cyan-800 font-medium">
                          {st.properties.network}
                        </span>
                      </div>
                      <div className="text-[11px] text-slate-500 font-mono mt-0.5">
                        Key: {st.properties.station_key}
                      </div>
                    </div>

                    <div className="grid grid-cols-2 gap-2 text-[11px] bg-slate-50 p-2 rounded-lg">
                      <div>
                        <span className="text-slate-500 block">Latest Reading:</span>
                        <span className="font-medium text-slate-800">
                          {st.properties.latest_observation?.value !== null
                            ? `${st.properties.latest_observation?.value?.toFixed(2)} m`
                            : 'Unavailable'}
                        </span>
                      </div>
                      <div>
                        <span className="text-slate-500 block">Freshness:</span>
                        <span className="font-medium text-slate-800 capitalize">
                          {st.properties.latest_observation?.freshness_status}
                        </span>
                      </div>
                      <div>
                        <span className="text-slate-500 block">Mandal:</span>
                        <span className="font-medium text-slate-800">{st.properties.mandal}</span>
                      </div>
                      <div>
                        <span className="text-slate-500 block">Coordinates:</span>
                        <span className="font-medium text-slate-800">
                          {lat.toFixed(3)}, {lon.toFixed(3)}
                        </span>
                      </div>
                    </div>

                    {showScenarioLayer && impact && (
                      <div className="text-[11px] p-2 rounded bg-amber-50 border border-amber-200">
                        <strong className="text-amber-900 block">Scenario Drawdown Impact:</strong>
                        <span className="text-amber-800 font-medium">
                          +{impact.drawdown.toFixed(3)} m ({impact.severity} Stress)
                        </span>
                      </div>
                    )}

                    <div className="text-[10px] text-slate-500 italic">
                      {st.properties.measurement_reference}
                    </div>

                    {onSelectStation && (
                      <button
                        type="button"
                        onClick={() => onSelectStation(st)}
                        className="w-full bg-cyan-700 hover:bg-cyan-800 text-white font-medium py-1.5 rounded text-xs transition-colors"
                      >
                        Open In Forecasting Panel →
                      </button>
                    )}
                  </div>
                </Popup>
              </CircleMarker>
            );
          })}

          {/* Candidate Sensor Recommendations Layer */}
          {showCandidateSensors &&
            candidateSensors.map((cs: any, idx: number) => {
              const coords = cs.geometry?.coordinates;
              const lat = coords ? coords[1] : cs.latitude;
              const lon = coords ? coords[0] : cs.longitude;
              if (!lat || !lon) return null;

              const sid = cs.properties?.recommendation_id || cs.id || `REC-${idx + 1}`;
              const kind = cs.properties?.sensor_type || cs.kind || 'Telemetry Sensor';
              const ward = cs.properties?.ward_name || cs.location || 'Candidate Site';

              return (
                <CircleMarker
                  key={sid}
                  center={[lat, lon]}
                  radius={6}
                  pathOptions={{
                    fillColor: '#34d399',
                    fillOpacity: 0.8,
                    color: '#059669',
                    weight: 2,
                    dashArray: '2, 2',
                  }}
                >
                  <Tooltip direction="top" offset={[0, -5]}>
                    <div className="text-xs font-sans">
                      <strong className="text-emerald-800">+{sid} (Proposed)</strong>
                      <br />
                      <span className="text-slate-600">{kind}</span>
                      <br />
                      <span className="text-slate-500">{ward}</span>
                    </div>
                  </Tooltip>
                </CircleMarker>
              );
            })}
        </MapContainer>

        {/* Real-time Map Legend Overlay */}
        <div className="absolute bottom-3 right-3 bg-[#05080d]/90 backdrop-blur-md border border-white/10 rounded-2xl p-3 z-[400] text-[11px] text-white/80 space-y-1.5 pointer-events-auto">
          <div className="font-medium text-white text-xs border-b border-white/10 pb-1">
            GIS Intelligence Layers
          </div>
          <div className="flex items-center gap-2">
            <span className="w-2.5 h-2.5 rounded-full bg-cyan-400 inline-block" />
            <span>Telemetry Stations (65)</span>
          </div>
          <div className="flex items-center gap-2">
            <span className="w-2.5 h-2.5 rounded-full bg-slate-300 inline-block" />
            <span>Manual Sounding Wells (32)</span>
          </div>
          <div className="flex items-center gap-2">
            <span className="w-2.5 h-2.5 rounded-full border border-amber-400 border-dashed inline-block" />
            <span>Unmonitored Ward Gaps (92)</span>
          </div>
          <div className="flex items-center gap-2">
            <span className="w-2.5 h-2.5 rounded-full bg-emerald-400 inline-block" />
            <span>Proposed Sensors (15 Recs)</span>
          </div>
          {showScenarioLayer && (
            <div className="pt-1 border-t border-white/10 flex items-center gap-2 text-rose-300">
              <span className="w-2.5 h-2.5 rounded-full bg-rose-500 inline-block" />
              <span>Simulated Net Drawdown</span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
