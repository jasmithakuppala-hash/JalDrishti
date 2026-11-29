import { FormEvent, useEffect, useMemo, useState } from 'react';
import {
  Building2,
  CheckCircle2,
  Database,
  Download,
  FileText,
  Globe,
  MessageSquarePlus,
  RefreshCw,
} from 'lucide-react';
import {
  ALL_21_FEATURES,
  CommunityReport,
  LANGUAGES,
  LanguageCode,
  TRANSLATIONS,
} from '../data/jaldrishtiData';
import { AppView } from './Navbar';
import { api, IncidentReportRecord, CommunityBulletin, GeoJsonStationFeature, StationForecastResponse } from '../services/api';

interface PortalsAndRoadmapProps {
  selectedStationKey: string;
  onSelectStationKey: (key: string) => void;
  mode: 'gov-portal' | 'community-portal' | 'features';
  language: LanguageCode;
  onChangeLanguage: (lang: LanguageCode) => void;
  onSelectView: (view: AppView) => void;
}

export default function PortalsAndRoadmap({
  mode, selectedStationKey, onSelectStationKey,
  language,
  onChangeLanguage,
  onSelectView,
}: PortalsAndRoadmapProps) {
  const [refreshQueueNote, setRefreshQueueNote] = useState<string | null>(null);
  
  // Persistent Community Reports from Backend
  const [liveIncidents, setLiveIncidents] = useState<IncidentReportRecord[]>([]);
  const [liveBulletins, setLiveBulletins] = useState<CommunityBulletin[]>([]);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [submitSuccess, setSubmitSuccess] = useState<string | null>(null);

  const [newWard, setNewWard] = useState<string>('Ward 104 — Kondapur');
  const [newIssueType, setNewIssueType] =
    useState<CommunityReport['issueType']>('Increased Tanker Dependency');
  const [newNote, setNewNote] = useState<string>('');

  const t = TRANSLATIONS[language];
  const isRtl = LANGUAGES.find((l) => l.code === language)?.dir === 'rtl';

  // Load persistent incidents from backend SQLite
  useEffect(() => {
    let isMounted = true;
    async function loadData() {
      try {
        const [incRes, bullRes] = await Promise.all([
          api.getIncidents(undefined, 25),
          api.getCommunityAdvisories(language),
        ]);
        if (isMounted) {
          setLiveIncidents(incRes);
          setLiveBulletins(bullRes.bulletins || []);
        }
      } catch (err) {
        console.warn('Backend incidents/bulletins offline:', err);
      }
    }
    loadData();
    return () => { isMounted = false; };
  }, [language]);

  const [stations, setStations] = useState<GeoJsonStationFeature[]>([]);
  const [forecast, setForecast] = useState<StationForecastResponse | null>(null);
  useEffect(() => { api.getStations().then(r => setStations(r.features)).catch(() => setStations([])); }, []);
  const station = stations.find(s => s.properties.station_key === selectedStationKey)?.properties;
  useEffect(() => {
    let active = true;
    setForecast(null);
    if (station) api.getForecast(station.station_key, station.network === 'manual' ? 'monthly' : '24h')
      .then(f => {if (active) setForecast(f);}).catch(() => {if (active) setForecast(null);});
    return () => {active = false;};
  }, [station]);
  const advice = !station ? 'Station evidence unavailable.' :
    station.latest_observation.freshness_status !== 'fresh' ? 'Arrange a new measurement before setting extraction limits. Review coverage for additional monitoring.' :
    forecast?.significant_change_detection?.event_detected ? 'Confirm the change in the field. If supply stress is confirmed, consider staggered pumping, conservation and an alternative supply.' :
    'Continue routine measurement. Consider rainwater harvesting and non-potable reuse after checking site suitability.';
  const incidentReportText = useMemo(() => {
    const reports = liveIncidents.filter(r => station?.mandal && r.locality.toLowerCase().includes(station.mandal.toLowerCase()));
    return [station?.name || 'Station unavailable', station?.mandal, station?.measurement_reference,
      'Observation: ' + (station?.latest_observation.timestamp || 'Unavailable'),
      forecast?.advisory.message || 'Forecast unavailable', advice, 'Community reports in selected mandal (unverified)',
      ...reports.map(r => r.locality + ' - ' + r.description)].filter(Boolean).join('\n');
  }, [station, forecast, liveIncidents, advice]);

  const handleDownloadReport = () => {
    const blob = new Blob([incidentReportText], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `JalDrishti-Incident-Report-${selectedStationKey}.md`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  const handleCommunitySubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!newNote.trim()) return;
    
    setSubmitting(true);
    setSubmitSuccess(null);

    const reportId = `INC_${crypto.randomUUID()}`;


    try {
      await api.submitIncident({
        report_id: reportId,
        reporter_type: 'CITIZEN',
        locality: newWard,
        incident_type: newIssueType.toUpperCase().replace(/\s+/g, '_'),
        description: newNote.trim(),
      });

      setLiveIncidents(await api.getIncidents(undefined, 25));
      setSubmitSuccess('Report successfully submitted and saved to municipal database.');
      setNewNote('');
    } catch (err: any) {
      setSubmitSuccess(err.message || 'Submission or report refresh failed. Check the incident list.');
    } finally {
      setSubmitting(false);
    }
  };

  const mapFeatureToView = (num: number, sectionTarget: string): AppView => {
    if (num === 16 || num === 20 || num === 21) return 'community-portal';
    if (num === 14 || num === 17 || num === 19) return 'gov-portal';
    if (sectionTarget === 'forecasting') return 'forecasting';
    if (sectionTarget === 'monitoring') return 'monitoring';
    if (sectionTarget === 'simulation') return 'simulation';
    if (sectionTarget === 'interventions') return 'interventions';
    return 'gov-portal';
  };

  if (mode === 'gov-portal') {
    return (
      <section className="py-10 sm:py-12 px-5 sm:px-10 max-w-7xl mx-auto space-y-8">
        <div className="space-y-2">
          <div className="inline-flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-cyan-300">
            <Building2 size={14} />
            <span>Pillar 5 • P1 Important • Features 14, 17, 19</span>
          </div>
          <h1 className="text-2xl sm:text-4xl font-medium text-white tracking-tight">
            Government Decision Support Portal
          </h1>
          <p className="text-sm text-white/65 max-w-3xl leading-relaxed">
            Centralised authority platform for downloadable municipal incident reports, continuous
            dataset refresh tracking, and reviewing supplementary resident feedback.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-7 liquid-glass-panel rounded-3xl p-6 sm:p-8 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2 text-base font-medium text-white">
                <FileText size={18} className="text-cyan-300" />
                <span>Feature 14 • Impact-Based Municipal Incident Report</span>
              </div>
              <button
                type="button"
                onClick={handleDownloadReport}
                className="inline-flex items-center gap-1.5 bg-white text-black text-xs font-medium px-4 py-2 rounded-full hover:bg-white/90 transition-colors"
              >
                <Download size={14} />
                <span>Download Report (.md)</span>
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <label className="text-xs text-white/65">Select Zone / Ward:</label>
              <select
                value={selectedStationKey}
                onChange={(e) => onSelectStationKey(e.target.value)}
                className="bg-black/50 border border-white/15 rounded-xl px-3.5 py-2 text-xs text-white focus:outline-none"
              >
                {stations.map(({properties: z}) => (
                    <option key={z.station_key} value={z.station_key}>{z.name} ({z.mandal})</option>
                ))}
              </select>
            </div>

            <pre className="rounded-2xl bg-black/45 border border-white/10 p-5 text-xs text-white/80 whitespace-pre-wrap leading-relaxed max-h-[420px] overflow-y-auto font-mono">
              {incidentReportText}
            </pre>
          </div>

          <div className="lg:col-span-5 space-y-6">
            <div className="liquid-glass-panel rounded-3xl p-6 space-y-4">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-sm font-medium text-white">
                  <Database size={16} className="text-cyan-300" />
                  <span>Feature 17 • Continuous Data Refresh</span>
                </div>
                <button
                  type="button"
                  onClick={() =>
                    api.getStations().then(r => {setStations(r.features); setRefreshQueueNote("Read " + r.features.length + " station records.");}).catch(() => setRefreshQueueNote("Refresh unavailable"))
                  }
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs bg-white/10 text-white hover:bg-white/15 transition-colors"
                >
                  <RefreshCw size={12} />
                  <span>Sync Preview</span>
                </button>
              </div>

              {refreshQueueNote && (
                <div className="text-xs text-cyan-200 bg-cyan-500/10 border border-cyan-400/20 rounded-xl px-3.5 py-2.5">
                  {refreshQueueNote}
                </div>
              )}

              <div className="space-y-2.5">
                {station?.latest_observation.timestamp || 'Observation timestamp unavailable'}
              </div>
            </div>

            <div className="liquid-glass-panel rounded-3xl p-6 space-y-3">
              <div className="text-sm font-medium text-white">
                Feature 16 • Community Feedback Feed ({liveIncidents.length} Reports)
              </div>
              <p className="text-xs text-amber-200/90 leading-relaxed">
                Tagged strictly as supplementary unverified citizen feedback—separate from official DWLR station telemetry.
              </p>
              <div className="space-y-2.5 max-h-[220px] overflow-y-auto pr-1">
                {liveIncidents.map((cr: any) => (
                  <div
                    key={cr.report_id || cr.id}
                    className="rounded-2xl bg-white/[0.04] border border-white/10 p-3.5 text-xs space-y-1"
                  >
                    <div className="flex justify-between gap-2">
                      <span className="font-medium text-white">{cr.incident_type || cr.issueType}</span>
                      <span className="text-[11px] text-white/50">{cr.created_at ? cr.created_at.slice(0, 10) : cr.submittedAt}</span>
                    </div>
                    <div className="text-[11px] text-cyan-200">{cr.locality || cr.ward}</div>
                    <p className="text-xs text-white/75">{cr.description || cr.note}</p>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </section>
    );
  }

  if (mode === 'community-portal') {
    return (
      <section
        className="py-10 sm:py-12 px-5 sm:px-10 max-w-7xl mx-auto space-y-8"
        dir={isRtl ? 'rtl' : 'ltr'}
      >
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
          <div className="space-y-2">
            <div className="inline-flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-cyan-300">
              <Globe size={14} />
              <span>Pillar 6 • P2 Supporting • Features 16, 20, 21</span>
            </div>
            <h1 className="text-2xl sm:text-4xl font-medium text-white tracking-tight">
              {t.communityHeading}
            </h1>
            <p className="text-sm text-white/65 max-w-3xl leading-relaxed">
              {t.communitySubheading}
            </p>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {LANGUAGES.map((lang) => (
              <button
                key={lang.code}
                type="button"
                onClick={() => onChangeLanguage(lang.code)}
                className={`px-3.5 py-2 rounded-full text-xs transition-colors ${
                  language === lang.code
                    ? 'bg-white text-black font-medium'
                    : 'bg-white/10 text-white/80 hover:bg-white/15'
                }`}
              >
                {lang.nativeLabel}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-7 liquid-glass-panel rounded-3xl p-6 sm:p-8 space-y-6">
            <div className="text-xs text-cyan-300">{t.bhasiniNote}</div>

            <div className="rounded-2xl bg-black/35 border border-white/10 p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <span className="text-sm font-medium text-white">
                  Local Area Groundwater & Community Advisories
                </span>
                <select
                  value={selectedStationKey}
                  onChange={(e) => onSelectStationKey(e.target.value)}
                  className="bg-black/60 border border-white/15 rounded-xl px-3.5 py-2 text-xs text-white"
                >
                  {stations.map(({properties: z}) => (
                    <option key={z.station_key} value={z.station_key}>{z.name} ({z.mandal})</option>
                  ))}
                </select>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
                <div className="rounded-xl bg-white/[0.04] p-3.5">
                  <div className="text-[11px] text-white/50">Forecast direction</div>
                  <div className="text-white font-medium mt-1">
                    {forecast?.directional_classification?.predicted_class || 'Unavailable'}
                  </div>
                </div>
                <div className="rounded-xl bg-white/[0.04] p-3.5">
                  <div className="text-[11px] text-white/50">Forecast Status</div>
                  <div className="text-cyan-300 font-medium mt-1">
                    {forecast?.advisory.message || 'Unavailable'}
                  </div>
                </div>
                <div className="rounded-xl bg-white/[0.04] p-3.5">
                  <div className="text-[11px] text-white/50">Precaution</div>
                  <div className="text-amber-200 font-medium mt-1">
                    {advice}
                  </div>
                </div>
              </div>
            </div>

            <div className="space-y-3">
              <div className="text-xs font-medium text-emerald-300">
                General Community Guidance ({language.toUpperCase()}):
              </div>
              {liveBulletins.map((b: any) => (
                <div
                  key={b.id}
                  className="flex items-start gap-3 rounded-2xl bg-emerald-500/10 border border-emerald-400/20 p-4 text-xs text-white/85 leading-relaxed"
                >
                  <CheckCircle2 size={16} className="text-emerald-300 shrink-0 mt-0.5" />
                  <div>
                    <div className="font-medium text-white">{b.title}</div>
                    <div className="text-white/70 mt-0.5">{b.summary || b.action}</div>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="lg:col-span-5 liquid-glass-panel rounded-3xl p-6 sm:p-8 space-y-5">
            <div className="flex items-center gap-2 text-base font-medium text-white">
              <MessageSquarePlus size={18} className="text-cyan-300" />
              <span>Feature 16 • Report a Local Water Issue</span>
            </div>

            <p className="text-xs text-amber-200/90 bg-amber-500/10 border border-amber-400/20 rounded-2xl p-3.5 leading-relaxed">
              {t.reportDisclaimer}
            </p>

            {submitSuccess && (
              <div className="rounded-xl bg-emerald-500/20 border border-emerald-400/30 p-3 text-xs text-emerald-200 flex items-center gap-2">
                <CheckCircle2 size={14} />
                <span>{submitSuccess}</span>
              </div>
            )}

            <form onSubmit={handleCommunitySubmit} className="space-y-3.5 text-xs">
              <label className="block space-y-1.5">
                <span className="text-white/70">Residential Ward / Locality</span>
                <select
                  value={newWard}
                  onChange={(e) => setNewWard(e.target.value)}
                  className="w-full bg-black/50 border border-white/15 rounded-xl px-3.5 py-2.5 text-white"
                >
                  <option value="Ward 104 — Kondapur">Ward 104 — Kondapur</option>
                  <option value="Tellapur Outer Fringe">Tellapur Outer Fringe</option>
                  <option value="Ward 24 — LB Nagar">Ward 24 — LB Nagar</option>
                  <option value="Ward 140 — Malkajgiri">Ward 140 — Malkajgiri</option>
                  <option value="Ward 95 — Jubilee Hills">Ward 95 — Jubilee Hills</option>
                  <option value="Hayathnagar Outer Fringe">Hayathnagar Outer Fringe</option>
                </select>
              </label>

              <label className="block space-y-1.5">
                <span className="text-white/70">Issue Category</span>
                <select
                  value={newIssueType}
                  onChange={(e) =>
                    setNewIssueType(e.target.value as CommunityReport['issueType'])
                  }
                  className="w-full bg-black/50 border border-white/15 rounded-xl px-3.5 py-2.5 text-white"
                >
                  <option value="Water Shortage">Water Shortage</option>
                  <option value="Reduced Borewell Output">Reduced Borewell Output</option>
                  <option value="Borewell Failure">Borewell Failure</option>
                  <option value="Municipal Supply Disruption">Municipal Supply Disruption</option>
                  <option value="Increased Tanker Dependency">Increased Tanker Dependency</option>
                  <option value="Water Leakage">Water Leakage</option>
                </select>
              </label>

              <label className="block space-y-1.5">
                <span className="text-white/70">Local Observation Details</span>
                <textarea
                  rows={3}
                  value={newNote}
                  onChange={(e) => setNewNote(e.target.value)}
                  placeholder="Describe pumping hours, tanker frequency, or visible pipeline leakage..."
                  className="w-full bg-black/40 border border-white/15 rounded-xl px-3.5 py-2.5 text-white placeholder:text-white/35 focus:outline-none"
                />
              </label>

              <button
                type="submit"
                disabled={submitting}
                className="w-full bg-white text-black font-medium py-3 rounded-full hover:bg-white/90 transition-colors disabled:opacity-50"
              >
                {submitting ? 'Submitting to Municipal Database...' : 'Submit Supplementary Community Report'}
              </button>
            </form>

            <div className="space-y-2 max-h-[180px] overflow-y-auto pt-3 border-t border-white/10">
              {liveIncidents.slice(0, 3).map((cr: any) => (
                <div
                  key={cr.report_id || cr.id}
                  className="rounded-xl bg-white/[0.03] border border-white/10 p-3 text-xs"
                >
                  <div className="flex justify-between text-white font-medium">
                    <span>{cr.incident_type || cr.issueType}</span>
                    <span className="text-white/45">{cr.created_at ? cr.created_at.slice(0, 10) : cr.submittedAt}</span>
                  </div>
                  <div className="text-white/65 mt-1">{cr.description || cr.note}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>
    );
  }

  // Feature scope directory
  return (
    <section className="py-10 sm:py-12 px-5 sm:px-10 max-w-7xl mx-auto space-y-8">
      <div className="space-y-2">
        <div className="text-xs font-medium uppercase tracking-wider text-cyan-300">
          Complete Project Scope • 20 Approved Capabilities
        </div>
        <h1 className="text-2xl sm:text-4xl font-medium text-white tracking-tight">
          JalDrishti Capabilities Directory
        </h1>
        <p className="text-sm text-white/65 max-w-3xl leading-relaxed">
          Select any module below to open its dedicated view.
        </p>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-5">
        {ALL_21_FEATURES.filter(f => f.num <= 20).map((feat) => (
          <button
            key={feat.num}
            type="button"
            onClick={() => onSelectView(mapFeatureToView(feat.num, feat.sectionTarget))}
            className="liquid-glass-panel rounded-2xl p-5 text-left hover:bg-white/[0.07] transition-colors group space-y-2"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-cyan-300">
                #{feat.num.toString().padStart(2, '0')} • {feat.pillar}
              </span>
              <span
                className={`text-[10px] px-2.5 py-0.5 rounded-full font-medium ${
                  feat.priority.startsWith('P0')
                    ? 'bg-rose-500/20 text-rose-200 border border-rose-400/25'
                    : feat.priority.startsWith('P1')
                    ? 'bg-amber-500/20 text-amber-200 border border-amber-400/25'
                    : 'bg-cyan-500/20 text-cyan-200 border border-cyan-400/25'
                }`}
              >
                {feat.priority}
              </span>
            </div>
            <div className="text-base font-medium text-white group-hover:text-cyan-200 transition-colors">
              {feat.title}
            </div>
            
          </button>
        ))}
      </div>
    </section>
  );
}
