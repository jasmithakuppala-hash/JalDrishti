import { useState } from 'react';
import { ArrowLeft } from 'lucide-react';
import HeroSection from './components/HeroSection';
import Navbar, { AppView } from './components/Navbar';
import ForecastAndWarnings from './components/ForecastAndWarnings';
import VirtualMonitoringAndGIS from './components/VirtualMonitoringAndGIS';
import SimulationAndInterventions from './components/SimulationAndInterventions';
import PortalsAndRoadmap from './components/PortalsAndRoadmap';
import { LanguageCode, TRANSLATIONS } from './data/jaldrishtiData';

export default function App() {
  const [activeView, setActiveView] = useState<AppView>('overview');
  const [language, setLanguage] = useState<LanguageCode>('en');
  const [selectedStationKey, setSelectedStationKey] = useState<string>('telemetry-cfab90d5d8d98424');

  const handleSelectView = (view: AppView) => {
    setActiveView(view);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleNavigateToForecast = (stKey?: string) => {
    if (stKey) setSelectedStationKey(stKey);
    handleSelectView('forecasting');
  };

  if (activeView === 'overview') {
    return (
      <div className="min-h-screen bg-[#05080d] text-white">
        <HeroSection
          language={language}
          onChangeLanguage={setLanguage}
          onSelectView={handleSelectView}
        />
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gradient-to-b from-[#05080d] via-[#070f1c] to-[#05080d] text-white flex flex-col">
      <Navbar
        activeView={activeView}
        language={language}
        onChangeLanguage={setLanguage}
        onSelectView={handleSelectView}
      />

      <main className="flex-1">
        <div className="max-w-7xl mx-auto px-5 sm:px-10 pt-6">
          <button
            type="button"
            onClick={() => handleSelectView('overview')}
            className="inline-flex items-center gap-2 text-xs text-white/65 hover:text-white transition-colors"
          >
            <ArrowLeft size={14} />
            <span>Back to Home Overview</span>
          </button>
        </div>

        {activeView === 'forecasting' && (
          <ForecastAndWarnings
            selectedStationKey={selectedStationKey}
            onSelectStationKey={setSelectedStationKey}
          />
        )}
        {activeView === 'monitoring' && (
          <VirtualMonitoringAndGIS
            selectedStationKey={selectedStationKey}
            onSelectStationKey={setSelectedStationKey}
            onNavigateToForecast={handleNavigateToForecast}
          />
        )}
        {activeView === 'simulation' && <SimulationAndInterventions selectedStationKey={selectedStationKey} onSelectStationKey={setSelectedStationKey} mode="simulation" />}
        {activeView === 'interventions' && <SimulationAndInterventions selectedStationKey={selectedStationKey} onSelectStationKey={setSelectedStationKey} mode="interventions" />}
        {(activeView === 'gov-portal' ||
          activeView === 'community-portal' ||
          activeView === 'features') && (
          <PortalsAndRoadmap
            selectedStationKey={selectedStationKey}
            onSelectStationKey={setSelectedStationKey}
            mode={activeView}
            language={language}
            onChangeLanguage={setLanguage}
            onSelectView={handleSelectView}
          />
        )}
      </main>

      <footer className="border-t border-white/10 py-8 px-6 text-center text-xs text-white/55 space-y-2">
        <div className="text-white/80 font-medium">{TRANSLATIONS[language].tagline}</div>
        <p className="max-w-3xl mx-auto leading-relaxed">
          JalDrishti Hydro-Informatics Platform • DataNyx UrbanTech • Powered by TSGWD, CGWB &amp; IMD Data Feeds.
          Calibrated split-conformal uncertainty intervals. Unmonitored blind spots remain strictly masked without fabricated interpolation.
        </p>
      </footer>
    </div>
  );
}
