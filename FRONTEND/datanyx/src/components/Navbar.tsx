import { useEffect, useRef, useState } from 'react';
import { ChevronDown, Droplets, Globe, Menu, X } from 'lucide-react';
import { LANGUAGES, LanguageCode, TRANSLATIONS } from '../data/jaldrishtiData';

export type AppView =
  | 'overview'
  | 'forecasting'
  | 'monitoring'
  | 'simulation'
  | 'interventions'
  | 'gov-portal'
  | 'community-portal'
  | 'features';

interface NavbarProps {
  activeView: AppView;
  language: LanguageCode;
  onChangeLanguage: (lang: LanguageCode) => void;
  onSelectView: (view: AppView) => void;
  overlayHero?: boolean;
}

interface NavItem {
  label: string;
  view?: AppView;
  matchViews?: AppView[];
  dropdown?: { title: string; subtitle: string; view: AppView }[];
}

export default function Navbar({
  activeView,
  language,
  onChangeLanguage,
  onSelectView,
  overlayHero = false,
}: NavbarProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const [openDropdown, setOpenDropdown] = useState<string | null>(null);
  const navRef = useRef<HTMLElement | null>(null);
  const t = TRANSLATIONS[language];

  useEffect(() => {
    const handleOutside = (e: MouseEvent) => {
      if (navRef.current && !navRef.current.contains(e.target as Node)) {
        setOpenDropdown(null);
      }
    };
    const handleEscape = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setOpenDropdown(null);
        setMenuOpen(false);
      }
    };
    document.addEventListener('mousedown', handleOutside);
    document.addEventListener('keydown', handleEscape);
    return () => {
      document.removeEventListener('mousedown', handleOutside);
      document.removeEventListener('keydown', handleEscape);
    };
  }, []);

  const navLinks: NavItem[] = [
    { label: 'Overview', view: 'overview', matchViews: ['overview'] },
    {
      label: 'Intelligence',
      matchViews: ['forecasting', 'monitoring'],
      dropdown: [
        {
          title: 'Forecasting, XAI & Warnings',
          subtitle: '6h–90d predictions, 80%/90% CI & validation',
          view: 'forecasting',
        },
        {
          title: 'Virtual Monitoring & GIS',
          subtitle: 'Hyderabad stations, blind spots, aquifers & sensors',
          view: 'monitoring',
        },
      ],
    },
    {
      label: 'Planning',
      matchViews: ['simulation', 'interventions'],
      dropdown: [
        {
          title: 'Water & Climate Stress Sim',
          subtitle: 'Drought, extraction, urbanisation & vulnerability',
          view: 'simulation',
        },
        {
          title: 'Recharge & Interventions',
          subtitle: 'Runoff calculator, RWH, shafts & budget ROI',
          view: 'interventions',
        },
      ],
    },
    { label: '20 Approved Capabilities', view: 'features', matchViews: ['features'] },
  ];

  const handleSelect = (view: AppView) => {
    setOpenDropdown(null);
    setMenuOpen(false);
    onSelectView(view);
  };

  return (
    <header
      ref={navRef}
      className={
        overlayHero
          ? 'absolute top-0 left-0 right-0 z-40'
          : 'sticky top-0 z-40 bg-[#05080d]/85 backdrop-blur-xl border-b border-white/10'
      }
    >
      <div className="max-w-7xl mx-auto flex items-center justify-between px-5 sm:px-8 py-4 sm:py-5">
        {/* Logo */}
        <button
          type="button"
          onClick={() => handleSelect('overview')}
          className="flex items-center gap-2 text-white font-medium text-base tracking-tight hover:opacity-90 transition-opacity"
        >
          <Droplets size={22} strokeWidth={1.5} className="text-cyan-300" />
          <span>JalDrishti</span>
        </button>

        {/* Center Nav Pill (Wrapper handles dropdown overflow cleanly) */}
        <div className="hidden md:block relative">
          <div className="liquid-glass flex items-center gap-1 rounded-xl px-2 py-2">
            {navLinks.map((item) => {
              const isActive = item.matchViews?.includes(activeView);
              return (
                <button
                  key={item.label}
                  type="button"
                  onClick={() => {
                    if (item.dropdown) {
                      setOpenDropdown(openDropdown === item.label ? null : item.label);
                    } else if (item.view) {
                      handleSelect(item.view);
                    }
                  }}
                  className={`flex items-center gap-1 px-3 py-1.5 rounded-md text-sm transition-colors ${
                    isActive
                      ? 'bg-white/15 text-white'
                      : 'text-white/75 hover:text-white hover:bg-white/5'
                  }`}
                >
                  <span>{item.label}</span>
                  {item.dropdown && (
                    <ChevronDown
                      size={13}
                      className={`mt-px transition-transform ${
                        openDropdown === item.label ? 'rotate-180' : ''
                      }`}
                    />
                  )}
                </button>
              );
            })}
          </div>

          {/* Floating Dropdown (Outside .liquid-glass overflow:hidden) */}
          {openDropdown && (
            <div className="absolute left-0 top-full mt-2.5 w-80 z-50">
              <div className="liquid-glass-panel rounded-2xl p-2 bg-[#08101d]/95 border border-white/15 shadow-2xl">
                {navLinks
                  .find((n) => n.label === openDropdown)
                  ?.dropdown?.map((sub) => (
                    <button
                      key={sub.view}
                      type="button"
                      onClick={() => handleSelect(sub.view)}
                      className={`w-full text-left px-3.5 py-3 rounded-xl transition-colors ${
                        activeView === sub.view ? 'bg-white/15' : 'hover:bg-white/10'
                      }`}
                    >
                      <div className="text-sm font-medium text-white">{sub.title}</div>
                      <div className="text-xs text-white/60 mt-0.5 leading-snug">
                        {sub.subtitle}
                      </div>
                    </button>
                  ))}
              </div>
            </div>
          )}
        </div>

        {/* Right CTAs + Language Selector */}
        <div className="hidden md:flex items-center gap-2.5">
          <div className="liquid-glass flex items-center gap-1 rounded-full px-2.5 py-1.5">
            <Globe size={13} className="text-cyan-200 ml-1" />
            {LANGUAGES.map((lang) => (
              <button
                key={lang.code}
                type="button"
                onClick={() => onChangeLanguage(lang.code)}
                title={`${lang.label} (Bhasini API)`}
                className={`px-2 py-0.5 rounded-full text-[11px] transition-colors ${
                  language === lang.code
                    ? 'bg-white text-black font-medium'
                    : 'text-white/75 hover:text-white'
                }`}
              >
                {lang.code.toUpperCase()}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => handleSelect('community-portal')}
            className={`liquid-glass text-white text-sm font-medium px-4 py-2.5 rounded-full transition-colors ${
              activeView === 'community-portal' ? 'bg-white/15' : 'hover:bg-white/5'
            }`}
          >
            {t.communityPortal}
          </button>
          <button
            type="button"
            onClick={() => handleSelect('gov-portal')}
            className="bg-white text-black text-sm font-medium px-4 py-2.5 rounded-full hover:bg-white/90 transition-colors"
          >
            {t.govPortal}
          </button>
        </div>

        {/* Mobile Toggle */}
        <button
          type="button"
          onClick={() => setMenuOpen((prev) => !prev)}
          aria-label="Toggle navigation menu"
          className="md:hidden liquid-glass text-white p-2 rounded-lg"
        >
          {menuOpen ? <X size={18} /> : <Menu size={18} />}
        </button>
      </div>

      {/* Mobile Menu */}
      {menuOpen && (
        <div className="absolute top-[72px] left-4 right-4 z-50 md:hidden">
          <div className="liquid-glass-panel rounded-2xl p-4 bg-[#08101d]/95 flex flex-col gap-1 border border-white/15">
            <button
              type="button"
              onClick={() => handleSelect('overview')}
              className="w-full text-left px-4 py-2.5 rounded-lg text-sm text-white/85 hover:bg-white/10"
            >
              Overview
            </button>
            <button
              type="button"
              onClick={() => handleSelect('forecasting')}
              className="w-full text-left px-4 py-2.5 rounded-lg text-sm text-white/85 hover:bg-white/10"
            >
              Forecasting, XAI & Warnings
            </button>
            <button
              type="button"
              onClick={() => handleSelect('monitoring')}
              className="w-full text-left px-4 py-2.5 rounded-lg text-sm text-white/85 hover:bg-white/10"
            >
              Virtual Monitoring & GIS
            </button>
            <button
              type="button"
              onClick={() => handleSelect('simulation')}
              className="w-full text-left px-4 py-2.5 rounded-lg text-sm text-white/85 hover:bg-white/10"
            >
              Water & Climate Stress Sim
            </button>
            <button
              type="button"
              onClick={() => handleSelect('interventions')}
              className="w-full text-left px-4 py-2.5 rounded-lg text-sm text-white/85 hover:bg-white/10"
            >
              Recharge & Interventions
            </button>
            <button
              type="button"
              onClick={() => handleSelect('features')}
              className="w-full text-left px-4 py-2.5 rounded-lg text-sm text-white/85 hover:bg-white/10"
            >
              20 Approved Capabilities Directory
            </button>

            <div className="flex items-center justify-between px-4 py-2.5 mt-1 border-t border-white/10">
              <span className="text-xs text-white/60">Language</span>
              <div className="flex gap-1">
                {LANGUAGES.map((lang) => (
                  <button
                    key={lang.code}
                    type="button"
                    onClick={() => onChangeLanguage(lang.code)}
                    className={`px-2 py-1 rounded-md text-xs ${
                      language === lang.code
                        ? 'bg-white text-black font-medium'
                        : 'text-white/75 hover:bg-white/10'
                    }`}
                  >
                    {lang.code.toUpperCase()}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex gap-2 mt-2 pt-3 border-t border-white/10">
              <button
                type="button"
                onClick={() => handleSelect('community-portal')}
                className="flex-1 liquid-glass text-white text-sm font-medium px-4 py-2.5 rounded-full hover:bg-white/5 transition-colors"
              >
                {t.communityPortal}
              </button>
              <button
                type="button"
                onClick={() => handleSelect('gov-portal')}
                className="flex-1 bg-white text-black text-sm font-medium px-4 py-2.5 rounded-full hover:bg-white/90 transition-colors"
              >
                {t.govPortal}
              </button>
            </div>
          </div>
        </div>
      )}
    </header>
  );
}
