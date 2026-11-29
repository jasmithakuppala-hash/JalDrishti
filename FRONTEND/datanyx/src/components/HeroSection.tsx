import { LANGUAGES, LanguageCode, TRANSLATIONS } from '../data/jaldrishtiData';
import Navbar, { AppView } from './Navbar';

const BG_VIDEO =
  'https://d8j0ntlcm91z4.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/hf_20260511_230229_7c9bc431-46cf-489a-948d-e8144d8eb5d4.mp4';

interface HeroSectionProps {
  language: LanguageCode;
  onChangeLanguage: (lang: LanguageCode) => void;
  onSelectView: (view: AppView) => void;
}

export default function HeroSection({
  language,
  onChangeLanguage,
  onSelectView,
}: HeroSectionProps) {
  const t = TRANSLATIONS[language];
  const isRtl = LANGUAGES.find((l) => l.code === language)?.dir === 'rtl';

  return (
    <section
      className="relative w-full h-screen overflow-hidden"
      dir={isRtl ? 'rtl' : 'ltr'}
    >
      <video
        className="absolute inset-0 w-full h-full object-cover"
        autoPlay
        muted
        loop
        playsInline
        src={BG_VIDEO}
      />

      <div className="absolute inset-0 bg-gradient-to-t from-[#05080d]/85 via-[#05080d]/25 to-[#05080d]/45 pointer-events-none" />

      <Navbar
        activeView="overview"
        language={language}
        onChangeLanguage={onChangeLanguage}
        onSelectView={onSelectView}
        overlayHero
      />

      {/* Bottom-Left Hero Content */}
      <div className="absolute bottom-0 left-0 z-20 px-6 sm:px-12 pb-10 sm:pb-16 max-w-2xl">
        <h1 className="text-white text-4xl sm:text-5xl lg:text-6xl font-medium leading-tight tracking-tight mb-4">
          {t.heroTitle}
        </h1>

        <p className="text-white/65 text-sm leading-relaxed mb-7 max-w-md">
          {t.heroSubtitle}
        </p>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => onSelectView('forecasting')}
            className="bg-white text-black text-sm sm:text-base font-medium px-6 sm:px-7 py-3 rounded-full hover:bg-white/90 transition-colors"
          >
            {t.launchDashboard}
          </button>
          <button
            type="button"
            onClick={() => onSelectView('features')}
            className="liquid-glass text-white text-sm sm:text-base font-medium px-6 sm:px-7 py-3 rounded-full hover:bg-white/5 transition-colors"
          >
            {t.exploreFeatures}
          </button>
        </div>
      </div>
    </section>
  );
}
