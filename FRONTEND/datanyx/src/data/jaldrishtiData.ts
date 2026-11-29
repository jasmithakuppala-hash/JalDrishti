export type LanguageCode = 'en' | 'te' | 'hi' | 'ur';

export interface LanguageOption {
  code: LanguageCode;
  label: string;
  nativeLabel: string;
  dir: 'ltr' | 'rtl';
}

export const LANGUAGES: LanguageOption[] = [
  { code: 'en', label: 'English', nativeLabel: 'English', dir: 'ltr' },
  { code: 'te', label: 'Telugu', nativeLabel: 'తెలుగు', dir: 'ltr' },
  { code: 'hi', label: 'Hindi', nativeLabel: 'हिन्दी', dir: 'ltr' },
  { code: 'ur', label: 'Urdu', nativeLabel: 'اردو', dir: 'rtl' },
];

export const TRANSLATIONS: Record<
  LanguageCode,
  {
    tagline: string;
    heroTitle: string;
    heroSubtitle: string;
    launchDashboard: string;
    exploreFeatures: string;
    govPortal: string;
    communityPortal: string;
    communityHeading: string;
    communitySubheading: string;
    conservationTip1: string;
    conservationTip2: string;
    conservationTip3: string;
    reportDisclaimer: string;
    bhasiniNote: string;
  }
> = {
  en: {
    tagline: 'JalDrishti — Predict. Prepare. Prevent.',
    heroTitle: 'Predict. Prepare. Prevent Urban Water Stress.',
    heroSubtitle:
      "Hyderabad's groundwater forecasting and early warning platform—combining multi-horizon uncertainty-aware predictions, virtual monitoring, aquifer intelligence, and preventive scenario planning before crises occur.",
    launchDashboard: 'Launch Intelligence Portal',
    exploreFeatures: 'Explore 20 Capabilities',
    govPortal: 'Gov Portal',
    communityPortal: 'Community Portal',
    communityHeading: 'Residential Groundwater & Conservation Advisory',
    communitySubheading:
      'Accessible local groundwater insights, early advisories, rainwater harvesting guidance, and voluntary community issue reporting.',
    conservationTip1: 'Inspect rooftop rainwater harvesting filters before monsoon onset to maximize recharge pit intake.',
    conservationTip2: 'Stagger community borewell pumping hours to allow fractured-rock aquifer recovery between cycles.',
    conservationTip3: 'Reuse treated greywater for residential landscaping to reduce dry-season groundwater extraction.',
    reportDisclaimer:
      'Community observations provide supplementary local context and are strictly separated from officially verified station telemetry.',
    bhasiniNote: 'Bhasini API Translation Layer Ready • English / తెలుగు / हिन्दी / اردو',
  },
  te: {
    tagline: 'జల్‌దృష్టి — అంచనా వేయండి. సిద్ధం కండి. నివారించండి.',
    heroTitle: 'పట్టణ నీటి కొరతను ముందే అంచనా వేసి నివారించండి.',
    heroSubtitle:
      'హైదరాబాద్ భూగర్భజల అంచనా మరియు ముందస్తు హెచ్చరిక వేదిక — బహుళ-కాల అంచనాలు, వర్చువల్ పర్యవేక్షణ, ఆక్విఫర్ సమాచారం మరియు నివారణ ప్రణాళికతో.',
    launchDashboard: 'డ్యాష్‌బోర్డ్ ప్రారంభించండి',
    exploreFeatures: '20 సామర్థ్యాలు చూడండి',
    govPortal: 'ప్రభుత్వ పోర్టల్',
    communityPortal: 'కమ్యూనిటీ పోర్టల్',
    communityHeading: 'నివాస ప్రాంతాల భూగర్భజల & నీటి సంరక్షణ సమాచారం',
    communitySubheading:
      'స్థానిక భూగర్భజల పరిస్థితులు, ముందస్తు హెచ్చరికలు, వర్షపు నీటి సంరక్షణ మార్గదర్శకాలు మరియు స్థానిక సమస్యల నివేదన.',
    conservationTip1: 'వర్షాకాలం ముందు పైకప్పు వర్షపు నీటి ఫిల్టర్లను శుభ్రం చేసి రీఛార్జ్ పిట్లకు పంపండి.',
    conservationTip2: 'బోర్‌వెల్ పంపింగ్ సమయాలను విభజించి భూగర్భజల పొరలు కోలుకోవడానికి సమయం ఇవ్వండి.',
    conservationTip3: 'తోటపని కోసం శుద్ధి చేసిన నీటిని వినియోగించి భూగర్భజల వినియోగాన్ని తగ్గించండి.',
    reportDisclaimer:
      'పౌరుల నివేదికలు అదనపు స్థానిక సమాచారం మాత్రమే; అధికారిక ధృవీకృత స్టేషన్ డేటాతో వేరుగా ఉంచబడతాయి.',
    bhasiniNote: 'భాషిణి (Bhasini) API అనువాద అనుసంధానం సిద్ధం • తెలుగు / English / हिन्दी / اردو',
  },
  hi: {
    tagline: 'जलदृष्टि — अनुमान लगाएं. तैयारी करें. रोकथाम करें.',
    heroTitle: 'शहरी जल संकट का पूर्वानुमान और समय रहते रोकथाम।',
    heroSubtitle:
      'हैदराबाद का भूजल पूर्वानुमान और प्रारंभिक चेतावनी मंच — बहु-अवधि अनिश्चितता-सचेत मॉडलिंग, वर्चुअल निगरानी, एक्विफर ज्ञान और निवारक योजना के साथ।',
    launchDashboard: 'इंटेलिजेंस पोर्टल खोलें',
    exploreFeatures: '20 क्षमताएं देखें',
    govPortal: 'सरकारी पोर्टल',
    communityPortal: 'समुदाय पोर्टल',
    communityHeading: 'आवासीय भूजल स्थिति और जल संरक्षण सलाह',
    communitySubheading:
      'स्थानीय भूजल रुझान, प्रारंभिक चेतावनियां, वर्षा जल संचयन मार्गदर्शन और सामुदायिक समस्या रिपोर्टिंग।',
    conservationTip1: 'मानसून से पहले छत के वर्षा जल संचयन फिल्टर की जांच करें ताकि रिचार्ज पिट में स्वच्छ जल जाए।',
    conservationTip2: 'पंपिंग समय को चरणबद्ध करें ताकि चट्टानी जलभृत (एक्विफर) को पुनः भरने का समय मिले।',
    conservationTip3: 'बागवानी के लिए शोधित ग्रे-वाटर का उपयोग करें और भूजल दोहन कम करें।',
    reportDisclaimer:
      'सामुदायिक रिपोर्ट केवल पूरक स्थानीय जानकारी हैं और इन्हें आधिकारिक सत्यापित स्टेशन डेटा से अलग रखा जाता है।',
    bhasiniNote: 'भाषिनी (Bhasini) API अनुवाद परत तैयार • हिन्दी / English / తెలుగు / اردو',
  },
  ur: {
    tagline: 'جل درشتی — پیش گوئی کریں۔ تیاری کریں۔ روک تھام کریں۔',
    heroTitle: 'شہری آبی دباؤ کی پیش گوئی اور قبل از وقت تدارک۔',
    heroSubtitle:
      'حیدرآباد کے زیرِ زمین پانی کی پیش گوئی اور ابتدائی انتباہ کا نظام — کثیر مدتی اندازوں، ورچوئل نگرانی، اور احتیاطی منصوبہ بندی کے ساتھ۔',
    launchDashboard: 'انٹیلی جنس پورٹل کھولیں',
    exploreFeatures: '20 صلاحیتیں دیکھیں',
    govPortal: 'سرکاری پورٹل',
    communityPortal: 'کمیونٹی پورٹل',
    communityHeading: 'رہائشی زیرِ زمین پانی اور تحفظِ آب رہنمائی',
    communitySubheading:
      'مقامی زیرِ زمین پانی کے رجحانات، انتباہات، بارش کے پانی کے ذخیرے کی آگاہی اور عوامی شکایات۔',
    conservationTip1: 'مون سون سے پہلے چھت کے بارش کے پانی کے فلٹرز صاف کریں تاکہ ریچارج پٹ بہتر کام کریں۔',
    conservationTip2: 'بورویل پمپنگ کے اوقات میں وقفہ رکھیں تاکہ چٹانی آبی ذخائر بحال ہو سکیں۔',
    conservationTip3: 'باغبانی کے لیے صاف شدہ استعمال شدہ پانی بروئے کار لائیں تاکہ زیرِ زمین پانی پر دباؤ کم ہو۔',
    reportDisclaimer:
      'عوامی مشاہدات اضافی مقامی معلومات ہیں اور سرکاری تصدیق شدہ اسٹیشن ڈیٹا سے واضح طور پر الگ رکھے جاتے ہیں۔',
    bhasiniNote: 'بھاشنی (Bhasini) API ترجمہ سہولت دستیاب • اردو / English / తెలుగు / हिन्दी',
  },
};

export type HorizonKey = '6h' | '24h' | '7d' | '15d' | '30d' | '60d' | '90d' | 'monthly';

export interface HorizonSeries {
  label: string;
  unit: string;
  observed: { time: string; value: number }[];
  forecast: {
    time: string;
    mean: number;
    ci80Low: number;
    ci80High: number;
    ci90Low: number;
    ci90High: number;
  }[];
  expectedDeltaMeters: number;
  uncertaintyLevel: 'Low' | 'Moderate' | 'High' | 'Insufficient Data';
  summaryNote: string;
}

export interface MonitoringStation {
  id: string;
  name: string;
  ward: string;
  zone: string;
  type: 'Telemetry Piezometer' | 'Manual Observation Well' | 'Unmonitored Blind Spot';
  dataState: 'Observed + Forecast' | 'Stale Manual Record' | 'Unavailable / Blind Spot';
  latestDepthMbgl: number | null;
  lastUpdated: string;
  freshnessHours: number | null;
  reliability: 'Verified High' | 'Moderate (Manual)' | 'Insufficient Data';
  aquiferType: string;
  extractionClass: 'Safe' | 'Semi-Critical' | 'Critical' | 'Over-Exploited' | 'Unassessed';
  mapX: number;
  mapY: number;
  xaiFactors: { factor: string; contributionPct: number; direction: 'decline' | 'recharge' | 'neutral' }[];
  horizons: Partial<Record<HorizonKey, HorizonSeries>>;
}

export const STATIONS: MonitoringStation[] = [
  {
    id: 'HYD-PZ-104',
    name: 'Serilingampally Piezometer #104',
    ward: 'Ward 104 — Kondapur / Serilingampally',
    zone: 'West Zone',
    type: 'Telemetry Piezometer',
    dataState: 'Observed + Forecast',
    latestDepthMbgl: 18.4,
    lastUpdated: 'Snapshot • 2h ago (Sample Pre-Integration Feed)',
    freshnessHours: 2,
    reliability: 'Verified High',
    aquiferType: 'Weathered & Fractured Granite (Archæan)',
    extractionClass: 'Over-Exploited',
    mapX: 22,
    mapY: 38,
    xaiFactors: [
      { factor: '30-Day Historical Decline Slope', contributionPct: 36, direction: 'decline' },
      { factor: '60-Day Cumulative Rainfall Deficit', contributionPct: 27, direction: 'decline' },
      { factor: 'Seasonal Extraction Proxy (High Density)', contributionPct: 21, direction: 'decline' },
      { factor: 'Fractured Granite Storage Lag', contributionPct: 11, direction: 'neutral' },
      { factor: 'Recent Minor Recharge Event', contributionPct: 5, direction: 'recharge' },
    ],
    horizons: {
      '6h': {
        label: '6-Hour Short-Term',
        unit: 'm bgl',
        observed: [
          { time: '-18h', value: 18.32 },
          { time: '-12h', value: 18.35 },
          { time: '-6h', value: 18.38 },
          { time: 'Now', value: 18.4 },
        ],
        forecast: [
          { time: '+2h', mean: 18.42, ci80Low: 18.36, ci80High: 18.48, ci90Low: 18.33, ci90High: 18.51 },
          { time: '+4h', mean: 18.44, ci80Low: 18.35, ci80High: 18.53, ci90Low: 18.31, ci90High: 18.57 },
          { time: '+6h', mean: 18.45, ci80Low: 18.34, ci80High: 18.56, ci90Low: 18.29, ci90High: 18.61 },
        ],
        expectedDeltaMeters: +0.05,
        uncertaintyLevel: 'Low',
        summaryNote: 'Shallow diurnal pumping drawdown expected (+0.05 m deeper bgl).',
      },
      '24h': {
        label: '24-Hour Operational',
        unit: 'm bgl',
        observed: [
          { time: '-48h', value: 18.22 },
          { time: '-24h', value: 18.31 },
          { time: '-12h', value: 18.36 },
          { time: 'Now', value: 18.4 },
        ],
        forecast: [
          { time: '+6h', mean: 18.45, ci80Low: 18.34, ci80High: 18.56, ci90Low: 18.29, ci90High: 18.61 },
          { time: '+12h', mean: 18.49, ci80Low: 18.34, ci80High: 18.64, ci90Low: 18.26, ci90High: 18.72 },
          { time: '+24h', mean: 18.53, ci80Low: 18.33, ci80High: 18.73, ci90Low: 18.23, ci90High: 18.83 },
        ],
        expectedDeltaMeters: +0.13,
        uncertaintyLevel: 'Low',
        summaryNote: 'Consistent drawdown trajectory without significant rainfall recharge.',
      },
      '7d': {
        label: '7-Day Tactical',
        unit: 'm bgl',
        observed: [
          { time: '-21d', value: 17.65 },
          { time: '-14d', value: 17.92 },
          { time: '-7d', value: 18.18 },
          { time: 'Now', value: 18.4 },
        ],
        forecast: [
          { time: '+2d', mean: 18.56, ci80Low: 18.3, ci80High: 18.82, ci90Low: 18.18, ci90High: 18.94 },
          { time: '+5d', mean: 18.78, ci80Low: 18.38, ci80High: 19.18, ci90Low: 18.2, ci90High: 19.36 },
          { time: '+7d', mean: 18.92, ci80Low: 18.44, ci80High: 19.4, ci90Low: 18.22, ci90High: 19.62 },
        ],
        expectedDeltaMeters: +0.52,
        uncertaintyLevel: 'Moderate',
        summaryNote: '7-day forecast shows +0.52 m water-table decline; 90% CI widens due to weather variability.',
      },
      '15d': {
        label: '15-Day Planning',
        unit: 'm bgl',
        observed: [
          { time: '-30d', value: 17.15 },
          { time: '-20d', value: 17.62 },
          { time: '-10d', value: 18.02 },
          { time: 'Now', value: 18.4 },
        ],
        forecast: [
          { time: '+5d', mean: 18.78, ci80Low: 18.35, ci80High: 19.21, ci90Low: 18.15, ci90High: 19.41 },
          { time: '+10d', mean: 19.14, ci80Low: 18.52, ci80High: 19.76, ci90Low: 18.24, ci90High: 20.04 },
          { time: '+15d', mean: 19.48, ci80Low: 18.68, ci80High: 20.28, ci90Low: 18.32, ci90High: 20.64 },
        ],
        expectedDeltaMeters: +1.08,
        uncertaintyLevel: 'Moderate',
        summaryNote: 'Approaching seasonal stress threshold if pumping demand remains elevated.',
      },
      '30d': {
        label: '30-Day Municipal',
        unit: 'm bgl',
        observed: [
          { time: '-60d', value: 16.2 },
          { time: '-40d', value: 16.95 },
          { time: '-20d', value: 17.68 },
          { time: 'Now', value: 18.4 },
        ],
        forecast: [
          { time: '+10d', mean: 19.14, ci80Low: 18.48, ci80High: 19.8, ci90Low: 18.18, ci90High: 20.1 },
          { time: '+20d', mean: 19.82, ci80Low: 18.88, ci80High: 20.76, ci90Low: 18.44, ci90High: 21.2 },
          { time: '+30d', mean: 20.38, ci80Low: 19.16, ci80High: 21.6, ci90Low: 18.6, ci90High: 22.16 },
        ],
        expectedDeltaMeters: +1.98,
        uncertaintyLevel: 'Moderate',
        summaryNote: 'Projected 1.98 m drop over 30 days under baseline dry-spell assumptions.',
      },
      '60d': {
        label: '60-Day Seasonal',
        unit: 'm bgl',
        observed: [
          { time: '-90d', value: 15.1 },
          { time: '-60d', value: 16.2 },
          { time: '-30d', value: 17.35 },
          { time: 'Now', value: 18.4 },
        ],
        forecast: [
          { time: '+20d', mean: 19.82, ci80Low: 18.8, ci80High: 20.84, ci90Low: 18.32, ci90High: 21.32 },
          { time: '+40d', mean: 20.95, ci80Low: 19.45, ci80High: 22.45, ci90Low: 18.75, ci90High: 23.15 },
          { time: '+60d', mean: 21.85, ci80Low: 19.85, ci80High: 23.85, ci90Low: 18.92, ci90High: 24.78 },
        ],
        expectedDeltaMeters: +3.45,
        uncertaintyLevel: 'High',
        summaryNote: 'Wide 90% interval (±2.93 m) reflects uncertain pre-monsoon convection rainfall.',
      },
      '90d': {
        label: '90-Day Strategic',
        unit: 'm bgl',
        observed: [
          { time: '-120d', value: 14.35 },
          { time: '-80d', value: 15.6 },
          { time: '-40d', value: 17.05 },
          { time: 'Now', value: 18.4 },
        ],
        forecast: [
          { time: '+30d', mean: 20.38, ci80Low: 19.05, ci80High: 21.71, ci90Low: 18.45, ci90High: 22.31 },
          { time: '+60d', mean: 21.85, ci80Low: 19.75, ci80High: 23.95, ci90Low: 18.78, ci90High: 24.92 },
          { time: '+90d', mean: 22.9, ci80Low: 20.1, ci80High: 25.7, ci90Low: 18.85, ci90High: 26.95 },
        ],
        expectedDeltaMeters: +4.5,
        uncertaintyLevel: 'High',
        summaryNote: 'Long-range strategic band only; use for preventive conservation & tanker readiness.',
      },
    },
  },
  {
    id: 'HYD-PZ-042',
    name: 'LB Nagar Piezometer #042',
    ward: 'Ward 24 — LB Nagar / Vanasthalipuram',
    zone: 'East Zone',
    type: 'Telemetry Piezometer',
    dataState: 'Observed + Forecast',
    latestDepthMbgl: 11.8,
    lastUpdated: 'Snapshot • 4h ago (Sample Pre-Integration Feed)',
    freshnessHours: 4,
    reliability: 'Verified High',
    aquiferType: 'Moderately Weathered Granitic Gneiss',
    extractionClass: 'Semi-Critical',
    mapX: 73,
    mapY: 64,
    xaiFactors: [
      { factor: 'Historical Seasonal Stability', contributionPct: 38, direction: 'neutral' },
      { factor: 'Local Stormwater Recharge Buffer', contributionPct: 24, direction: 'recharge' },
      { factor: 'Moderate Residential Pumping', contributionPct: 22, direction: 'decline' },
      { factor: 'Rainfall Anomaly (30d)', contributionPct: 16, direction: 'decline' },
    ],
    horizons: {
      '6h': {
        label: '6-Hour Short-Term',
        unit: 'm bgl',
        observed: [
          { time: '-18h', value: 11.77 },
          { time: '-12h', value: 11.78 },
          { time: '-6h', value: 11.79 },
          { time: 'Now', value: 11.8 },
        ],
        forecast: [
          { time: '+2h', mean: 11.81, ci80Low: 11.77, ci80High: 11.85, ci90Low: 11.75, ci90High: 11.87 },
          { time: '+4h', mean: 11.81, ci80Low: 11.75, ci80High: 11.87, ci90Low: 11.72, ci90High: 11.9 },
          { time: '+6h', mean: 11.82, ci80Low: 11.75, ci80High: 11.89, ci90Low: 11.71, ci90High: 11.93 },
        ],
        expectedDeltaMeters: +0.02,
        uncertaintyLevel: 'Low',
        summaryNote: 'Stable near-term groundwater level.',
      },
      '30d': {
        label: '30-Day Municipal',
        unit: 'm bgl',
        observed: [
          { time: '-60d', value: 11.1 },
          { time: '-40d', value: 11.35 },
          { time: '-20d', value: 11.58 },
          { time: 'Now', value: 11.8 },
        ],
        forecast: [
          { time: '+10d', mean: 12.02, ci80Low: 11.62, ci80High: 12.42, ci90Low: 11.42, ci90High: 12.62 },
          { time: '+20d', mean: 12.24, ci80Low: 11.68, ci80High: 12.8, ci90Low: 11.4, ci90High: 13.08 },
          { time: '+30d', mean: 12.45, ci80Low: 11.7, ci80High: 13.2, ci90Low: 11.35, ci90High: 13.55 },
        ],
        expectedDeltaMeters: +0.65,
        uncertaintyLevel: 'Moderate',
        summaryNote: 'Gradual decline (+0.65 m); lower stress than Western IT corridor.',
      },
      '90d': {
        label: '90-Day Strategic',
        unit: 'm bgl',
        observed: [
          { time: '-120d', value: 10.45 },
          { time: '-80d', value: 10.92 },
          { time: '-40d', value: 11.38 },
          { time: 'Now', value: 11.8 },
        ],
        forecast: [
          { time: '+30d', mean: 12.45, ci80Low: 11.65, ci80High: 13.25, ci90Low: 11.28, ci90High: 13.62 },
          { time: '+60d', mean: 13.02, ci80Low: 11.85, ci80High: 14.19, ci90Low: 11.3, ci90High: 14.74 },
          { time: '+90d', mean: 13.48, ci80Low: 11.95, ci80High: 15.01, ci90Low: 11.22, ci90High: 15.74 },
        ],
        expectedDeltaMeters: +1.68,
        uncertaintyLevel: 'High',
        summaryNote: 'Moderate seasonal drawdown expected; recharge shafts can buffer peak summer.',
      },
    },
  },
  {
    id: 'HYD-MN-019',
    name: 'Malkajgiri Manual Well #019',
    ward: 'Ward 140 — Malkajgiri',
    zone: 'North-East Zone',
    type: 'Manual Observation Well',
    dataState: 'Stale Manual Record',
    latestDepthMbgl: 14.9,
    lastUpdated: 'Manual Log • 38 days old (Stale Data Warning)',
    freshnessHours: 912,
    reliability: 'Moderate (Manual)',
    aquiferType: 'Shallow Weathered Zone over Fractured Pegmatite',
    extractionClass: 'Critical',
    mapX: 62,
    mapY: 26,
    xaiFactors: [
      { factor: 'Monthly Seasonal Cycle', contributionPct: 44, direction: 'neutral' },
      { factor: 'Delayed Manual Observation Gap', contributionPct: 31, direction: 'decline' },
      { factor: 'IMD Sub-Division Rainfall Lag', contributionPct: 25, direction: 'decline' },
    ],
    horizons: {
      monthly: {
        label: 'Monthly Manual Forecast',
        unit: 'm bgl',
        observed: [
          { time: 'M-3', value: 12.8 },
          { time: 'M-2', value: 13.7 },
          { time: 'M-1', value: 14.4 },
          { time: 'Last Log', value: 14.9 },
        ],
        forecast: [
          { time: 'Month +1', mean: 15.65, ci80Low: 14.55, ci80High: 16.75, ci90Low: 14.05, ci90High: 17.25 },
          { time: 'Month +2', mean: 16.3, ci80Low: 14.8, ci80High: 17.8, ci90Low: 14.1, ci90High: 18.5 },
          { time: 'Month +3', mean: 16.85, ci80Low: 15.0, ci80High: 18.7, ci90Low: 14.15, ci90High: 19.55 },
        ],
        expectedDeltaMeters: +1.95,
        uncertaintyLevel: 'High',
        summaryNote:
          'Only monthly horizon is supported for manual wells. Last reading is 38 days old—sub-daily forecasts are disabled.',
      },
    },
  },
  {
    id: 'HYD-GAP-007',
    name: 'Patancheru Fringe / Tellapur Gap',
    ward: 'Outer Urban Fringe — Unmonitored Sector',
    zone: 'North-West Fringe',
    type: 'Unmonitored Blind Spot',
    dataState: 'Unavailable / Blind Spot',
    latestDepthMbgl: null,
    lastUpdated: 'No active telemetry or verified manual station within 4.2 km',
    freshnessHours: null,
    reliability: 'Insufficient Data',
    aquiferType: 'Unverified Transition Zone (CGWB Regional Map Only)',
    extractionClass: 'Unassessed',
    mapX: 14,
    mapY: 18,
    xaiFactors: [],
    horizons: {},
  },
];

export interface EarlyWarning {
  id: string;
  category:
    | 'Significant Decline'
    | 'Concerning Predicted Change'
    | 'High Forecast Uncertainty'
    | 'Missing Observations'
    | 'Stale Monitoring Data'
    | 'Coverage Gap'
    | 'Measurement Reliability';
  severity: 'Critical' | 'Warning' | 'Advisory';
  location: string;
  evidence: string;
  uncertainty: string;
  recommendedAction: string;
}

export const EARLY_WARNINGS: EarlyWarning[] = [
  {
    id: 'EW-01',
    category: 'Significant Decline',
    severity: 'Critical',
    location: 'Serilingampally / Kondapur (HYD-PZ-104)',
    evidence: 'Observed depth shifted from 15.10 m bgl to 18.40 m bgl over 90 days (-3.30 m drop) in an Over-Exploited granite zone.',
    uncertainty: 'Low short-term uncertainty (±0.21 m at 24h); Moderate at 30d (±1.22 m at 80% CI).',
    recommendedAction: 'Issue advisory for staggered community borewell pumping and prioritize Ward 104 recharge shaft inspection.',
  },
  {
    id: 'EW-02',
    category: 'Concerning Predicted Change',
    severity: 'Warning',
    location: 'Kukatpally & Miyapur Corridor',
    evidence: '30-day model projection indicates +1.6 to +2.0 m additional depth-to-water-level decline if dry spell persists.',
    uncertainty: '80% prediction interval spans ±1.22 m; dependent on pre-monsoon convection rainfall.',
    recommendedAction: 'Pre-position municipal tanker contingency plans and enforce rooftop RWH compliance checks.',
  },
  {
    id: 'EW-03',
    category: 'Stale Monitoring Data',
    severity: 'Warning',
    location: 'Malkajgiri Manual Well #019 (HYD-MN-019)',
    evidence: 'Last verified manual dipper reading was recorded 38 days ago; sub-monthly forecasts are automatically suppressed.',
    uncertainty: 'High uncertainty (±2.70 m at 90% CI over 3 months) due to stale baseline.',
    recommendedAction: 'Schedule field technician manual calibration visit within 72 hours or prioritize telemetry retrofit.',
  },
  {
    id: 'EW-04',
    category: 'Coverage Gap',
    severity: 'Critical',
    location: 'Patancheru Fringe / Tellapur & Hayathnagar Outer',
    evidence: '4.2+ km radius without active piezometers; rapid residential expansion lacks baseline observations.',
    uncertainty: 'Forecasting disabled (Insufficient Data). No continuous heatmap generated per scientific policy.',
    recommendedAction: 'Deploy candidate telemetry sensor #SENS-C1 and manual calibration point #CAL-C2.',
  },
  {
    id: 'EW-05',
    category: 'High Forecast Uncertainty',
    severity: 'Advisory',
    location: '60–90 Day Horizons (Citywide)',
    evidence: '90% prediction intervals widen beyond ±2.5 m due to monsoon onset timing variance and unmonitored private extraction.',
    uncertainty: 'High (90% interval width > 5.0 m in Over-Exploited zones).',
    recommendedAction: 'Use 60–90 day bands for directional preparedness only, not fixed pumping quotas.',
  },
  {
    id: 'EW-06',
    category: 'Measurement Reliability',
    severity: 'Advisory',
    location: 'Uppal Industrial Transition Pocket',
    evidence: 'Transient spike artifacts detected in uncalibrated logger series; flagged for quality verification.',
    uncertainty: 'Reliability downgraded to Moderate pending field check.',
    recommendedAction: 'Cross-check logger against manual tape measurement during next refresh cycle.',
  },
];

export interface GisZone {
  id: string;
  name: string;
  wardRange: string;
  cx: number;
  cy: number;
  rx: number;
  ry: number;
  coverageStatus: 'Monitored' | 'Partial Coverage' | 'Blind Spot';
  aquifer: string;
  geology: string;
  fractureDepth: string;
  extractionClass: 'Safe' | 'Semi-Critical' | 'Critical' | 'Over-Exploited' | 'Unassessed';
  rechargeMechanism: string;
  managementAdvice: string;
  vulnerabilityWhy: string[];
  indicators: {
    trend: string;
    predictedDelta: string;
    rainfallDeficit: string;
    coverage: string;
    reliability: string;
    uncertainty: string;
    evidenceCount: string;
  };
}

export const GIS_ZONES: GisZone[] = [
  {
    id: 'Z-WEST',
    name: 'Serilingampally & Kondapur',
    wardRange: 'Wards 104–112',
    cx: 24,
    cy: 42,
    rx: 15,
    ry: 13,
    coverageStatus: 'Monitored',
    aquifer: 'Archaean Pink & Grey Granite (CGWB Unit-I)',
    geology: '12–18 m weathered residuum over fractured crystalline bedrock (30–85 m)',
    fractureDepth: '35 m – 78 m bgl',
    extractionClass: 'Over-Exploited',
    rechargeMechanism: 'Vertical percolation via weathered mantle + deep fracture lineaments; low natural storage.',
    managementAdvice: 'Deep recharge shafts (15–25 m) coupled with staggered pumping schedules.',
    vulnerabilityWhy: [
      'Sustained 90-day observed decline of 3.3 m in HYD-PZ-104',
      'Over-Exploited CGWB extraction status (>100% stage of development)',
      'High impervious urban cover limiting natural monsoon infiltration',
    ],
    indicators: {
      trend: 'Steep Decline (-1.1 m/mo)',
      predictedDelta: '+1.98 m deeper (30d)',
      rainfallDeficit: '-24% vs 10-yr normal',
      coverage: '78% (Telemetry + Manual)',
      reliability: 'High (2h fresh)',
      uncertainty: 'Moderate (±1.22 m @ 80% CI)',
      evidenceCount: '4 telemetry logs + CGWB NAQUIM',
    },
  },
  {
    id: 'Z-NW-GAP',
    name: 'Tellapur / Patancheru Fringe',
    wardRange: 'Outer NW Expansion Belt',
    cx: 15,
    cy: 20,
    rx: 11,
    ry: 9,
    coverageStatus: 'Blind Spot',
    aquifer: 'Unmapped Transition (Inferred Granitic Gneiss)',
    geology: 'Regional CGWB scale only; local fracture orientation unverified',
    fractureDepth: 'Unverified locally',
    extractionClass: 'Unassessed',
    rechargeMechanism: 'Requires local hydrogeological survey before engineered shaft siting.',
    managementAdvice: 'Install 1 telemetry piezometer + 1 automatic rain gauge before issuing local forecasts.',
    vulnerabilityWhy: [
      'Zero active monitoring stations within 4.2 km radius',
      'Rapid peri-urban residential construction creating unseen demand',
      'No baseline groundwater trend—forecasting intentionally withheld',
    ],
    indicators: {
      trend: 'Unavailable (No Station)',
      predictedDelta: 'Suppressed (Insufficient Data)',
      rainfallDeficit: 'Interpolated from 12 km IMD gauge',
      coverage: '12% (Blind Spot)',
      reliability: 'Insufficient Data',
      uncertainty: 'Unquantified — Do Not Fabricate',
      evidenceCount: '0 local stations (14 community reports)',
    },
  },
  {
    id: 'Z-CENTRAL',
    name: 'Jubilee Hills / Banjara Hills',
    wardRange: 'Wards 92–98',
    cx: 45,
    cy: 48,
    rx: 13,
    ry: 11,
    coverageStatus: 'Partial Coverage',
    aquifer: 'Fractured Granite with Dolerite Dyke Intrusions',
    geology: 'Thin weathered zone (6–10 m); dyke barriers compartmentalize groundwater flow',
    fractureDepth: '25 m – 65 m bgl',
    extractionClass: 'Critical',
    rechargeMechanism: 'Localized runoff capture along rocky slopes and check structures.',
    managementAdvice: 'Rooftop RWH + contour recharge trenches uphill of dyke barriers.',
    vulnerabilityWhy: [
      'Thin weathered layer causes rapid seasonal depletion after dry weeks',
      'Dolerite dykes restrict lateral inflow from neighbouring pockets',
      'Moderate coverage gap in steep residential enclaves',
    ],
    indicators: {
      trend: 'Moderate Decline (-0.6 m/mo)',
      predictedDelta: '+1.10 m deeper (30d)',
      rainfallDeficit: '-19% vs 10-yr normal',
      coverage: '54% (Partial)',
      reliability: 'Moderate',
      uncertainty: 'Moderate (±1.45 m @ 80% CI)',
      evidenceCount: '2 stations + NAQUIM lithology',
    },
  },
  {
    id: 'Z-NE',
    name: 'Malkajgiri & Secunderabad',
    wardRange: 'Wards 136–144',
    cx: 62,
    cy: 27,
    rx: 14,
    ry: 11,
    coverageStatus: 'Partial Coverage',
    aquifer: 'Weathered Granite & Pegmatite Veins',
    geology: '10–15 m weathered mantle; moderate storativity',
    fractureDepth: '30 m – 70 m bgl',
    extractionClass: 'Critical',
    rechargeMechanism: 'Tank/lake-bed seepage (Safilguda / Ramakrishnapuram) + urban RWH.',
    managementAdvice: 'Refresh manual well logs monthly; convert #019 to telemetry.',
    vulnerabilityWhy: [
      'Manual monitoring log is 38 days stale, elevating forecast uncertainty',
      'Critical historical CGWB extraction classification',
      'High reliance on community borewells during April–June',
    ],
    indicators: {
      trend: 'Declining (-0.7 m/mo)',
      predictedDelta: '+1.95 m (Monthly horizon only)',
      rainfallDeficit: '-15% vs 10-yr normal',
      coverage: '61% (Manual-heavy)',
      reliability: 'Moderate (Stale 38d)',
      uncertainty: 'High (±2.70 m @ 90% CI)',
      evidenceCount: '1 manual well + lake buffer data',
    },
  },
  {
    id: 'Z-EAST',
    name: 'LB Nagar & Uppal',
    wardRange: 'Wards 18–28',
    cx: 74,
    cy: 62,
    rx: 15,
    ry: 13,
    coverageStatus: 'Monitored',
    aquifer: 'Moderately Weathered Granitic Gneiss',
    geology: '14–20 m thicker weathered saprolite supporting better seasonal retention',
    fractureDepth: '28 m – 68 m bgl',
    extractionClass: 'Semi-Critical',
    rechargeMechanism: 'Musi sub-basin alluvial pockets + residential recharge pits.',
    managementAdvice: 'Maintain Semi-Critical balance via mandatory RWH in new layouts.',
    vulnerabilityWhy: [
      'Currently more resilient than West Zone, but seasonal drawdown persists',
      'Localized industrial pocket near Uppal shows logger reliability flags',
    ],
    indicators: {
      trend: 'Gradual Decline (-0.35 m/mo)',
      predictedDelta: '+0.65 m deeper (30d)',
      rainfallDeficit: '-12% vs 10-yr normal',
      coverage: '74% (Telemetry)',
      reliability: 'Verified High',
      uncertainty: 'Moderate (±0.75 m @ 80% CI)',
      evidenceCount: '3 telemetry stations + CGWB',
    },
  },
  {
    id: 'Z-SE-GAP',
    name: 'Hayathnagar Outer Fringe',
    wardRange: 'Peri-Urban SE',
    cx: 86,
    cy: 79,
    rx: 10,
    ry: 8,
    coverageStatus: 'Blind Spot',
    aquifer: 'Granitic Pediplain (Regional CGWB)',
    geology: 'Unverified local well logs',
    fractureDepth: 'Unverified',
    extractionClass: 'Unassessed',
    rechargeMechanism: 'Open catchment runoff potential; needs gauge verification.',
    managementAdvice: 'Prioritize manual calibration point + community rain gauge.',
    vulnerabilityWhy: [
      'Monitoring blind spot beyond eastern municipal telemetry boundary',
      'Rising tanker dependency reported by peri-urban layouts',
    ],
    indicators: {
      trend: 'Unavailable (Blind Spot)',
      predictedDelta: 'Suppressed (Insufficient Data)',
      rainfallDeficit: 'No local gauge',
      coverage: '8% (Blind Spot)',
      reliability: 'Insufficient Data',
      uncertainty: 'Unquantified',
      evidenceCount: '0 stations',
    },
  },
];

export interface CandidateSensor {
  id: string;
  kind: 'New Groundwater Telemetry Sensor' | 'Manual Calibration Point' | 'Rainfall Monitoring Station';
  location: string;
  mapX: number;
  mapY: number;
  coverageGainPct: number;
  rationale: string;
  estimatedCapexLakhs: number;
}

export const CANDIDATE_SENSORS: CandidateSensor[] = [
  {
    id: 'SENS-C1',
    kind: 'New Groundwater Telemetry Sensor',
    location: 'Tellapur–Kollur Corridor (NW Blind Spot)',
    mapX: 15,
    mapY: 20,
    coverageGainPct: 14.5,
    rationale: 'Eliminates a 4.2 km unmonitored radius in the fastest-urbanizing residential belt.',
    estimatedCapexLakhs: 4.8,
  },
  {
    id: 'CAL-C2',
    kind: 'Manual Calibration Point',
    location: 'Jubilee Hills Dyke Boundary',
    mapX: 43,
    mapY: 42,
    coverageGainPct: 6.2,
    rationale: 'Captures sharp hydraulic gradient changes across the dolerite dyke intrusion.',
    estimatedCapexLakhs: 0.9,
  },
  {
    id: 'RAIN-C3',
    kind: 'Rainfall Monitoring Station',
    location: 'Hayathnagar Outer Catchment',
    mapX: 86,
    mapY: 79,
    coverageGainPct: 9.8,
    rationale: 'Reduces rainfall interpolation error for SE peri-urban recharge & forecast models.',
    estimatedCapexLakhs: 2.1,
  },
];

export interface InterventionOption {
  id: string;
  name: string;
  category: 'Supply & Recharge' | 'Demand & Governance' | 'Monitoring Infrastructure';
  costLakhs: number;
  annualWaterSavedML: number;
  tankerSpendAvoidedLakhs: number;
  feasibility: 'High' | 'Moderate';
  bestFor: string;
}

export const INTERVENTIONS: InterventionOption[] = [
  {
    id: 'INT-RWH',
    name: 'Residential Rooftop Rainwater Harvesting',
    category: 'Supply & Recharge',
    costLakhs: 18,
    annualWaterSavedML: 42,
    tankerSpendAvoidedLakhs: 26,
    feasibility: 'High',
    bestFor: 'Dense apartment clusters in West & Central zones',
  },
  {
    id: 'INT-PIT',
    name: 'Community Recharge Pits (Weathered Zone)',
    category: 'Supply & Recharge',
    costLakhs: 12,
    annualWaterSavedML: 29,
    tankerSpendAvoidedLakhs: 17,
    feasibility: 'High',
    bestFor: 'Public parks & storm drains in LB Nagar / Malkajgiri',
  },
  {
    id: 'INT-SHAFT',
    name: 'Deep Borewell Recharge Shafts (15–25 m)',
    category: 'Supply & Recharge',
    costLakhs: 24,
    annualWaterSavedML: 51,
    tankerSpendAvoidedLakhs: 32,
    feasibility: 'Moderate',
    bestFor: 'Over-Exploited fractured granite zones (Kondapur / Serilingampally)',
  },
  {
    id: 'INT-STAGGER',
    name: 'Staggered Groundwater Pumping Schedules',
    category: 'Demand & Governance',
    costLakhs: 2.5,
    annualWaterSavedML: 24,
    tankerSpendAvoidedLakhs: 14,
    feasibility: 'High',
    bestFor: 'Immediate peak-summer drawdown relief with zero civil works',
  },
  {
    id: 'INT-RECYCLE',
    name: 'Decentralized Greywater / STP Recycling',
    category: 'Demand & Governance',
    costLakhs: 34,
    annualWaterSavedML: 64,
    tankerSpendAvoidedLakhs: 41,
    feasibility: 'Moderate',
    bestFor: 'Gated communities > 150 flats to replace flushing & landscaping demand',
  },
  {
    id: 'INT-CONSERVE',
    name: 'Smart Metering & Conservation Audits',
    category: 'Demand & Governance',
    costLakhs: 6,
    annualWaterSavedML: 19,
    tankerSpendAvoidedLakhs: 11,
    feasibility: 'High',
    bestFor: 'High-consumption commercial & residential blocks',
  },
  {
    id: 'INT-ALT',
    name: 'Alternative Municipal Surface Supply Balancing',
    category: 'Supply & Recharge',
    costLakhs: 28,
    annualWaterSavedML: 48,
    tankerSpendAvoidedLakhs: 29,
    feasibility: 'Moderate',
    bestFor: 'Critical wards needing temporary borewell rest',
  },
  {
    id: 'INT-SENS',
    name: 'Additional Telemetry & Calibration Sensors',
    category: 'Monitoring Infrastructure',
    costLakhs: 7.8,
    annualWaterSavedML: 12,
    tankerSpendAvoidedLakhs: 9,
    feasibility: 'High',
    bestFor: 'Closing Tellapur & Hayathnagar blind spots to cut forecast uncertainty',
  },
];

export interface CommunityReport {
  id: string;
  ward: string;
  issueType:
    | 'Water Shortage'
    | 'Reduced Borewell Output'
    | 'Borewell Failure'
    | 'Municipal Supply Disruption'
    | 'Increased Tanker Dependency'
    | 'Water Leakage';
  note: string;
  submittedAt: string;
  verificationTag: 'Supplementary Unverified Community Input';
}

export const INITIAL_COMMUNITY_REPORTS: CommunityReport[] = [
  {
    id: 'CR-301',
    ward: 'Ward 104 — Kondapur',
    issueType: 'Increased Tanker Dependency',
    note: '40-flat association shifted from 1 tanker/week to 4 tankers/week since mid-month.',
    submittedAt: '3h ago',
    verificationTag: 'Supplementary Unverified Community Input',
  },
  {
    id: 'CR-302',
    ward: 'Tellapur Outer Fringe',
    issueType: 'Reduced Borewell Output',
    note: 'Morning pumping cycle drops pressure after 18 minutes across 3 adjacent blocks.',
    submittedAt: 'Yesterday',
    verificationTag: 'Supplementary Unverified Community Input',
  },
  {
    id: 'CR-303',
    ward: 'Ward 140 — Malkajgiri',
    issueType: 'Water Leakage',
    note: 'Main distribution valve leak near Anandbagh junction reported to local ward office.',
    submittedAt: '2d ago',
    verificationTag: 'Supplementary Unverified Community Input',
  },
];

export const DATASET_REFRESH_LOG = [
  {
    id: 'REF-108',
    dataset: 'TSGWD Piezometer Telemetry Registry',
    records: '58,630 records • 30 automated DWLR stations',
    timestamp: 'Phase B5 Live Database Checkpoint',
    qualityStatus: 'Verified (99.8% signal completeness; 2 noise flagged)',
  },
  {
    id: 'REF-107',
    dataset: 'CGWB & TSGWD Manual Sounding Archive',
    records: '177,698 records • 67 verified piezometer wells',
    timestamp: 'Phase B5 Live Database Checkpoint',
    qualityStatus: 'Verified Multi-Decadal Historical Baseline',
  },
  {
    id: 'REF-106',
    dataset: 'IMD Hyderabad AWS Point Daily Weather',
    records: '3,652 daily rows • 10-year continuous rainfall & temp',
    timestamp: 'Phase B5 Live Database Checkpoint',
    qualityStatus: 'Verified IMD Gridded Surface Forcing',
  },
  {
    id: 'REF-105',
    dataset: 'GHMC Municipal Wards & NAQUIM Hard-Rock Aquifer Layer',
    records: '150 administrative wards GeoJSON (5.2 MB polygon layer)',
    timestamp: 'Official 2018 Municipal Delimitation Reference',
    qualityStatus: 'Authoritative Geospatial Boundary Reference',
  },
];

export interface FeatureScopeItem {
  num: number;
  title: string;
  pillar: string;
  priority: 'P0 — Essential' | 'P1 — Important' | 'P2 — Supporting';
  progress: string;
  sectionTarget: string;
}

export const ALL_21_FEATURES: FeatureScopeItem[] = [
  { num: 1, title: 'Multi-Horizon Groundwater Forecasting', pillar: 'Forecasting & Early Warning', priority: 'P0 — Essential', progress: 'Operational • Live Verified', sectionTarget: 'forecasting' },
  { num: 2, title: 'Uncertainty-Aware Forecasting (80% & 90% CI)', pillar: 'Forecasting & Early Warning', priority: 'P0 — Essential', progress: 'Operational • Live Verified', sectionTarget: 'forecasting' },
  { num: 3, title: 'Virtual Groundwater Monitoring', pillar: 'Virtual Monitoring', priority: 'P0 — Essential', progress: 'Operational • Live Verified', sectionTarget: 'monitoring' },
  { num: 4, title: 'Geospatial Water Stress Simulation', pillar: 'Water Stress Simulation', priority: 'P0 — Essential', progress: 'Operational • Live Verified', sectionTarget: 'simulation' },
  { num: 5, title: 'Intelligent Sensor Placement', pillar: 'Virtual Monitoring', priority: 'P0 — Essential', progress: 'Operational • Live Verified', sectionTarget: 'monitoring' },
  { num: 6, title: 'Dynamic GIS Mapping (Leaflet + GHMC Wards)', pillar: 'Virtual Monitoring', priority: 'P0 — Essential', progress: 'Operational • Live Verified', sectionTarget: 'monitoring' },
  { num: 7, title: 'Aquifer-Aware Intelligence (CGWB / NAQUIM)', pillar: 'Virtual Monitoring', priority: 'P0 — Essential', progress: 'Operational • Live Verified', sectionTarget: 'monitoring' },
  { num: 8, title: 'Explainable Vulnerability Assessment', pillar: 'Water Stress Simulation', priority: 'P0 — Essential', progress: 'Operational • Live Verified', sectionTarget: 'simulation' },
  { num: 9, title: 'Climate Stress Testing', pillar: 'Water Stress Simulation', priority: 'P0 — Essential', progress: 'Operational • Live Verified', sectionTarget: 'simulation' },
  { num: 10, title: 'Predictive Intervention Optimisation', pillar: 'Intervention Planning', priority: 'P1 — Important', progress: 'Operational • Live Verified', sectionTarget: 'interventions' },
  { num: 11, title: 'Recharge Potential Assessment', pillar: 'Intervention Planning', priority: 'P1 — Important', progress: 'Operational • Live Verified', sectionTarget: 'interventions' },
  { num: 12, title: 'Economic Impact Analysis', pillar: 'Intervention Planning', priority: 'P1 — Important', progress: 'Operational • Live Verified', sectionTarget: 'interventions' },
  { num: 13, title: 'Intelligent Early Warning System', pillar: 'Forecasting & Early Warning', priority: 'P0 — Essential', progress: 'Operational • Live Verified', sectionTarget: 'forecasting' },
  { num: 14, title: 'Impact-Based Municipal Incident Reports', pillar: 'Government Decision Support', priority: 'P1 — Important', progress: 'Operational • Live Verified', sectionTarget: 'portals' },
  { num: 15, title: 'Explainable AI (XAI / Feature Attribution)', pillar: 'Forecasting & Early Warning', priority: 'P0 — Essential', progress: 'Operational • Live Verified', sectionTarget: 'forecasting' },
  { num: 16, title: 'Community Feedback System (Persistent SQLite)', pillar: 'Community Engagement', priority: 'P2 — Supporting', progress: 'Operational • Live Verified', sectionTarget: 'portals' },
  { num: 17, title: 'Continuous Data Refresh Architecture', pillar: 'Government Decision Support', priority: 'P1 — Important', progress: 'Operational • Live Verified', sectionTarget: 'portals' },
  { num: 18, title: 'Model Transparency & Scientific Validation', pillar: 'Forecasting & Early Warning', priority: 'P0 — Essential', progress: 'Operational • Live Verified', sectionTarget: 'forecasting' },
  { num: 19, title: 'Government Intelligence Portal', pillar: 'Government Decision Support', priority: 'P1 — Important', progress: 'Operational • Live Verified', sectionTarget: 'portals' },
  { num: 20, title: 'Community Awareness Portal', pillar: 'Community Engagement', priority: 'P2 — Supporting', progress: 'Operational • Live Verified', sectionTarget: 'portals' },
  { num: 21, title: 'Multilingual Accessibility (Bhasini API: EN/TE/HI/UR)', pillar: 'Community Engagement', priority: 'P2 — Supporting', progress: 'Operational • Live Verified', sectionTarget: 'portals' },
];
