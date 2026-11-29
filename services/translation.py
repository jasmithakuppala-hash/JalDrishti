"""Backend English-template translation for https://bhasini.com/api/.
Pass dynamic values in {named} placeholders to protect numbers, units, and dates.
"""
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENDPOINT = "https://mcp.bhasini.com/v1/translate"
LANG = ("en", "te", "hi", "ur")

TERMS = {
    # Core domain concepts
    "Groundwater level": ("భూగర్భ జలమట్టం", "भूजल स्तर", "زیر زمین پانی کی سطح"),
    "Prediction interval": ("అంచనా పరిధి", "पूर्वानुमान अंतराल", "پیش گوئی کا وقفہ"),
    "Depth below ground level": ("భూమి ఉపరితలం కింద లోతు", "भूमि सतह से नीचे की गहराई", "زمینی سطح سے نیچے గہرائی"),
    "Below ground level": ("భూమి ఉపరితలం కింద", "भूमि सतह से नीचे", "زمینی سطح سے نیچے"),
    "Signed telemetry; vertical reference unresolved": (
        "సైన్డ్ టెలిమెట్రీ; నిలువు సూచన నిర్ధారణ కాలేదు",
        "हस्ताक्षरित टेलीमेट्री; ऊर्ध्वाधर संदर्भ अपुष्ट है",
        "دستخط شدہ ٹیلی میٹری؛ عمودی حوالہ غیر مصدقہ",
    ),
    "Persistence": ("స్థిరత్వం (పర్సిస్టెన్స్)", "दृढ़ता (पर्सिस्टेंस)", "استقامت (پرسسٹنس)"),
    # Reliability limitations and flags
    "Retrospective availability assumed": ("గత లభ్యత ఊహించబడింది", "पूर्वव्यापी उपलब्धता मानी गई", "ماضی کی دستیابی فرض کی گئی"),
    "Location not survey confirmed": ("స్థానం సర్వే ద్వారా నిర్ధారించబడలేదు", "स्थान सर्वेक्षण द्वारा पुष्ट नहीं है", "مقام کی سروے سے تصدیق نہیں ہوئی"),
    "Sensor reference unresolved": ("సెన్సార్ సూచన స్థాయి నిర్ధారణ కాలేదు", "सेंसर का संदर्भ स्तर अपुष्ट है", "سینسر کی حوالہ سطح کی تصدیق نہیں ہوئی"),
    "Missing observations": ("పరిశీలనలు అందుబాటులో లేవు", "प्रेक्षण उपलब्ध नहीं हैं", "مشاہدات دستیاب نہیں ہیں"),
    "Stale data": ("పాత డేటా", "पुराना डेटा", "پرانا ڈیٹا"),
    "Stale observation": ("పాత పరిశీలన", "पुराना प्रेक्षण", "پرانا مشاہدہ"),
    "Insufficient validation": ("తగినంత ధృవీకరణ లేదు", "अपर्याप्त सत्यापन", "ناکافی توثیق"),
    "Interval unavailable": ("అంచనా పరిధి అందుబాటులో లేదు", "पूर्वानुमान अंतराल उपलब्ध नहीं है", "پیش گوئی کا وقفہ دستیاب نہیں ہے"),
    "Interval width tolerance unspecified": ("పరిధి వెడల్పు సహనం పేర్కొనబడలేదు", "अंतराल चौड़ाई सहनशीलता अनिर्दिष्ट है", "وقفہ کی چوڑائی کی గنجائش غیر متعین ہے"),
    "Wide prediction interval": ("విస్తృత అంచనా పరిధి", "विस्तृत पूर्वानुमान अंतराल", "پیش گوئی کا وسیع وقفہ"),
    # System descriptions & advisories
    "Community Water Stress Forecasting and Early Warning System": (
        "సమాజ నీటి కొరత అంచనా మరియు ముందస్తు హెచ్చరిక వ్యవస్థ",
        "सामुदायिक जल तनाव पूर्वानुमान और पूर्व चेतावनी प्रणाली",
        "کمیونٹی واٹر اسٹریس پیشن گوئی اور قبل از وقت انتباہی نظام",
    ),
    "Water resource advisory: Monitor local extraction and recharge.": (
        "నీటి వనరుల సలహా: స్థానిక వినియోగం మరియు రీఛార్జ్‌ను పర్యవేక్షించండి.",
        "जल संसाधन परामर्श: स्थानीय दोहन और पुनर्भरण की निगरानी करें।",
        "آبی وسائل کا مشورہ: مقامی نکاسی اور ریچارج کی نگرانی کریں۔",
    ),
    "Summer Drawdown Advisory: Restrict Lawn Sprinklers": (
        "వేసవి నీటిమట్టం సలహా: పచ్చిక స్ప్రింక్లర్లను పరిమితం చేయండి",
        "ग्रीष्मकालीन जलस्तर गिरावट सलाह: लॉन स्प्रिंकलर सीमित करें",
        "موسم گرما میں پانی کی سطح میں کمی کا مشورہ: لان اسپرنکلرز کو محدود کریں",
    ),
    "Deep aquifer drawdown observed in Western Hyderabad. Restrict decorative gardening and vehicle washing using borewell water.": (
        "పశ్చిమ హైదరాబాద్‌లో లోతైన జలాశయ మట్టం తగ్గింది. బోరుబావి నీటితో తోటపని మరియు వాహనాలు కడగడం నియంత్రించండి.",
        "पश्चिमी हैदराबाद में गहरे जलभृत में गिरावट देखी गई। बोरवेल के पानी से बागवानी और वाहन धोने पर रोक लगाएं।",
        "مغربی حیدرآباد میں گہرے آبی ذخائر میں کمی دیکھی گئی۔ بورویل کے پانی سے باغبانی اور گاڑیاں دھونے پر پابندی لگائیں۔",
    ),
    "Switch to treated greywater for non-potable gardening.": (
        "తాగునీరు కాని తోటపని కోసం శుద్ధి చేసిన గ్రేవాటర్‌ను ఉపయోగించండి.",
        "गैर-पेय बागवानी के लिए उपचारित ग्रे-वाटर का उपयोग करें।",
        "غیر پینے کے قابل باغبانی کے لیے ٹریٹ شدہ گرے واٹر کا استعمال کریں۔",
    ),
    "Pre-Monsoon Rooftop Harvesting Clean-Up": (
        "వర్షాకాలానికి ముందు రూఫ్‌టాప్ హార్వెస్టింగ్ శుభ్రత",
        "मानसून पूर्व छत वर्षा जल संचयन सफाई",
        "مانسون سے پہلے چھت پر بارش کا پانی جمع کرنے کی صفائی",
    ),
    "Clear rooftop catchments and replace gravel in filter chambers before the onset of monsoon showers.": (
        "వర్షాలు ప్రారంభం కావడానికి ముందే పైకప్పులు శుభ్రం చేసి ఫిల్టర్ ఛాంబర్లలో కంకర మార్చండి.",
        "मानसून की बारिश शुरू होने से पहले छत के जल संग्रहण क्षेत्रों को साफ करें और फिल्टर कक्षों में बजरी बदलें।",
        "مانسون کی بارشوں سے پہلے چھتوں کو صاف کریں اور فلٹر چیمبرز میں بجری تبدیل کریں۔",
    ),
    "Ensure bypass valve is open for the first 15 minutes of first seasonal rain.": (
        "మొదటి వర్షపు మొదటి 15 నిమిషాల పాటు బైపాస్ వాల్వ్ తెరిచి ఉంచేలా చూసుకోండి.",
        "पहली मौसमी बारिश के पहले 15 मिनट के लिए बाईपास वाल्व खुला रखना सुनिश्चित करें।",
        "پہلی موسمی بارش کے پہلے 15 منٹ کے لیے بائی پاس والو کھلا رکھنا یقینی بنائیں۔",
    ),
    "Official Tanker Booking Channels": (
        "అధికారిక ట్యాంకర్ బుకింగ్ మార్గాలు",
        "आधिकारिक टैंकर बुकिंग चैनल",
        "سرکاری ٹینکر بکنگ چینلز",
    ),
    "Book water tankers via official HMWSSB app or dial 155313 to prevent unmetered commercial tariff exploitation.": (
        "వాణిజ్య టారిఫ్ దోపిడీని నివారించడానికి అధికారిక HMWSSB యాప్ లేదా 155313 డయల్ ద్వారా నీటి ట్యాంకర్లను బుక్ చేయండి.",
        "अमीटर्ड वाणिज्यिक शोषण से बचने के लिए आधिकारिक HMWSSB ऐप या 155313 पर कॉल करके पानी के टैंकर बुक करें।",
        "غیر میٹر شدہ تجارتی استحصال سے بچنے کے لیے سرکاری HMWSSB ایپ یا 155313 پر ڈائل کر کے پانی کے ٹینکر بک کریں۔",
    ),
    "Report illegal tanker extraction at community open borewells.": (
        "కమ్యూనిటీ బహిరంగ బోరుబావుల వద్ద అక్రమ ట్యాంకర్ల ద్వారా నీటి తరలింపును నివేదించండి.",
        "सामुदायिक खुले बोरवेलों पर अवैध टैंकर जल निष्कर्षण की रिपोर्ट करें।",
        "کمیونٹی کے کھلے بورویلز سے ٹینکروں کے غیر قانونی پانی نکالنے کی اطلاع دیں۔",
    ),
}

FLAG_MAP = {
    "retrospective_availability_assumed": "Retrospective availability assumed",
    "location_not_survey_confirmed": "Location not survey confirmed",
    "sensor_reference_unresolved": "Sensor reference unresolved",
    "missing_observations": "Missing observations",
    "stale_observation": "Stale observation",
    "insufficient_validation": "Insufficient validation",
    "interval_unavailable": "Interval unavailable",
    "interval_width_tolerance_unspecified": "Interval width tolerance unspecified",
    "wide_prediction_interval": "Wide prediction interval",
}

FIELDS = re.compile(r"\{[A-Za-z_]\w*\}")
# Free text containing observations must use placeholders, keeping values out of provider requests.
UNSAFE = re.compile(r"\d|%|°|\b(?:m|mm|mbgl|km|kmph|mg/L|TSGWD_\w+)\b")


class TranslationService:
    def __init__(self, db_path=None, settings=None, post=None):
        env = {}
        if settings is None:
            path = ROOT / ".env"
            if path.exists():
                for line in path.read_text(encoding="utf-8-sig").splitlines():
                    if line.startswith("BHASINI_") and "=" in line:
                        k, v = line.split("=", 1)
                        env[k.strip()] = v.strip()
            env.update(os.environ)
        else:
            env = settings
        self.key = env.get("BHASINI_API_KEY", "")
        self.live = env.get("BHASINI_LIVE_ENABLED") == "1" and env.get("BHASINI_DEDICATED_FREE_ONLY_ACCOUNT") == "1"
        self.limit = min(10000, max(0, int(env.get("BHASINI_FREE_CHAR_LIMIT") or 0)))
        self.endpoint = env.get("BHASINI_ENDPOINT") or env.get("BHASINI_URL") or DEFAULT_ENDPOINT
        self.post = post or requests.post
        self.path = Path(db_path or ROOT / ".runtime/translation.sqlite")
        self.path.parent.mkdir(exist_ok=True, parents=True)
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript(
                "CREATE TABLE IF NOT EXISTS cache(lang TEXT, template TEXT, output TEXT, PRIMARY KEY(lang, template));"
                "CREATE TABLE IF NOT EXISTS budget(id INTEGER PRIMARY KEY, reserved INTEGER);"
                "INSERT OR IGNORE INTO budget VALUES(1, 0);"
            )

    def usage(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT reserved FROM budget WHERE id=1").fetchone()[0]

    def translate_flag(self, flag, target):
        """Translate a reliability flag code (e.g. 'sensor_reference_unresolved') into target language."""
        template = FLAG_MAP.get(flag, flag.replace("_", " ").capitalize())
        return self.translate(template, target)

    def translate_forecast(self, forecast_dict, target):
        """Create a localized view of a forecast dictionary with translated reference and flags."""
        if target == "en":
            return dict(
                forecast_dict,
                target_language="en",
                translated_reference=forecast_dict.get("reference"),
                translated_flags=forecast_dict.get("flags", []),
            )
        translated_ref = self.translate(forecast_dict.get("reference", ""), target)["text"]
        translated_flags = [
            self.translate_flag(f, target)["text"]
            for f in forecast_dict.get("flags", [])
        ]
        translated_advisory = self.translate(
            "Water resource advisory: Monitor local extraction and recharge.", target
        )["text"]
        return dict(
            forecast_dict,
            target_language=target,
            translated_reference=translated_ref,
            translated_flags=translated_flags,
            translated_advisory=translated_advisory,
        )

    def translate(self, template, target, values=None):
        values = values or {}

        def render(s):
            return FIELDS.sub(lambda m: str(values.get(m[0][1:-1], m[0])), s)

        # All translated non-English text requires human review rather than claiming 100% accuracy
        def result(s, lang, source):
            return dict(text=render(s), language=lang, source=source, human_review_required=(lang != "en"))

        english = lambda why: result(template, "en", why)

        if target not in LANG:
            raise ValueError(f"Unsupported language '{target}'. Supported: {LANG}")
        if target == "en":
            return english("source")
        if template in TERMS:
            return result(TERMS[template][LANG.index(target) - 1], target, "dictionary")

        english("source")  # Validate all supplied fields before reserving budget.
        if UNSAFE.search(FIELDS.sub("", template)) or len(template) > 5000:
            return english("use_protected_template")

        with closing(sqlite3.connect(self.path, timeout=5)) as db:
            hit = db.execute("SELECT output FROM cache WHERE lang=? AND template=?", (target, template)).fetchone()
            if hit:
                return result(hit[0], target, "cache")
            if not self.live or not self.key:
                return english("offline")
            count = len(template.encode("utf-16-le")) // 2
            if count > 5000:
                return english("too_long")
            with db:
                reserved = db.execute(
                    "UPDATE budget SET reserved=reserved+? WHERE id=1 AND reserved+?<=?",
                    (count, count, self.limit),
                )
                if reserved.rowcount != 1:
                    return english("free_limit")

            try:
                # https://bhasini.com/api/ request format:
                # POST https://mcp.bhasini.com/v1/translate
                # Headers: Content-Type: application/json, Authorization: Bearer <API_KEY>
                # Body: {"text": "...", "target": "hi", "source": "en"}
                headers = {"Content-Type": "application/json"}
                if self.key:
                    headers["Authorization"] = f"Bearer {self.key}" if not self.key.startswith("Bearer ") else self.key

                payload = dict(text=template, target=target, source="en")

                response = self.post(
                    self.endpoint,
                    json=payload,
                    headers=headers,
                    timeout=(3, 8),
                    allow_redirects=False,
                )
                if response.status_code != 200:
                    return english("provider_error")

                body = response.json()
                s = None
                if isinstance(body, dict):
                    # Official https://bhasini.com/api/ returns {"translation": "...", "creditsLeft": ...}
                    s = (
                        body.get("translation")
                        or body.get("translatedText")
                        or body.get("translated")
                        or body.get("result")
                    )
                    if not s and isinstance(body.get("output"), str):
                        s = body.get("output")

                if (
                    not isinstance(s, str)
                    or not s.strip()
                    or sorted(FIELDS.findall(s)) != sorted(FIELDS.findall(template))
                    or UNSAFE.search(FIELDS.sub("", s))
                ):
                    return english("invalid_translation")

                with db:
                    db.execute("INSERT OR REPLACE INTO cache VALUES(?,?,?)", (target, template, s))
                return result(s, target, "bhasini")
            except (requests.RequestException, ValueError, TypeError, AttributeError, KeyError):
                return english("provider_error")
