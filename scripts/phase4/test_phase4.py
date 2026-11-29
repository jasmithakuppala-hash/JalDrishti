"""Phase 4 verification and service test suite."""
import hashlib
import json
import sqlite3
import sys
import unittest
from contextlib import closing
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from services.forecast import ForecastEngine, ROOT, MODELS
from services.translation import TranslationService, TERMS, FLAG_MAP

class TestPhase4FrozenEvaluation(unittest.TestCase):
    """Verify frozen models, evaluation metrics, and model selection decisions."""

    def setUp(self):
        self.frozen_path = MODELS / "frozen.json"
        self.approved_path = MODELS / "approved.json"
        self.metrics_path = ROOT / "reports/phase4/final_metrics.csv"

    def test_freeze_integrity(self):
        self.assertTrue(self.frozen_path.exists())
        self.assertTrue(self.approved_path.exists())
        frozen_bytes = self.frozen_path.read_bytes()
        approved = json.loads(self.approved_path.read_text())
        expected_sha = hashlib.sha256(frozen_bytes).hexdigest()
        self.assertEqual(approved["freeze_sha256"], expected_sha)

    def test_frozen_model_decisions(self):
        approved = json.loads(self.approved_path.read_text())
        methods = approved["methods"]
        expected_horizons = [
            "manual_1", "telemetry_6", "telemetry_24", "telemetry_168",
            "telemetry_360", "telemetry_720", "telemetry_1440", "telemetry_2160"
        ]
        self.assertEqual(sorted(methods.keys()), sorted(expected_horizons))
        for code, decision in methods.items():
            self.assertEqual(decision["method"], "persistence", f"Horizon {code} should retain persistence")
            if code == "manual_1":
                self.assertTrue(decision["insufficient_validation"])
            else:
                self.assertFalse(decision["insufficient_validation"])

    def test_challenger_failure_evidence(self):
        df = pd.read_csv(self.metrics_path)
        # Check 90 days (2160h): CatBoost vs Persistence
        cb_test = df[(df.lead == 2160) & (df.split == "test") & (df.method == "CatBoost")].iloc[0]
        pers_test = df[(df.lead == 2160) & (df.split == "test") & (df.method == "persistence")].iloc[0]
        cb_spatial = df[(df.lead == 2160) & (df.split == "spatial_test") & (df.method == "CatBoost")].iloc[0]
        pers_spatial = df[(df.lead == 2160) & (df.split == "spatial_test") & (df.method == "persistence")].iloc[0]

        self.assertAlmostEqual(cb_test.mae, 4.61366, places=4)
        self.assertAlmostEqual(pers_test.mae, 3.68308, places=4)
        self.assertAlmostEqual(cb_spatial.mae, 9.54778, places=4)
        self.assertAlmostEqual(pers_spatial.mae, 6.57312, places=4)
        self.assertLess(cb_test.gain_pct, 0, "CatBoost temporal gain is negative")
        self.assertLess(cb_spatial.gain_pct, 0, "CatBoost spatial gain is negative")

        # Check 60 days (1440h): HGB vs Persistence
        hgb_test = df[(df.lead == 1440) & (df.split == "test") & (df.method == "HGB")].iloc[0]
        self.assertLess(hgb_test.gain_pct, 0, "HGB temporal gain is negative")

        # Check 1 month manual: seasonal_with_persistence vs Persistence
        man_test = df[(df.network == "manual") & (df.split == "test") & (df.method == "seasonal_with_persistence")].iloc[0]
        self.assertLess(man_test.gain_pct, 0, "Manual seasonal temporal gain is negative")
        man_spat = df[(df.network == "manual") & (df.split == "spatial_test") & (df.method == "seasonal_with_persistence")].iloc[0]
        self.assertLess(man_spat.n, 20, "Manual spatial test has fewer than 20 cases")
        self.assertLess(man_spat.stations, 3, "Manual spatial test has fewer than 3 stations")


class TestForecastingService(unittest.TestCase):
    """Test unified forecasting engine, intervals, station metadata, and safety flags."""

    @classmethod
    def setUpClass(cls):
        cls.engine = ForecastEngine()

    def test_station_listing_and_filtering(self):
        all_stations = self.engine.list_stations()
        self.assertGreater(len(all_stations), 50)
        telemetry = self.engine.list_stations("telemetry")
        manual = self.engine.list_stations("manual")
        self.assertEqual(len(all_stations), len(telemetry) + len(manual))
        self.assertTrue(all(s["network"] == "telemetry" for s in telemetry))
        self.assertTrue(all(s["network"] == "manual" for s in manual))

        with self.assertRaises(ValueError):
            self.engine.list_stations("invalid_network")

    def test_get_station(self):
        sample = self.engine.list_stations()[0]
        key = sample["station_key"]
        station = self.engine.get_station(key)
        self.assertEqual(station["station_key"], key)
        self.assertIn("latitude", station)
        self.assertIn("longitude", station)

        with self.assertRaises(KeyError):
            self.engine.get_station("nonexistent_station_key")

    def test_telemetry_short_lead_forecast(self):
        s_key = self.engine.list_stations("telemetry")[0]["station_key"]
        res = self.engine.forecast(s_key, "2026-02-02 00:00:00", 24)

        self.assertEqual(res["station_key"], s_key)
        self.assertEqual(res["network"], "telemetry")
        self.assertEqual(res["lead"], 24)
        self.assertEqual(res["horizon_unit"], "hours")
        self.assertEqual(res["model"], "persistence")
        self.assertEqual(res["version"], "phase4-v1")
        self.assertEqual(res["reference"], "signed telemetry; vertical reference unresolved")
        self.assertIn("disclaimer", res)
        self.assertIsInstance(res["predicted_value"], float)
        self.assertIn("0.8", res["intervals"])
        self.assertIn("0.9", res["intervals"])
        # Check symmetry around predicted value
        p = res["predicted_value"]
        low, high = res["intervals"]["0.9"]
        self.assertAlmostEqual((low + high) / 2, p, places=5)
        # Check flags
        self.assertIn("sensor_reference_unresolved", res["flags"])
        self.assertIn("retrospective_availability_assumed", res["flags"])
        self.assertIn("location_not_survey_confirmed", res["flags"])

    def test_telemetry_long_lead_forecast(self):
        s_key = self.engine.list_stations("telemetry")[0]["station_key"]
        res = self.engine.forecast(s_key, "2026-02-02 00:00:00", 2160, width_tolerance_m=5.0)

        self.assertEqual(res["lead"], 2160)
        self.assertIn("wide_prediction_interval", res["flags"])

    def test_manual_forecast(self):
        s_key = self.engine.list_stations("manual")[0]["station_key"]
        res = self.engine.forecast(s_key, "2026-02-01 00:00:00", 1)

        self.assertEqual(res["network"], "manual")
        self.assertEqual(res["lead"], 1)
        self.assertEqual(res["horizon_unit"], "months")
        self.assertEqual(res["reference"], "below ground level")
        self.assertIn("insufficient_validation", res["flags"])
        self.assertIn("interval_unavailable", res["flags"])

    def test_forecast_input_validation(self):
        s_tel = self.engine.list_stations("telemetry")[0]["station_key"]
        s_man = self.engine.list_stations("manual")[0]["station_key"]

        # Unknown station key
        with self.assertRaises(KeyError):
            self.engine.forecast("invalid_key", "2026-02-02 00:00:00", 24)

        # Unsupported lead
        with self.assertRaises(ValueError):
            self.engine.forecast(s_tel, "2026-02-02 00:00:00", 999)

        # Off-grid telemetry hour
        with self.assertRaises(ValueError):
            self.engine.forecast(s_tel, "2026-02-02 01:00:00", 24)

        # Off-grid manual date (not day 1)
        with self.assertRaises(ValueError):
            self.engine.forecast(s_man, "2026-02-05 00:00:00", 1)

        # Origin predates cutoff
        with self.assertRaises(ValueError):
            self.engine.forecast(s_tel, "2025-12-01 00:00:00", 24)

        # Invalid width tolerance
        with self.assertRaises(ValueError):
            self.engine.forecast(s_tel, "2026-02-02 00:00:00", 24, width_tolerance_m=-1.0)


class TestTranslationService(unittest.TestCase):
    """Test multilingual support, caching, budget limits, mock calls, and fallback."""

    def setUp(self):
        self.test_db = ROOT / ".runtime/test_translation.sqlite"
        if self.test_db.exists():
            self.test_db.unlink()

    def tearDown(self):
        if self.test_db.exists():
            self.test_db.unlink()

    def test_supported_languages_and_validation(self):
        service = TranslationService(db_path=self.test_db)
        with self.assertRaises(ValueError):
            service.translate("Hello", "fr")

    def test_english_identity(self):
        service = TranslationService(db_path=self.test_db)
        res = service.translate("Groundwater level for station {id}", "en", {"id": "ST01"})
        self.assertEqual(res["text"], "Groundwater level for station ST01")
        self.assertEqual(res["language"], "en")
        self.assertEqual(res["source"], "source")
        self.assertFalse(res["human_review_required"])

    def test_curated_dictionary_translations(self):
        service = TranslationService(db_path=self.test_db)
        for term, (te, hi, ur) in TERMS.items():
            r_te = service.translate(term, "te")
            self.assertEqual(r_te["text"], te)
            self.assertEqual(r_te["source"], "dictionary")
            self.assertTrue(r_te["human_review_required"])

            r_hi = service.translate(term, "hi")
            self.assertEqual(r_hi["text"], hi)
            self.assertEqual(r_hi["source"], "dictionary")

            r_ur = service.translate(term, "ur")
            self.assertEqual(r_ur["text"], ur)
            self.assertEqual(r_ur["source"], "dictionary")

    def test_flag_translation_helper(self):
        service = TranslationService(db_path=self.test_db)
        for flag in FLAG_MAP:
            r_te = service.translate_flag(flag, "te")
            self.assertEqual(r_te["language"], "te")
            self.assertEqual(r_te["source"], "dictionary")

    def test_offline_fallback(self):
        settings = {"BHASINI_LIVE_ENABLED": "0", "BHASINI_API_KEY": ""}
        service = TranslationService(db_path=self.test_db, settings=settings)
        res = service.translate("Unseen template for {station}", "te", {"station": "Station-A"})
        self.assertEqual(res["text"], "Unseen template for Station-A")
        self.assertEqual(res["language"], "en")
        self.assertEqual(res["source"], "offline")

    def test_caching(self):
        service = TranslationService(db_path=self.test_db)
        # Manually seed cache
        with closing(sqlite3.connect(self.test_db)) as db:
            with db:
                db.execute("INSERT INTO cache VALUES (?,?,?)", ("te", "Custom advisory", "కస్టమ్ సలహా"))
        res = service.translate("Custom advisory", "te")
        self.assertEqual(res["text"], "కస్టమ్ సలహా")
        self.assertEqual(res["source"], "cache")

    def test_character_limit_enforcement(self):
        settings = {
            "BHASINI_LIVE_ENABLED": "1",
            "BHASINI_DEDICATED_FREE_ONLY_ACCOUNT": "1",
            "BHASINI_API_KEY": "dummy_key",
            "BHASINI_FREE_CHAR_LIMIT": "10",
        }
        service = TranslationService(db_path=self.test_db, settings=settings)
        # Template has 30 characters -> exceeds 10 char limit
        res = service.translate("A fairly long template to translate", "hi")
        self.assertEqual(res["source"], "free_limit")
        self.assertEqual(res["language"], "en")

    def test_mocked_bhasini_api_call(self):
        captured = {}
        class MockResponse:
            status_code = 200
            def json(self):
                return {
                    "translation": "స్వాగతం {user}",
                    "source": "en",
                    "target": "te",
                    "characters": 16,
                    "freeCharsLeftToday": 9984
                }

        def mock_post(url, json=None, headers=None, **kwargs):
            captured["url"] = url
            captured["json"] = json
            captured["headers"] = headers
            return MockResponse()

        settings = {
            "BHASINI_LIVE_ENABLED": "1",
            "BHASINI_DEDICATED_FREE_ONLY_ACCOUNT": "1",
            "BHASINI_API_KEY": "test_bhasini_key",
            "BHASINI_FREE_CHAR_LIMIT": "5000",
            "BHASINI_ENDPOINT": "https://mcp.bhasini.com/v1/translate",
        }
        service = TranslationService(db_path=self.test_db, settings=settings, post=mock_post)
        res = service.translate("Welcome {user}", "te", {"user": "HydUser"})

        self.assertEqual(res["text"], "స్వాగతం HydUser")
        self.assertEqual(res["source"], "bhasini")
        self.assertEqual(res["language"], "te")
        self.assertTrue(res["human_review_required"])
        self.assertTrue(service.usage() > 0)
        self.assertEqual(captured["url"], "https://mcp.bhasini.com/v1/translate")
        self.assertEqual(captured["json"]["text"], "Welcome {user}")
        self.assertEqual(captured["json"]["target"], "te")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer test_bhasini_key")

        # Second call should hit SQLite cache without calling post
        captured.clear()
        res_cached = service.translate("Welcome {user}", "te", {"user": "AnotherUser"})
        self.assertEqual(res_cached["text"], "స్వాగతం AnotherUser")
        self.assertEqual(res_cached["source"], "cache")
        self.assertEqual(len(captured), 0)

    def test_mocked_bhasini_free_tier(self):
        class MockFreeResponse:
            status_code = 200
            def json(self):
                return {"translation": "नमस्ते {user}", "freeCharsLeftToday": 9950}

        def mock_post(url, json=None, **kwargs):
            return MockFreeResponse()

        settings = {
            "BHASINI_LIVE_ENABLED": "1",
            "BHASINI_DEDICATED_FREE_ONLY_ACCOUNT": "1",
            "BHASINI_API_KEY": "test_key",
            "BHASINI_FREE_CHAR_LIMIT": "5000",
            "BHASINI_ENDPOINT": "https://mcp.bhasini.com/v1/translate",
        }
        service = TranslationService(db_path=self.test_db, settings=settings, post=mock_post)
        res = service.translate("Hello {user}", "hi", {"user": "Amit"})
        self.assertEqual(res["text"], "नमस्ते Amit")
        self.assertEqual(res["source"], "bhasini")

    def test_provider_error_fallback(self):
        class MockErrorResponse:
            status_code = 500
            def json(self):
                return {"error": "Server error"}

        def mock_post(url, **kwargs):
            return MockErrorResponse()

        settings = {
            "BHASINI_LIVE_ENABLED": "1",
            "BHASINI_DEDICATED_FREE_ONLY_ACCOUNT": "1",
            "BHASINI_API_KEY": "test_key",
            "BHASINI_FREE_CHAR_LIMIT": "5000",
        }
        service = TranslationService(db_path=self.test_db, settings=settings, post=mock_post)
        res = service.translate("Some text {val}", "ur", {"val": "1"})
        self.assertEqual(res["source"], "provider_error")
        self.assertEqual(res["language"], "en")

    def test_unsafe_template_rejection(self):
        service = TranslationService(db_path=self.test_db)
        # Raw number in template without placeholder
        res = service.translate("Observation is 12.5 mbgl", "te")
        self.assertEqual(res["source"], "use_protected_template")
        self.assertEqual(res["language"], "en")


if __name__ == "__main__":
    unittest.main(verbosity=2)
