"""Phase 5 geospatial intelligence, spatial validation, sensor placement, and translation test suite."""
import json
import sqlite3
import sys
import unittest
from contextlib import closing
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from services.gis import GISService, ROOT
from services.translation import TranslationService, DEFAULT_ENDPOINT, TERMS, FLAG_MAP


class TestTranslationProviderCorrection(unittest.TestCase):
    """Verify correction of Bhasini translation service to https://bhasini.com/api/."""

    def setUp(self):
        self.test_db = ROOT / ".runtime/test_translation_p5.sqlite"
        if self.test_db.exists():
            self.test_db.unlink()

    def tearDown(self):
        if self.test_db.exists():
            self.test_db.unlink()

    def test_default_endpoint_and_request_format(self):
        captured = {}

        class MockResponse:
            status_code = 200

            def json(self):
                return {
                    "translation": "భూగర్భ జలమట్టం {val}",
                    "source": "en",
                    "target": "te",
                    "characters": 24,
                    "freeCharsLeftToday": 9976,
                }

        def mock_post(url, json=None, headers=None, **kwargs):
            captured["url"] = url
            captured["json"] = json
            captured["headers"] = headers
            return MockResponse()

        settings = {
            "BHASINI_LIVE_ENABLED": "1",
            "BHASINI_DEDICATED_FREE_ONLY_ACCOUNT": "1",
            "BHASINI_API_KEY": "user_api_key_test",
            "BHASINI_FREE_CHAR_LIMIT": "5000",
        }
        service = TranslationService(db_path=self.test_db, settings=settings, post=mock_post)

        self.assertEqual(service.endpoint, "https://mcp.bhasini.com/v1/translate")
        res = service.translate("Groundwater level {val}", "te", {"val": "5"})

        self.assertEqual(res["text"], "భూగర్భ జలమట్టం 5")
        self.assertEqual(res["source"], "bhasini")
        self.assertEqual(captured["url"], "https://mcp.bhasini.com/v1/translate")
        self.assertEqual(captured["json"]["text"], "Groundwater level {val}")
        self.assertEqual(captured["json"]["target"], "te")
        self.assertEqual(captured["json"]["source"], "en")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer user_api_key_test")

    def test_human_review_required_marked(self):
        """Ensure all non-English translations are flagged as requiring human review."""
        service = TranslationService(db_path=self.test_db)

        # English text: no human review required
        res_en = service.translate("Groundwater level", "en")
        self.assertFalse(res_en["human_review_required"])

        # Dictionary translation: MUST require human review (no false 100% accuracy claims)
        res_te = service.translate("Groundwater level", "te")
        self.assertTrue(res_te["human_review_required"])
        self.assertEqual(res_te["source"], "dictionary")

        res_hi = service.translate("Sensor reference unresolved", "hi")
        self.assertTrue(res_hi["human_review_required"])
        self.assertEqual(res_hi["source"], "dictionary")


class TestGISIntelligence(unittest.TestCase):
    """Test GIS service layers, station properties, and coverage analysis."""

    @classmethod
    def setUpClass(cls):
        cls.gis = GISService()

    def test_stations_geojson_layers(self):
        all_geo = self.gis.get_stations_geojson()
        features = all_geo["features"]
        self.assertEqual(len(features), 97)
        self.assertEqual(all_geo["metadata"]["telemetry_count"], 65)
        self.assertEqual(all_geo["metadata"]["manual_count"], 32)

        # Separate network filters
        tel_geo = self.gis.get_stations_geojson("telemetry")
        man_geo = self.gis.get_stations_geojson("manual")
        self.assertEqual(len(tel_geo["features"]), 65)
        self.assertEqual(len(man_geo["features"]), 32)

        for feat in features:
            props = feat["properties"]
            geom = feat["geometry"]
            self.assertEqual(geom["type"], "Point")
            lon, lat = geom["coordinates"]
            self.assertTrue(17.2 <= lat <= 17.6, f"Lat out of bounds: {lat}")
            self.assertTrue(78.2 <= lon <= 78.7, f"Lon out of bounds: {lon}")

            # Measurement reference separation
            if props["network"] == "manual":
                self.assertEqual(props["measurement_reference"], "below ground level")
                self.assertIn("insufficient_spatial_validation", props["verification_limitations"])
            else:
                self.assertEqual(props["measurement_reference"], "signed telemetry; vertical reference unresolved")
                self.assertIn("sensor_reference_unresolved", props["verification_limitations"])

            # Latest observation and freshness
            obs = props["latest_observation"]
            self.assertIn("freshness_status", obs)
            self.assertIn(obs["freshness_status"], ["fresh", "stale", "dormant", "no_data"])
            self.assertGreaterEqual(obs["record_count"], 0)
            if obs["record_count"] == 0:
                self.assertEqual(obs["freshness_status"], "no_data")
            else:
                self.assertIsNotNone(obs["timestamp"])

    def test_coverage_gap_analysis(self):
        res = self.gis.analyze_coverage_gaps()
        summary = res["summary"]
        features = res["geojson"]["features"]

        self.assertEqual(summary["total_wards"], 145)
        self.assertEqual(len(features), 145)
        self.assertEqual(summary["wards_unmonitored"], 92)
        self.assertEqual(summary["urban_rain_gauges_inside_ghmc"], 0)
        self.assertEqual(summary["wards_with_both"], 19)

        for feat in features:
            props = feat["properties"]
            self.assertIn("ward_name", props)
            self.assertIn("coverage_type", props)
            self.assertIn("proximity_class", props)
            self.assertIn("distance_to_nearest_telemetry_km", props)
            self.assertIn("distance_to_nearest_manual_km", props)
            self.assertIn("distance_to_nearest_rain_gauge_km", props)


class TestVirtualMonitoringSpatialValidation(unittest.TestCase):
    """Test spatial estimation evaluation on historical cross-sections."""

    @classmethod
    def setUpClass(cls):
        cls.gis = GISService()
        cls.spatial_results = cls.gis.evaluate_spatial_interpolation()

    def test_spatial_cross_validation_metrics(self):
        man = self.spatial_results["manual_depth_mbgl"]
        tel = self.spatial_results["telemetry_signed_level_m"]

        # IDW and NN errors
        self.assertGreater(man["inverse_distance_weighting"]["mae_m"], 5.0)
        self.assertGreater(man["nearest_neighbor"]["mae_m"], 8.0)
        self.assertGreater(tel["inverse_distance_weighting"]["mae_m"], 4.0)

        # Scientific verdict must reject continuous interpolation
        verdict = self.spatial_results["scientific_verdict"]
        self.assertFalse(verdict["interpolation_approved"])
        self.assertGreater(len(verdict["reasons"]), 2)
        self.assertIn("continuous spatial raster surfaces must not be published", verdict["operational_directive"].lower())


class TestSensorPlacementRecommendationEngine(unittest.TestCase):
    """Test multi-criteria sensor placement recommendation engine and experiment."""

    @classmethod
    def setUpClass(cls):
        cls.gis = GISService()

    def test_sensor_recommendations(self):
        recs = self.gis.recommend_sensor_placements()
        features = recs["features"]
        self.assertGreaterEqual(len(features), 10)

        types = {f["properties"]["sensor_type"] for f in features}
        self.assertIn("telemetry_groundwater_piezometer", types)
        self.assertIn("manual_calibration_sounder", types)
        self.assertIn("urban_automated_rain_gauge", types)

        for feat in features:
            props = feat["properties"]
            self.assertIn("recommendation_id", props)
            self.assertIn("priority", props)
            self.assertIn("rationale", props)
            self.assertIn("candidate_monitoring_area", props["verification_status"])

    def test_removal_restoration_experiment(self):
        exp = self.gis.run_removal_restoration_experiment()
        phases = exp["phases"]

        baseline = phases["1_baseline_network"]
        degraded = phases["2_degraded_network_removed_8_held_stations"]
        restored = phases["3_restored_network"]
        augmented = phases["4_augmented_network_with_candidate_sites"]

        # Degrading increases mean distance and blindspots
        self.assertGreaterEqual(degraded["mean_distance_km"], baseline["mean_distance_km"])
        self.assertGreaterEqual(degraded["blindspot_wards_gt_3km"], baseline["blindspot_wards_gt_3km"])

        # Restoring recovers baseline
        self.assertEqual(restored["mean_distance_km"], baseline["mean_distance_km"])

        # Augmenting improves coverage over baseline
        self.assertLess(augmented["mean_distance_km"], baseline["mean_distance_km"])
        self.assertLessEqual(augmented["blindspot_wards_gt_3km"], baseline["blindspot_wards_gt_3km"])


class TestAquiferIntelligenceAndVulnerability(unittest.TestCase):
    """Test CGWB aquifer intelligence and explainable vulnerability matrix."""

    @classmethod
    def setUpClass(cls):
        cls.gis = GISService()

    def test_aquifer_intelligence(self):
        ai = self.gis.get_aquifer_intelligence()
        reports = ai["source_reports"]
        self.assertEqual(len(reports), 4)

        for rep in reports:
            self.assertIn(".pdf#page=", rep["citation"])
            self.assertIn("primary_lithology", rep["key_findings"])

        self.assertIn("scientific_disclaimer", ai)

    def test_vulnerability_indicators(self):
        vuln = self.gis.get_vulnerability_indicators()
        self.assertEqual(vuln["total_wards_evaluated"], 145)

        for row in vuln["indicators"]:
            self.assertIn("ward_id", row)
            self.assertIn("confirmed_evidence", row)
            self.assertIn("modeled_estimates", row)
            self.assertIn("unavailable_evidence", row)

            # Rejection of continuous spatial interpolation
            self.assertIsNone(row["modeled_estimates"]["spatial_interpolation_estimate"])
            self.assertFalse(row["unavailable_evidence"]["local_rain_gauge_inside_ward"])


class TestExportDeliverables(unittest.TestCase):
    """Test deliverable export generation."""

    def test_export_execution(self):
        gis = GISService()
        res = gis.export_deliverables()
        out_dir = Path(res["output_directory"])

        for fname in res["files_exported"]:
            fpath = out_dir / fname
            self.assertTrue(fpath.exists(), f"File {fname} does not exist")
            self.assertGreater(fpath.stat().st_size, 100, f"File {fname} is suspiciously small")


if __name__ == "__main__":
    unittest.main(verbosity=2)
