"""
scripts/phase_b4/test_phase_b4.py
Unit Test Suite for Phase B4: Model Performance Maximisation.
"""

import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


class TestPhaseB4(unittest.TestCase):

    def setUp(self):
        self.reports_dir = ROOT / "reports/phase_b4"
        self.models_dir = ROOT / "models/phase_b4"

    def test_feature_list_completeness(self):
        from scripts.phase_b4.features_b4 import ALL_PHASE_B4_FEATURES, FEATURE_GROUPS_B4
        self.assertGreater(len(ALL_PHASE_B4_FEATURES), 60)
        self.assertIn("hour_sin", ALL_PHASE_B4_FEATURES)
        self.assertIn("hour_cos", ALL_PHASE_B4_FEATURES)
        self.assertIn("same_hour_day_delta", ALL_PHASE_B4_FEATURES)
        self.assertIn("stuck_streak", ALL_PHASE_B4_FEATURES)
        self.assertIn("station_quantile_position", ALL_PHASE_B4_FEATURES)
        self.assertIn("robust_z_mad", ALL_PHASE_B4_FEATURES)

    def test_stuck_streaks_computation(self):
        from scripts.phase_b4.features_b4 import compute_stuck_streaks
        arr = np.array([5.0, 5.0, 5.0, 5.2, 5.2, 5.1])
        streaks = compute_stuck_streaks(arr)
        expected = np.array([0.0, 1.0, 2.0, 0.0, 1.0, 0.0])
        np.testing.assert_array_equal(streaks, expected)

    def test_station_profiles_validity(self):
        prof_file = self.reports_dir / "station_profiles.json"
        self.assertTrue(prof_file.exists())
        with open(prof_file, "r") as f:
            profs = json.load(f)
        self.assertGreater(len(profs), 100)
        sample_key = list(profs.keys())[0]
        self.assertIn("p05", profs[sample_key])
        self.assertIn("p95", profs[sample_key])
        self.assertIn("range", profs[sample_key])
        self.assertGreater(profs[sample_key]["range"], 0.0)

    def test_ablation_results_exist(self):
        abl_file = self.reports_dir / "feature_ablation_results.csv"
        self.assertTrue(abl_file.exists())
        df = pd.read_csv(abl_file)
        self.assertEqual(len(df), 5)
        self.assertTrue((df["temporal_accuracy"] >= 65.0).all())

    def test_classification_metrics_trace_equality(self):
        cls_file = self.reports_dir / "classification_metrics.csv"
        self.assertTrue(cls_file.exists())
        df = pd.read_csv(cls_file)
        self.assertGreater(len(df), 50)
        # Check first 20 rows
        for _, row in df.head(20).iterrows():
            trace = row["cm_00"] + row["cm_11"] + row["cm_22"]
            expected = round(float(trace / max(1, row["n"]) * 100), 2)
            self.assertAlmostEqual(row["accuracy"], expected, delta=0.05)

    def test_production_approved_json_untouched(self):
        app_file = ROOT / "models/phase4/approved.json"
        self.assertTrue(app_file.exists())
        with open(app_file, "r") as f:
            data = json.load(f)
        methods = data.get("methods", {})
        self.assertTrue(len(methods) > 0)
        for h_key, h_val in methods.items():
            self.assertEqual(h_val.get("method"), "persistence")


if __name__ == "__main__":
    unittest.main()
