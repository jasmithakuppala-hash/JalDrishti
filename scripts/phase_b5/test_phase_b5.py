"""
scripts/phase_b5/test_phase_b5.py
Unit Test Suite for Phase B5: Fundamental Predictive Performance Breakthrough.
"""

import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


class TestPhaseB5(unittest.TestCase):

    def setUp(self):
        self.reports_dir = ROOT / "reports/phase_b5"
        self.models_dir = ROOT / "models/phase_b5"

    def test_feature_list_completeness(self):
        from scripts.phase_b5.features_b5 import ALL_PHASE_B5_FEATURES, FEATURE_GROUPS_B5
        self.assertGreater(len(ALL_PHASE_B5_FEATURES), 75)
        self.assertIn("spatial_nbr_mean_delta24", ALL_PHASE_B5_FEATURES)
        self.assertIn("spatial_nbr_concordance", ALL_PHASE_B5_FEATURES)
        self.assertIn("regional_drawdown_intensity", ALL_PHASE_B5_FEATURES)
        self.assertIn("trend_3d", ALL_PHASE_B5_FEATURES)
        self.assertIn("trend_7d", ALL_PHASE_B5_FEATURES)
        self.assertIn("trend_14d", ALL_PHASE_B5_FEATURES)
        self.assertIn("trend_30d", ALL_PHASE_B5_FEATURES)

    def test_station_relationship_graph_valid(self):
        g_file = self.reports_dir / "station_relationship_graph.json"
        self.assertTrue(g_file.exists())
        with open(g_file, "r") as f:
            graph = json.load(f)
        self.assertGreater(len(graph), 500)
        sample_key = list(graph.keys())[0]
        self.assertIn("neighbors", graph[sample_key])
        nbrs = graph[sample_key]["neighbors"]
        if nbrs:
            weights = [n["weight"] for n in nbrs]
            self.assertAlmostEqual(sum(weights), 1.0, places=2)

    def test_transfer_learning_results_exist(self):
        tl_file = self.reports_dir / "transfer_learning_comparison.csv"
        self.assertTrue(tl_file.exists())
        df = pd.read_csv(tl_file)
        self.assertGreaterEqual(len(df), 3)
        self.assertTrue((df["temporal_accuracy"] >= 68.0).all())

    def test_classification_metrics_trace_equality(self):
        cls_file = self.reports_dir / "classification_metrics.csv"
        self.assertTrue(cls_file.exists())
        df = pd.read_csv(cls_file)
        self.assertGreater(len(df), 50)
        for _, row in df.head(20).iterrows():
            trace = row["cm_00"] + row["cm_11"] + row["cm_22"]
            expected = round(float(trace / max(1, row["n"]) * 100), 2)
            self.assertAlmostEqual(row["accuracy"], expected, delta=0.05)

    def test_mixture_of_experts_predict_proba(self):
        from scripts.phase_b5.train_and_evaluate_b5 import HydrologicalMixtureOfExperts
        moe = HydrologicalMixtureOfExperts(random_state=17)
        X_dummy = pd.DataFrame({
            "feat1": np.random.randn(100),
            "feat2": np.random.randn(100),
            "rolling_mad5": np.random.uniform(0.01, 0.5, 100)
        })
        y_dummy = np.random.choice([0, 1, 2], size=100)
        moe.fit(X_dummy, y_dummy, X_dummy, y_dummy)
        probs = moe.predict_proba(X_dummy)
        self.assertEqual(probs.shape, (100, 3))
        sums = np.sum(probs, axis=1)
        np.testing.assert_allclose(sums, 1.0, atol=1e-4)

    def test_production_approved_json_untouched(self):
        app_file = ROOT / "models/phase4/approved.json"
        self.assertTrue(app_file.exists())
        with open(app_file, "r") as f:
            data = json.load(f)
        methods = data.get("methods", {})
        self.assertGreater(len(methods), 0)
        for _, h_val in methods.items():
            self.assertEqual(h_val.get("method"), "persistence")


if __name__ == "__main__":
    unittest.main()
