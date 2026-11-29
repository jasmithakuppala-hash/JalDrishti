"""
scripts/phase_b2/test_phase_b2.py
Unit tests for JalDrishti Phase B2: Advanced Accuracy Optimisation & Targeted Verification.
"""

import os
import unittest
import json
import subprocess
import numpy as np
import pandas as pd

from scripts.phase_b2.features_b2 import (
    THRESHOLDS,
    FEATURE_GROUPS_B2,
    ALL_PHASE_B2_FEATURES,
    compute_enriched_weather_b2,
)
from scripts.phase_b2.train_and_evaluate_b2 import get_lead_label

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

class TestPhaseB2(unittest.TestCase):
    
    def test_feature_groups_registered(self):
        """Verify that all core Phase B2 feature families are present."""
        expected = [
            "multiscale_momentum", "volatility_regimes", "station_normalized",
            "calendar_seasonality", "weather_climate", "freshness_missingness", "geography"
        ]
        for grp in expected:
            self.assertIn(grp, FEATURE_GROUPS_B2)
            self.assertGreater(len(FEATURE_GROUPS_B2[grp]), 0)

        self.assertIn("delta_prior3", ALL_PHASE_B2_FEATURES)
        self.assertIn("volatility_regime_ratio", ALL_PHASE_B2_FEATURES)
        self.assertIn("rolling_mad5", ALL_PHASE_B2_FEATURES)
        self.assertIn("station_cluster", ALL_PHASE_B2_FEATURES)

    def test_lead_label_mapping(self):
        """Ensure lead labels map correctly to human-readable strings."""
        self.assertEqual(get_lead_label("telemetry", 6), "6h")
        self.assertEqual(get_lead_label("telemetry", 24), "24h")
        self.assertEqual(get_lead_label("telemetry", 168), "7d")
        self.assertEqual(get_lead_label("telemetry", 360), "15d")
        self.assertEqual(get_lead_label("telemetry", 720), "30d")
        self.assertEqual(get_lead_label("telemetry", 1440), "60d")
        self.assertEqual(get_lead_label("telemetry", 2160), "90d")
        self.assertEqual(get_lead_label("manual", 1), "1m")
        self.assertEqual(get_lead_label("manual", 2), "2m")
        self.assertEqual(get_lead_label("manual", 3), "3m")

    def test_hierarchical_probability_reconstruction_math(self):
        """Verify mathematical integrity of hierarchical 2-stage probability reconstruction."""
        # Stage 1: P(stable) = 0.6, P(changing) = 0.4
        p_stg1 = np.array([[0.6, 0.4]])
        # Stage 2: P(decreasing | changing) = 0.3, P(increasing | changing) = 0.7
        p_stg2 = np.array([[0.3, 0.7]])

        p_stable = p_stg1[:, 0]
        p_changing = p_stg1[:, 1]
        p_dec = p_changing * p_stg2[:, 0]
        p_inc = p_changing * p_stg2[:, 1]

        prob_hier = np.column_stack([p_dec, p_stable, p_inc])
        np.testing.assert_allclose(prob_hier.sum(axis=1), 1.0, rtol=1e-5)
        self.assertAlmostEqual(prob_hier[0, 0], 0.12)  # 0.4 * 0.3
        self.assertAlmostEqual(prob_hier[0, 1], 0.60)
        self.assertAlmostEqual(prob_hier[0, 2], 0.28)  # 0.4 * 0.7

    def test_production_approved_models_strictly_preserved(self):
        """Verify that models/phase4/approved.json is unmodified and persistence based."""
        approved_path = os.path.join(ROOT_DIR, "models", "phase4", "approved.json")
        self.assertTrue(os.path.exists(approved_path))
        with open(approved_path, "r") as fp:
            data = json.load(fp)
        methods = data.get("methods", {})
        self.assertGreater(len(methods), 0)
        for name, entry in methods.items():
            self.assertEqual(entry.get("method"), "persistence", f"Method for {name} must be persistence")

    def test_phase_b2_artifacts_exist(self):
        """Verify that Phase B2 reports and diagnostic plots exist."""
        rep = os.path.join(ROOT_DIR, "reports", "phase_b2")
        self.assertTrue(os.path.exists(os.path.join(rep, "classification_metrics.csv")))
        self.assertTrue(os.path.exists(os.path.join(rep, "regression_metrics.csv")))
        self.assertTrue(os.path.exists(os.path.join(rep, "confidence_coverage.csv")))
        self.assertTrue(os.path.exists(os.path.join(rep, "ensemble_comparison.csv")))
        self.assertTrue(os.path.exists(os.path.join(rep, "station_wise_evaluation.csv")))
        self.assertTrue(os.path.exists(os.path.join(rep, "plots", "ensemble_balanced_accuracy_horizons.png")))
        self.assertTrue(os.path.exists(os.path.join(rep, "plots", "confidence_abstention_tradeoff.png")))
        self.assertTrue(os.path.exists(os.path.join(rep, "plots", "reliability_diagrams_24h.png")))

    def test_independent_verification_audit_passes(self):
        """Verify that scripts/phase_b2/verify_phase_b2.py runs and exits 0."""
        verify_script = os.path.join(ROOT_DIR, "scripts", "phase_b2", "verify_phase_b2.py")
        res = subprocess.run([os.path.join(ROOT_DIR, ".venv", "Scripts", "python.exe"), verify_script], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"verify_phase_b2.py failed: {res.stderr}\n{res.stdout}")

if __name__ == "__main__":
    unittest.main()
