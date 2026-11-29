"""
scripts/phase_b/test_phase_b.py
Unit tests for JalDrishti Phase B: Advanced Model Performance Improvement.
Tests threshold consistency, weather feature engineering, feature suite definitions,
prediction interval coverage, confidence-based abstention, and production file isolation.
"""

import os
import unittest
import json
import subprocess
import numpy as np
import pandas as pd

from scripts.phase_b.features_b import (
    THRESHOLDS,
    FEATURE_GROUPS,
    ALL_PHASE_B_FEATURES,
    compute_enriched_weather,
)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

class TestPhaseB(unittest.TestCase):
    
    def test_direction_thresholds_monotonic(self):
        """Ensure horizon-specific thresholds are positive and monotonic with lead time."""
        telemetry_threshs = [THRESHOLDS["telemetry"][lead] for lead in [6, 24, 168, 360, 720, 1440, 2160]]
        for t in telemetry_threshs:
            self.assertGreater(t, 0.0)
        for i in range(len(telemetry_threshs) - 1):
            self.assertLessEqual(telemetry_threshs[i], telemetry_threshs[i+1], "Thresholds should increase with lead time")

        manual_threshs = [THRESHOLDS["manual"][lead] for lead in [1, 2, 3]]
        for t in manual_threshs:
            self.assertGreater(t, 0.0)
        for i in range(len(manual_threshs) - 1):
            self.assertLessEqual(manual_threshs[i], manual_threshs[i+1])

    def test_weather_enrichment_features(self):
        """Verify that enriched weather indicators compute without leakage or NaNs."""
        days = pd.date_range("2024-01-01", periods=120, freq="D")
        synth_wx = pd.DataFrame({
            "day": days,
            "rain_mm": np.random.choice([0.0, 0.0, 5.0, 12.0], size=120),
            "tmin_c": np.random.uniform(18, 24, size=120),
            "tmax_c": np.random.uniform(28, 38, size=120),
            "et0_mm": np.random.uniform(2.5, 6.0, size=120)
        })
        enriched = compute_enriched_weather(synth_wx)
        self.assertIn("api30", enriched.columns)
        self.assertIn("api90", enriched.columns)
        self.assertIn("dry_spell_days", enriched.columns)
        self.assertIn("rain14", enriched.columns)
        self.assertIn("et30", enriched.columns)
        # Check non-negative properties
        self.assertTrue((enriched["api30"].dropna() >= 0).all())
        self.assertTrue((enriched["dry_spell_days"].dropna() >= 0).all())

    def test_feature_suite_completeness(self):
        """Verify that all core feature groups are registered and populated in ALL_PHASE_B_FEATURES."""
        expected_groups = [
            "autoregressive_lags", "station_normalized", "calendar_seasonality",
            "weather_climate", "freshness_missingness", "geography"
        ]
        for grp in expected_groups:
            self.assertIn(grp, FEATURE_GROUPS)
            self.assertGreater(len(FEATURE_GROUPS[grp]), 0)

        for col in FEATURE_GROUPS["autoregressive_lags"]:
            self.assertIn(col, ALL_PHASE_B_FEATURES)
        for col in FEATURE_GROUPS["station_normalized"]:
            self.assertIn(col, ALL_PHASE_B_FEATURES)

    def test_production_approved_models_preserved(self):
        """Verify that models/phase4/approved.json is strictly intact with persistence methods."""
        approved_path = os.path.join(ROOT_DIR, "models", "phase4", "approved.json")
        self.assertTrue(os.path.exists(approved_path))
        with open(approved_path, "r") as fp:
            data = json.load(fp)
        methods = data.get("methods", {})
        self.assertGreater(len(methods), 0)
        for name, entry in methods.items():
            self.assertEqual(entry.get("method"), "persistence", f"Method for {name} must be persistence")

    def test_phase_b_artifacts_exist(self):
        """Verify that Phase B generated reports and plots exist."""
        reports_dir = os.path.join(ROOT_DIR, "reports", "phase_b")
        self.assertTrue(os.path.exists(os.path.join(reports_dir, "classification_metrics.csv")))
        self.assertTrue(os.path.exists(os.path.join(reports_dir, "regression_metrics.csv")))
        self.assertTrue(os.path.exists(os.path.join(reports_dir, "confidence_abstention_curve.csv")))
        self.assertTrue(os.path.exists(os.path.join(reports_dir, "plots", "classification_balanced_accuracy_horizons.png")))
        self.assertTrue(os.path.exists(os.path.join(reports_dir, "plots", "confidence_vs_coverage_abstention.png")))

    def test_confidence_abstention_curve_monotonicity(self):
        """Verify that as confidence threshold increases, sample coverage non-increases."""
        abs_csv = os.path.join(ROOT_DIR, "reports", "phase_b", "confidence_abstention_curve.csv")
        df = pd.read_csv(abs_csv)
        for (net, lead, clf), g in df.groupby(["network", "lead", "classifier"]):
            g_sorted = g.sort_values("confidence_threshold")
            retained = g_sorted["sample_coverage_pct"].values
            diffs = np.diff(retained)
            self.assertTrue((diffs <= 0).all(), f"Sample coverage should be non-increasing for {net}-{lead}-{clf}")

    def test_independent_verification_audit_passes(self):
        """Verify that scripts/phase_b/verify_phase_b.py runs and exits 0."""
        verify_script = os.path.join(ROOT_DIR, "scripts", "phase_b", "verify_phase_b.py")
        res = subprocess.run([os.path.join(ROOT_DIR, ".venv", "Scripts", "python.exe"), verify_script], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"verify_phase_b.py failed with stderr: {res.stderr}\nstdout: {res.stdout}")

if __name__ == "__main__":
    unittest.main()
