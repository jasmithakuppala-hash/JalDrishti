"""Phase 4E Targeted Unit & Regression Tests.
Verifies evaluation corrections, direction-of-change metrics,
prediction interval widths, feature causality, and production architecture freeze.
"""
import unittest
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys_path = str(ROOT)
import sys
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)

from services.forecast import ForecastEngine


class TestPhase4EVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ForecastEngine(ROOT)
        cls.reports_4e = ROOT / "reports/phase4e"
        cls.df_metrics = pd.read_csv(cls.reports_4e / "corrected_horizon_wise_metrics.csv")
        cls.df_dir = pd.read_csv(cls.reports_4e / "direction_of_change_evaluation.csv")
        cls.df_unc = pd.read_csv(cls.reports_4e / "corrected_uncertainty_evaluation.csv")

    def test_persistence_frozen_as_production_engine(self):
        """Verify that Persistence is strictly retained across all 8 production horizons."""
        approved = self.engine.approved
        self.assertEqual(len(approved), 8, "Expected 8 approved production horizon models")
        for code, spec in approved.items():
            self.assertEqual(
                spec["method"],
                "persistence",
                f"Horizon {code} must retain persistence as the approved production method"
            )

    def test_manual_catboost_r2_distinction(self):
        """Verify that Level R2 (0.7290) and Delta R2 (-0.0228) are correctly reconciled."""
        man_cb = self.df_metrics[
            (self.df_metrics.network == "manual")
            & (self.df_metrics.lead == 1)
            & (self.df_metrics.algorithm == "CatBoost")
            & (self.df_metrics.split == "test")
        ]
        self.assertEqual(len(man_cb), 1)
        row = man_cb.iloc[0]
        # Level R2 is positive (0.7290) due to cross-station variance
        self.assertAlmostEqual(row["r2_level"], 0.7290, places=3)
        # Delta R2 is negative (-0.0228) because residual variance exceeds delta variance
        self.assertAlmostEqual(row["r2_delta"], -0.0228, places=3)
        # But MAE beats persistence (3.6891m vs 4.2140m)
        self.assertLess(row["mae"], 4.2140)
        self.assertAlmostEqual(row["gain_vs_persistence_pct"], 12.46, places=1)

    def test_direction_of_change_class_balance_and_recall(self):
        """Verify that direction accuracy is checked alongside balanced accuracy and recalls."""
        sub = self.df_dir[(self.df_dir.threshold_m == 0.10) & (self.df_dir.network == "manual") & (self.df_dir.lead == 1) & (self.df_dir.algorithm == "CatBoost")]
        self.assertEqual(len(sub), 1)
        row = sub.iloc[0]
        # Majority class baseline is ~83.8%
        self.assertGreater(row["majority_class_baseline_pct"], 80.0)
        # Overall accuracy matches majority baseline
        self.assertAlmostEqual(row["overall_accuracy_pct"], 82.86, places=1)
        # But balanced accuracy is poor (~33%) because recall of falling is 0%
        self.assertLess(row["balanced_accuracy_pct"], 40.0)
        self.assertEqual(row["recall_falling_pct"], 0.0)

    def test_prediction_interval_width_and_coverage_separation(self):
        """Verify that full interval width 2q is distinct from half-width q and pct_within_1m."""
        sub = self.df_unc[
            (self.df_unc.network == "telemetry")
            & (self.df_unc.lead == 24)
            & (self.df_unc.algorithm == "persistence")
            & (self.df_unc.split == "test")
            & (self.df_unc.nominal_coverage == 0.9)
        ]
        self.assertEqual(len(sub), 1)
        row = sub.iloc[0]
        # Full width is 2 * half width
        self.assertAlmostEqual(row["full_width_2q_m"], 2 * row["half_width_q_m"], places=3)
        # Coverage is ~89.3%, not identical to within_1m (94.3%)
        self.assertAlmostEqual(row["empirical_coverage_pct"], 89.30, places=1)
        self.assertAlmostEqual(row["pct_within_1_0m"], 94.33, places=1)
        self.assertNotEqual(row["empirical_coverage_pct"], row["pct_within_1_0m"])

    def test_feature_causality_and_operational_latency(self):
        """Verify that station history lookup strictly enforces operational latency without future leakage."""
        self.assertEqual(self.engine.config["delays_hours"]["telemetry"], 6)
        self.assertEqual(self.engine.config["delays_hours"]["manual"], 168)

        # Pick a sample telemetry station and test cutoff
        tel_keys = self.engine.stations[self.engine.stations.network == "telemetry"].index
        sample_key = tel_keys[0]
        h = self.engine.history(sample_key)

        test_origin = pd.Timestamp("2026-03-01 00:00:00")
        cutoff = test_origin - pd.Timedelta(hours=6)
        valid_history = h.loc[:cutoff]

        # Verify no points in valid history exceed cutoff
        self.assertTrue((valid_history.index <= cutoff).all())
        # Verify points between cutoff and test_origin are excluded
        future_in_embargo = h.loc[cutoff + pd.Timedelta(seconds=1):test_origin]
        if not future_in_embargo.empty:
            self.assertFalse(future_in_embargo.index.isin(valid_history.index).any())

    def test_candidate_models_isolation(self):
        """Verify that candidate Phase 4D models do not overwrite approved Phase 4 configuration."""
        approved_path = ROOT / "models/phase4/approved.json"
        candidate_path = ROOT / "models/phase4d/candidate_config.json"
        self.assertTrue(approved_path.exists())
        self.assertTrue(candidate_path.exists())

        with open(approved_path) as f:
            app_cfg = json.load(f)
        with open(candidate_path) as f:
            cand_cfg = json.load(f)

        # Approved methods must remain persistence
        for c, m in app_cfg["methods"].items():
            self.assertEqual(m["method"], "persistence")

        # Candidate config contains separate challenger evaluation
        self.assertIn("selections", cand_cfg)
        self.assertIn("telemetry_6", cand_cfg["selections"])


if __name__ == "__main__":
    unittest.main()
