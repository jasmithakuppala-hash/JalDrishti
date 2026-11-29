"""
scripts/phase_b3/test_phase_b3.py
Unit tests for JalDrishti Phase B3: Accuracy and Early Warning Reliability Optimisation.
"""

import os
import unittest
import json
import subprocess
import numpy as np
import pandas as pd

from scripts.phase_b3.train_and_evaluate_b3 import (
    get_cost_sensitive_classifier,
    compute_metrics_strictly,
    get_lead_label,
)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

class TestPhaseB3(unittest.TestCase):
    
    def test_cost_sensitive_classifier_pipeline(self):
        """Verify cost-sensitive classifiers instantiate with expected asymmetric weighting."""
        clf = get_cost_sensitive_classifier("HistGradientBoostingClassifier_CostSensitive", cost_weight=3.0)
        hgb = clf.named_steps["histgradientboostingclassifier"]
        self.assertEqual(hgb.class_weight, {0: 3.0, 1: 1.0, 2: 3.0})

        lgbm = get_cost_sensitive_classifier("LGBMClassifier_CostSensitive", cost_weight=2.5)
        core_lgbm = lgbm.named_steps["lgbmclassifier"]
        self.assertEqual(core_lgbm.class_weight, {0: 2.5, 1: 1.0, 2: 2.5})

    def test_metric_recomputation_mathematics(self):
        """Verify that strictly computed metrics match confusion matrix counts."""
        y_true = np.array([0, 0, 1, 1, 1, 2, 2, 2])
        y_pred = np.array([0, 1, 1, 1, 2, 2, 2, 0])
        res = compute_metrics_strictly(y_true, y_pred)

        # Total n = 8, correct = (0,0) [1] + (1,1) [2] + (2,2) [2] = 5 / 8 = 62.5%
        self.assertEqual(res["n"], 8)
        self.assertAlmostEqual(res["accuracy"], 62.50)
        self.assertAlmostEqual(res["recall_decreasing"], 50.0)
        self.assertAlmostEqual(res["recall_stable"], 66.67, places=1)
        self.assertAlmostEqual(res["recall_increasing"], 66.67, places=1)

    def test_missed_event_bounds_integrity(self):
        """Verify that missed event counts never exceed total events across audit tables."""
        cg_path = os.path.join(ROOT_DIR, "reports", "phase_b3", "confidence_gating_audit.csv")
        df_cg = pd.read_csv(cg_path)
        self.assertTrue((df_cg["missed_decreasing_events_count"] <= df_cg["total_actual_decreasing_events"]).all())
        self.assertTrue((df_cg["missed_significant_events_count"] <= df_cg["total_actual_significant_events"]).all())
        self.assertTrue((df_cg["missed_decreasing_events_pct"] >= 0.0).all())
        self.assertTrue((df_cg["missed_decreasing_events_pct"] <= 100.0).all())

    def test_persistence_regression_empirically_computed(self):
        """Verify that Persistence coverage values in regression_metrics.csv are empirical and not hardcoded."""
        reg_path = os.path.join(ROOT_DIR, "reports", "phase_b3", "regression_metrics.csv")
        df_reg = pd.read_csv(reg_path)
        pers = df_reg[df_reg["model"] == "persistence"]
        cov80 = pers["coverage_80"].values
        cov90 = pers["coverage_90"].values
        # Should not be identical 80.0 and 90.0 everywhere
        self.assertGreater(len(np.unique(cov80)), 1)
        self.assertGreater(len(np.unique(cov90)), 1)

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

    def test_independent_verification_audit_passes(self):
        """Verify that scripts/phase_b3/verify_phase_b3.py runs and exits 0."""
        verify_script = os.path.join(ROOT_DIR, "scripts", "phase_b3", "verify_phase_b3.py")
        res = subprocess.run([os.path.join(ROOT_DIR, ".venv", "Scripts", "python.exe"), verify_script], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"verify_phase_b3.py failed: {res.stderr}\n{res.stdout}")

if __name__ == "__main__":
    unittest.main()
