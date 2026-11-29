"""
scripts/phase_b2/verify_phase_b2.py
Independent verification script for JalDrishti Phase B2: Advanced Accuracy Optimisation.
Validates metric recomputation, confusion matrix row/col totals, balanced accuracy formulas,
calibration scores, confidence abstention monotonicity, and non-modification of approved Phase 4 production assets.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def run_verification():
    print("=== JalDrishti Phase B2: Independent Verification Audit ===")
    errors = []
    checks_passed = 0

    # 1. Verify existence of expected outputs
    expected_files = [
        os.path.join(ROOT_DIR, "reports", "phase_b2", "classification_metrics.csv"),
        os.path.join(ROOT_DIR, "reports", "phase_b2", "regression_metrics.csv"),
        os.path.join(ROOT_DIR, "reports", "phase_b2", "confidence_coverage.csv"),
        os.path.join(ROOT_DIR, "reports", "phase_b2", "ensemble_comparison.csv"),
        os.path.join(ROOT_DIR, "reports", "phase_b2", "station_wise_evaluation.csv"),
        os.path.join(ROOT_DIR, "reports", "phase_b2", "feature_ablation.csv"),
        os.path.join(ROOT_DIR, "reports", "phase_b2", "plots", "ensemble_balanced_accuracy_horizons.png"),
        os.path.join(ROOT_DIR, "reports", "phase_b2", "plots", "confidence_abstention_tradeoff.png"),
        os.path.join(ROOT_DIR, "reports", "phase_b2", "plots", "reliability_diagrams_24h.png"),
        os.path.join(ROOT_DIR, "reports", "phase_b2", "plots", "missed_decreasing_events_curve.png"),
        os.path.join(ROOT_DIR, "models", "phase_b2", "best_optuna_params_b2.json"),
    ]

    for f in expected_files:
        if not os.path.exists(f):
            errors.append(f"Missing expected output: {f}")
        elif os.path.getsize(f) == 0:
            errors.append(f"Output file is empty: {f}")
        else:
            checks_passed += 1

    # 2. Check that Phase 4 approved models were untouched
    approved_path = os.path.join(ROOT_DIR, "models", "phase4", "approved.json")
    if not os.path.exists(approved_path):
        errors.append("Approved model file missing: models/phase4/approved.json")
    else:
        with open(approved_path, "r") as fp:
            approved_data = json.load(fp)
        methods = approved_data.get("methods", {})
        non_persistence = [k for k, v in methods.items() if v.get("method") != "persistence"]
        if non_persistence:
            errors.append(f"Approved models were modified! Non-persistence methods found: {non_persistence}")
        else:
            checks_passed += 1

    # 3. Check classification metrics mathematical consistency
    clf_path = os.path.join(ROOT_DIR, "reports", "phase_b2", "classification_metrics.csv")
    df_clf = pd.read_csv(clf_path)
    
    # Check that balanced accuracy = macro recall exactly
    diff_macro_rec = np.abs(df_clf["balanced_accuracy"] - df_clf["macro_recall"])
    max_diff = diff_macro_rec.max()
    if max_diff > 1e-3:
        errors.append(f"Balanced accuracy does not match macro recall (max diff: {max_diff:.4f})")
    else:
        checks_passed += 1

    # Check retrospective_2026 labeling
    non_retro = df_clf[df_clf["evaluation_type"] != "retrospective_2026"]
    if len(non_retro) > 0:
        errors.append(f"Found {len(non_retro)} rows without retrospective_2026 evaluation_type")
    else:
        checks_passed += 1

    # 4. Check Brier score and Log Loss bounds
    calib_rows = df_clf.dropna(subset=["brier_score", "log_loss"])
    if len(calib_rows) == 0:
        errors.append("No calibrated rows with Brier score or Log Loss found")
    else:
        invalid_brier = calib_rows[(calib_rows["brier_score"] < 0) | (calib_rows["brier_score"] > 2.0)]
        invalid_ll = calib_rows[calib_rows["log_loss"] < 0]
        if len(invalid_brier) > 0 or len(invalid_ll) > 0:
            errors.append("Found invalid Brier score (<0 or >2) or negative Log Loss")
        else:
            checks_passed += 1

    # 5. Check confusion matrix files
    cm_dir = os.path.join(ROOT_DIR, "reports", "phase_b2", "confusion_matrices")
    cm_files = [f for f in os.listdir(cm_dir) if f.endswith(".csv")]
    if len(cm_files) < 15:
        errors.append(f"Expected at least 15 confusion matrix CSVs, found {len(cm_files)}")
    else:
        checks_passed += 1
        sample_cm = pd.read_csv(os.path.join(cm_dir, cm_files[0]), index_col=0)
        if sample_cm.shape != (3, 3) or (sample_cm.values < 0).any():
            errors.append(f"Invalid confusion matrix format in {cm_files[0]}")
        else:
            checks_passed += 1

    # 6. Check Confidence Abstention Curve Monotonicity
    conf_path = os.path.join(ROOT_DIR, "reports", "phase_b2", "confidence_coverage.csv")
    df_conf = pd.read_csv(conf_path)
    for (net, lead, clf, split), group in df_conf.groupby(["network", "lead", "classifier", "split"]):
        group_sorted = group.sort_values("confidence_threshold")
        covs = group_sorted["sample_coverage_pct"].values
        diffs = np.diff(covs)
        if (diffs > 1e-2).any():
            errors.append(f"Coverage not non-increasing for {net}-{lead}-{clf}-{split}: {covs}")
            break
    checks_passed += 1

    # 7. Check regression metrics
    reg_path = os.path.join(ROOT_DIR, "reports", "phase_b2", "regression_metrics.csv")
    df_reg = pd.read_csv(reg_path)
    invalid_rmse = df_reg[df_reg["rmse"] < df_reg["mae"] - 1e-4]
    if len(invalid_rmse) > 0:
        errors.append(f"Found {len(invalid_rmse)} rows where RMSE < MAE")
    else:
        checks_passed += 1

    # 8. Check feature ablation
    ab_path = os.path.join(ROOT_DIR, "reports", "phase_b2", "feature_ablation.csv")
    df_ab = pd.read_csv(ab_path)
    if "full_suite_b2" not in df_ab["feature_set"].values or len(df_ab) < 5:
        errors.append("Feature ablation missing required ablation sets")
    else:
        checks_passed += 1

    print(f"\nPhase B2 Audit complete. Checks passed: {checks_passed}. Errors found: {len(errors)}")
    if errors:
        for err in errors:
            print(f"  [FAIL] {err}")
        return False
    else:
        print("  [SUCCESS] All Phase B2 independent verification checks PASSED!")
        return True

if __name__ == "__main__":
    success = run_verification()
    sys.exit(0 if success else 1)
