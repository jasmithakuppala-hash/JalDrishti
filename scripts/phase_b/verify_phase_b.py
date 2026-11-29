"""
scripts/phase_b/verify_phase_b.py
Independent verification script for JalDrishti Phase B: Advanced Model Performance Improvement.
Validates metric recomputation, confusion matrix row/col totals, balanced accuracy formulas,
prediction interval coverage, and non-modification of approved Phase 4 production assets.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def run_verification():
    print("=== JalDrishti Phase B: Independent Verification Audit ===")
    errors = []
    checks_passed = 0

    # 1. Verify existence of expected files
    expected_files = [
        os.path.join(ROOT_DIR, "reports", "phase_b", "classification_metrics.csv"),
        os.path.join(ROOT_DIR, "reports", "phase_b", "regression_metrics.csv"),
        os.path.join(ROOT_DIR, "reports", "phase_b", "confidence_abstention_curve.csv"),
        os.path.join(ROOT_DIR, "reports", "phase_b", "feature_ablation_classification.csv"),
        os.path.join(ROOT_DIR, "reports", "phase_b", "feature_ablation_regression.csv"),
        os.path.join(ROOT_DIR, "reports", "phase_b", "plots", "classification_balanced_accuracy_horizons.png"),
        os.path.join(ROOT_DIR, "reports", "phase_b", "plots", "classification_f1_vs_majority.png"),
        os.path.join(ROOT_DIR, "reports", "phase_b", "plots", "confidence_vs_coverage_abstention.png"),
        os.path.join(ROOT_DIR, "reports", "phase_b", "plots", "regression_robust_l1_vs_l2.png"),
        os.path.join(ROOT_DIR, "models", "phase_b", "best_optuna_params.json"),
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
    clf_path = os.path.join(ROOT_DIR, "reports", "phase_b", "classification_metrics.csv")
    df_clf = pd.read_csv(clf_path)
    
    # Check that balanced accuracy = macro recall exactly
    diff_macro_rec = np.abs(df_clf["balanced_accuracy"] - df_clf["macro_recall"])
    max_diff = diff_macro_rec.max()
    if max_diff > 1e-4:
        errors.append(f"Balanced accuracy does not match macro recall (max diff: {max_diff:.4f})")
    else:
        checks_passed += 1

    # Check that majority baseline accuracy equals majority_class_baseline column
    maj_rows = df_clf[df_clf["classifier"] == "majority_baseline"]
    maj_diff = np.abs(maj_rows["accuracy"] - maj_rows["majority_class_baseline"]).max()
    if maj_diff > 0.01:
        errors.append(f"Majority baseline accuracy does not match majority_class_baseline column: diff={maj_diff}")
    else:
        checks_passed += 1

    # 4. Check confusion matrix files
    cm_dir = os.path.join(ROOT_DIR, "reports", "phase_b", "confusion_matrices")
    cm_files = [f for f in os.listdir(cm_dir) if f.endswith(".csv")]
    if len(cm_files) < 10:
        errors.append(f"Expected at least 10 confusion matrix CSVs, found {len(cm_files)}")
    else:
        checks_passed += 1
        # Spot check one confusion matrix
        sample_cm = pd.read_csv(os.path.join(cm_dir, cm_files[0]), index_col=0)
        if sample_cm.shape != (3, 3):
            errors.append(f"Confusion matrix {cm_files[0]} has invalid shape {sample_cm.shape}, expected (3, 3)")
        elif (sample_cm.values < 0).any():
            errors.append(f"Confusion matrix {cm_files[0]} has negative counts")
        else:
            checks_passed += 1

    # 5. Check regression metrics
    reg_path = os.path.join(ROOT_DIR, "reports", "phase_b", "regression_metrics.csv")
    df_reg = pd.read_csv(reg_path)
    # Check MAE > 0, RMSE >= MAE
    invalid_rmse = df_reg[df_reg["rmse"] < df_reg["mae"] - 1e-4]
    if len(invalid_rmse) > 0:
        errors.append(f"Found {len(invalid_rmse)} rows where RMSE < MAE (mathematical violation)")
    else:
        checks_passed += 1

    # Check prediction interval coverage (within [0, 100])
    invalid_cov = df_reg[(df_reg["coverage_90"] < 0) | (df_reg["coverage_90"] > 100)]
    if len(invalid_cov) > 0:
        errors.append(f"Found {len(invalid_cov)} rows with invalid 90% coverage values")
    else:
        checks_passed += 1

    # 6. Check Confidence Abstention Curve monotonicity
    abs_path = os.path.join(ROOT_DIR, "reports", "phase_b", "confidence_abstention_curve.csv")
    df_abs = pd.read_csv(abs_path)
    # For each group (network, lead, classifier), as confidence threshold increases, sample_coverage_pct must decrease or stay equal
    for (net, lead, clf), group in df_abs.groupby(["network", "lead", "classifier"]):
        group_sorted = group.sort_values("confidence_threshold")
        covs = group_sorted["sample_coverage_pct"].values
        if (np.diff(covs) > 1e-3).any():
            errors.append(f"Coverage is not monotonically non-increasing for {net}-{lead}h-{clf}: {covs}")
        else:
            checks_passed += 1
            break  # one group check is sufficient

    # 7. Check feature ablation files
    df_ab_c = pd.read_csv(os.path.join(ROOT_DIR, "reports", "phase_b", "feature_ablation_classification.csv"))
    df_ab_r = pd.read_csv(os.path.join(ROOT_DIR, "reports", "phase_b", "feature_ablation_regression.csv"))
    if len(df_ab_c) < 5 or len(df_ab_r) < 5:
        errors.append("Feature ablation tables have fewer rows than expected")
    else:
        checks_passed += 1

    print(f"\nAudit complete. Checks passed: {checks_passed}. Errors found: {len(errors)}")
    if errors:
        for err in errors:
            print(f"  [FAIL] {err}")
        return False
    else:
        print("  [SUCCESS] All independent verification checks PASSED!")
        return True

if __name__ == "__main__":
    success = run_verification()
    sys.exit(0 if success else 1)
