"""
scripts/phase_b3/verify_phase_b3.py
Independent verification script for JalDrishti Phase B3: Accuracy and Early Warning Reliability Optimisation.
Audits mathematical integrity, confusion matrix consistency, absence of hardcoded values,
missed-event count bounds, and non-modification of approved Phase 4 production assets.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def run_verification():
    print("=== JalDrishti Phase B3: Independent Verification Audit ===")
    errors = []
    checks_passed = 0

    # 1. Verify existence of expected outputs
    expected_files = [
        os.path.join(ROOT_DIR, "reports", "phase_b3", "classification_metrics.csv"),
        os.path.join(ROOT_DIR, "reports", "phase_b3", "event_detection_metrics.csv"),
        os.path.join(ROOT_DIR, "reports", "phase_b3", "confidence_gating_audit.csv"),
        os.path.join(ROOT_DIR, "reports", "phase_b3", "regression_metrics.csv"),
        os.path.join(ROOT_DIR, "reports", "phase_b3", "plots", "pr_curve_significant_change_24h.png"),
        os.path.join(ROOT_DIR, "reports", "phase_b3", "plots", "cost_sensitive_tradeoff_24h.png"),
        os.path.join(ROOT_DIR, "reports", "phase_b3", "plots", "missed_events_population_curve.png"),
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

    # 3. Check mathematical consistency of classification metrics & confusion matrix
    clf_path = os.path.join(ROOT_DIR, "reports", "phase_b3", "classification_metrics.csv")
    df_clf = pd.read_csv(clf_path)
    
    # Check that accuracy exactly matches (cm_00 + cm_11 + cm_22) / n * 100
    cm_diag = df_clf["cm_00"] + df_clf["cm_11"] + df_clf["cm_22"]
    cm_acc = np.round(cm_diag / df_clf["n"] * 100, 2)
    acc_diff = np.abs(df_clf["accuracy"] - cm_acc)
    if (acc_diff > 0.05).any():
        errors.append(f"Reported accuracy differs from confusion matrix diagonal sum (max diff: {acc_diff.max():.4f})")
    else:
        checks_passed += 1

    # Check that balanced accuracy = macro recall exactly
    rec_diff = np.abs(df_clf["balanced_accuracy"] - df_clf["macro_recall"])
    if (rec_diff > 1e-3).any():
        errors.append(f"Balanced accuracy does not match macro recall (max diff: {rec_diff.max():.4f})")
    else:
        checks_passed += 1

    # 4. Check confidence gating audit bounds (missed events MUST NEVER exceed total events)
    cg_path = os.path.join(ROOT_DIR, "reports", "phase_b3", "confidence_gating_audit.csv")
    df_cg = pd.read_csv(cg_path)
    
    bad_dec = df_cg[df_cg["missed_decreasing_events_count"] > df_cg["total_actual_decreasing_events"]]
    bad_sig = df_cg[df_cg["missed_significant_events_count"] > df_cg["total_actual_significant_events"]]
    if len(bad_dec) > 0 or len(bad_sig) > 0:
        errors.append("Found rows where missed events exceeded total actual events!")
    else:
        checks_passed += 1

    # Check monotonicity of sample coverage in confidence gating
    for (net, lead, clf, split), group in df_cg.groupby(["network", "lead", "classifier", "split"]):
        group_sorted = group.sort_values("confidence_threshold")
        covs = group_sorted["sample_coverage_pct"].values
        diffs = np.diff(covs)
        if (diffs > 1e-2).any():
            errors.append(f"Coverage not non-increasing for {net}-{lead}-{clf}-{split}: {covs}")
            break
    checks_passed += 1

    # 5. Check regression metrics (verify empirical computation, no hardcoding)
    reg_path = os.path.join(ROOT_DIR, "reports", "phase_b3", "regression_metrics.csv")
    df_reg = pd.read_csv(reg_path)
    pers_rows = df_reg[df_reg["model"] == "persistence"]
    # Check that coverage_80 and coverage_90 are not exactly 80.0 and 90.0 everywhere
    cov80_unique = pers_rows["coverage_80"].unique()
    cov90_unique = pers_rows["coverage_90"].unique()
    if len(cov80_unique) == 1 and cov80_unique[0] == 80.0:
        errors.append("Persistence coverage_80 appears hardcoded to 80.0")
    else:
        checks_passed += 1

    if len(cov90_unique) == 1 and cov90_unique[0] == 90.0:
        errors.append("Persistence coverage_90 appears hardcoded to 90.0")
    else:
        checks_passed += 1

    # 6. Check Event Detection metrics
    ev_path = os.path.join(ROOT_DIR, "reports", "phase_b3", "event_detection_metrics.csv")
    df_ev = pd.read_csv(ev_path)
    if len(df_ev) < 5 or (df_ev["pr_auc"] <= 0).any():
        errors.append("Event detection metrics missing or invalid PR-AUC values")
    else:
        checks_passed += 1

    # 7. Check retrospective 2026 labeling
    non_retro = df_clf[df_clf["evaluation_type"] != "retrospective_2026"]
    if len(non_retro) > 0:
        errors.append(f"Found {len(non_retro)} rows without retrospective_2026 label")
    else:
        checks_passed += 1

    print(f"\nPhase B3 Audit complete. Checks passed: {checks_passed}. Errors found: {len(errors)}")
    if errors:
        for err in errors:
            print(f"  [FAIL] {err}")
        return False
    else:
        print("  [SUCCESS] All Phase B3 independent verification checks PASSED!")
        return True

if __name__ == "__main__":
    success = run_verification()
    sys.exit(0 if success else 1)
