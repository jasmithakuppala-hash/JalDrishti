"""scripts/verification/independent_model_evaluation.py
Stage 2 — Independent Accuracy Reproduction & Reconciliation Script.

Loads the exact saved model artifacts from models/phase_b5/ and models/phase_b/
and re-evaluates them on the original evaluation datasets (both temporal test
and held-station spatial test) across all eight horizons.

STRICT PROTOCOL:
- Zero training: does NOT call fit().
- Zero recalibration or threshold retuning.
- Recomputes all classification, event detection, and regression metrics from raw predictions.
- Compares reproduced metrics against reports/phase_b5/ benchmarks.
"""
import sys
import json
import time
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy import stats
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# Unpickling compatibility for Phase B5 custom classes
import scripts.phase_b5.train_and_evaluate_b5 as train_mod
sys.modules['__main__'].HydrologicalMixtureOfExperts = train_mod.HydrologicalMixtureOfExperts
sys.modules['__main__'].JointMultiTaskPredictor = train_mod.JointMultiTaskPredictor

from services.phase_b_inputs import phase_b_rows, b5_rows
from scripts.phase_b.features_b import compute_enriched_weather
from services.calibration import persistence_radii
from services.forecast import ForecastEngine
from scripts.phase_b5.features_b5 import ALL_PHASE_B5_FEATURES, compute_enriched_weather_b5
from scripts.phase_b5.train_and_evaluate_b5 import extract_test_features_b5

REPORTS_DIR = ROOT / 'reports/phase_b5'
MODELS_B5 = ROOT / 'models/phase_b5'
MODELS_B = ROOT / 'models/phase_b'
DATA_DIR = ROOT / 'data/phase2/forecast'

THRESHOLDS = {
    6: 0.05, 24: 0.10, 168: 0.25, 360: 0.50, 720: 0.75, 1440: 1.00, 2160: 1.50, '1m': 0.50
}
LEAD_LABELS = {
    6: '6h', 24: '24h', 168: '7d', 360: '15d', 720: '30d', 1440: '60d', 2160: '90d', '1m': '1m'
}


def compute_cls_metrics(y_true, y_pred, y_prob=None):
    acc = round(float(accuracy_score(y_true, y_pred) * 100), 2)
    bacc = round(float(balanced_accuracy_score(y_true, y_pred) * 100), 2)
    m_prec = round(float(precision_score(y_true, y_pred, average="macro", zero_division=0) * 100), 2)
    m_rec = round(float(recall_score(y_true, y_pred, average="macro", zero_division=0) * 100), 2)
    m_f1 = round(float(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100), 2)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    rec_0 = round(float(cm[0, 0] / max(1, cm[0].sum()) * 100), 2)
    rec_1 = round(float(cm[1, 1] / max(1, cm[1].sum()) * 100), 2)
    rec_2 = round(float(cm[2, 2] / max(1, cm[2].sum()) * 100), 2)

    return {
        "accuracy": acc, "balanced_accuracy": bacc, "macro_precision": m_prec,
        "macro_recall": m_rec, "macro_f1": m_f1,
        "decreasing_recall": rec_0, "stable_recall": rec_1, "increasing_recall": rec_2,
        "cm": cm
    }


def get_model_features(m):
    if hasattr(m, 'feature_names_in_'): return list(m.feature_names_in_)
    if hasattr(m, 'steps') and hasattr(m.steps[0][1], 'feature_names_in_'): return list(m.steps[0][1].feature_names_in_)
    if hasattr(m, 'calibrated_classifiers_') and len(m.calibrated_classifiers_):
        base = m.calibrated_classifiers_[0].estimator
        if hasattr(base, 'feature_names_in_'): return list(base.feature_names_in_)
        if hasattr(base, 'steps') and hasattr(base.steps[0][1], 'feature_names_in_'): return list(base.steps[0][1].feature_names_in_)
    return ALL_PHASE_B5_FEATURES


def main():
    print("=" * 80)
    print("STAGE 2: INDEPENDENT MODEL ACCURACY REPRODUCTION & RECONCILIATION")
    print(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    historical = "--historical-protocol" in sys.argv
    print("Phase B inputs:", "archived holdout protocol" if historical else "training-consistent serving protocol")
    # 1. Checksums of critical models
    print("\n--- MODEL ARTIFACT CHECKSUMS ---")
    with open(MODELS_B5 / "frozen_architecture.json") as f:
        frozen_arch = json.load(f)

    for h_key, h_cfg in frozen_arch["horizons"].items():
        clf_path = ROOT / h_cfg["directional_classifier"]["artifact_path"]
        ev_path = ROOT / h_cfg["event_detector"]["artifact_path"]
        clf_sha = hashlib.sha256(clf_path.read_bytes()).hexdigest()[:16] if clf_path.exists() else "MISSING"
        ev_sha = hashlib.sha256(ev_path.read_bytes()).hexdigest()[:16] if ev_path.exists() else "MISSING"
        print(f"[{h_cfg['lead_label']}] Clf: {h_cfg['directional_classifier']['model']} ({clf_sha}...) | Ev: {ev_path.name} ({ev_sha}...)")

    # 2. Setup feature environment
    engine = ForecastEngine(ROOT)
    with open(REPORTS_DIR / 'station_relationship_graph.json') as f:
        spatio_graph = json.load(f)
    with open(ROOT / 'reports/phase_b4/station_profiles.json') as f:
        station_profiles = json.load(f)
    raw_wx = pd.read_parquet(ROOT / 'data/phase2/clean/hyderabad_point_daily.parquet')
    wx_feats = compute_enriched_weather_b5(raw_wx)
    wx_phase_b = compute_enriched_weather(raw_wx)

    features = ALL_PHASE_B5_FEATURES

    # Load saved benchmark tables for direct reconciliation
    bm_t1 = pd.read_csv(REPORTS_DIR / 'final_table1_directional_classification.csv')
    bm_t2 = pd.read_csv(REPORTS_DIR / 'final_table2_significant_change_detection.csv')
    bm_t3 = pd.read_csv(REPORTS_DIR / 'final_table3_numerical_forecasting.csv')
    bm_t4 = pd.read_csv(REPORTS_DIR / 'final_table4_uncertainty_and_confidence.csv')

    reference_rows = []
    reproduced_t1 = []
    reproduced_t2 = []
    reproduced_t3 = []
    reproduced_t4 = []

    print("\n" + "=" * 80)
    print("REPRODUCING INFERENCE ACROSS ALL 8 HORIZONS & DUAL SPLITS (TEMPORAL & SPATIAL)")
    print("=" * 80)

    for lead, lead_lbl in LEAD_LABELS.items():
        net = 'manual' if lead == '1m' else 'telemetry'
        lead_val = 1 if lead == '1m' else lead
        th = THRESHOLDS[lead]

        # Load models specified in frozen_architecture
        ev_clf = joblib.load(MODELS_B5 / f'event_detector_{lead_lbl}.joblib')

        # Load directional models
        if lead_lbl in ['6h', '24h', '7d']:
            dir_clf = joblib.load(MODELS_B / f'clf_telemetry_{lead_val}_HistGradientBoostingClassifier.joblib')
            dir_name = 'HistGradientBoostingClassifier'
        elif lead_lbl == '15d':
            dir_clf = joblib.load(MODELS_B5 / f'moe_15d.joblib')
            dir_name = 'B5_Hydrological_MoE'
        elif lead_lbl == '30d':
            dir_clf = joblib.load(MODELS_B5 / f'joint_multitask_30d.joblib')
            dir_name = 'B5_Joint_MultiTask'
        elif lead_lbl in ['60d', '90d']:
            stg1 = joblib.load(MODELS_B5 / f'hierarchical_stage1_{lead_lbl}.joblib')
            stg2 = joblib.load(MODELS_B5 / f'hierarchical_stage2_{lead_lbl}.joblib')
            dir_clf = (stg1, stg2)
            dir_name = 'B5_Hierarchical_Tuned_Soft'
        else: # manual 1m
            dir_clf = joblib.load(MODELS_B / 'clf_manual_1_CatBoostClassifier.joblib')
            dir_name = 'CatBoostClassifier'

        for split, role in [('test', 'development'), ('spatial_test', 'spatial_test')]:
            # Load evaluation sites
            if net == 'manual' or lead_val in (6, 24):
                ex_path = DATA_DIR / f'{net}/{split}/examples.parquet'
                if not ex_path.exists():
                    continue
                v_ex = pd.read_parquet(ex_path, filters=[('horizon', '=', lead_val)])
                sites = list(v_ex.groupby('station_key'))
            else:
                groups = []
                for key in engine.stations.query(f"network=='{net}' and station_role=='{role}'").index:
                    h = engine.history(key)
                    origin = h.index - pd.Timedelta(hours=lead_val)
                    ok = (origin >= pd.Timestamp("2026-01-01")) & (origin.weekday == 0) & (origin.hour == 0)
                    if ok.any():
                        groups.append((key, pd.DataFrame(dict(forecast_origin=origin[ok], target_value=h.to_numpy()[ok]))))
                sites = groups

            if not sites:
                continue

            extract = extract_test_features_b5 if historical else b5_rows
            test_df = extract(sites, engine, net, lead_val, station_profiles, spatio_graph, wx_feats)
            if len(test_df) == 0:
                continue

            # Populate aquifer_confined if needed by manual CatBoost model
            if "aquifer_confined" not in test_df.columns:
                test_df["aquifer_confined"] = test_df["station"].map(
                    lambda k: float(str(engine.stations.loc[k].get("aquifer", "")).strip() in ["Semi-Confined/Confined", "Confined"])
                )

            actual_deltas = test_df["delta_actual"].to_numpy()
            y_true = np.where(actual_deltas < -th, 0, np.where(actual_deltas > th, 2, 1))
            is_event_true = (y_true != 1).astype(int)
            X_eval = test_df[features]
            n_samples = len(y_true)

            # --- PART A: NUMERICAL PERSISTENCE EVALUATION ---
            pers_pred_delta = np.zeros(n_samples) # y(t+h) - y(t) = 0
            mae_pers = round(float(mean_absolute_error(actual_deltas, pers_pred_delta)), 4)
            mse_pers = round(float(mean_squared_error(actual_deltas, pers_pred_delta)), 4)
            rmse_pers = round(float(np.sqrt(mean_squared_error(actual_deltas, pers_pred_delta))), 4)

            # Target values
            y_last = test_df["last"].to_numpy()
            y_actual = y_last + actual_deltas
            y_pred_pers = y_last + pers_pred_delta # = y_last
            lvl_r2 = round(float(r2_score(y_actual, y_pred_pers)), 4)
            d_r2 = round(float(r2_score(actual_deltas, pers_pred_delta)), 4)

            # Conformal width from frozen config
            h_cfg = frozen_arch["horizons"][f"{net}_{lead_val}"]
            conf_w = h_cfg["numerical_engine"]["conformal_90_width_m"]
            hw80, hw90 = persistence_radii(ROOT, net, lead_val)
            assert abs(hw90 * 2 - conf_w) < 0.00011
            # true empirical coverage on test cohort
            residuals = np.abs(actual_deltas)
            cov90 = round(float(np.mean(residuals <= hw90) * 100), 2)
            # Find exact 80% quantile of residuals
            # Radius recovered exclusively from development calibration rows.
            cov80 = round(float(np.mean(residuals <= hw80) * 100), 2)

            reproduced_t3.append({
                "horizon": lead_lbl, "split": split, "algorithm": "Persistence",
                "mae": mae_pers, "mse": mse_pers, "rmse": rmse_pers,
                "level_r2": lvl_r2, "delta_r2": d_r2,
                "persistence_mae": mae_pers, "percentage_improvement": 0.0,
                "sample_count": n_samples
            })

            reproduced_t4.append({
                "horizon": lead_lbl, "split": split, "algorithm": "Persistence",
                "interval_coverage_80": cov80, "interval_coverage_90": cov90,
                "interval_width": conf_w, "hw_80": round(hw80, 4), "hw_90": round(hw90, 4),
                "sample_count": n_samples
            })

            # --- PART B: DIRECTIONAL CLASSIFIER INFERENCE ---
            if dir_name == 'B5_Hierarchical_Tuned_Soft':
                stg1, stg2 = dir_clf
                stg1_feats = get_model_features(stg1)
                stg2_feats = get_model_features(stg2)
                p_stg1 = stg1.predict_proba(test_df[stg1_feats])[:, 1]
                p_stg2 = stg2.predict_proba(test_df[stg2_feats])[:, 1]
                p_dec = p_stg1 * (1.0 - p_stg2)
                p_sta = 1.0 - p_stg1
                p_inc = p_stg1 * p_stg2
                p_dir = np.column_stack([p_dec, p_sta, p_inc])
                y_pred_dir = np.argmax(p_dir, axis=1)
            else:
                clf_feats = get_model_features(dir_clf)
                dir_rows = test_df
                if dir_name in ("HistGradientBoostingClassifier", "CatBoostClassifier"):
                    dir_rows = pd.concat([phase_b_rows(k, v, engine, net, lead_val, th, wx_phase_b, historical_protocol=historical) for k, v in sites], ignore_index=True)
                    assert dir_rows.origin.equals(test_df.origin) and dir_rows.station.equals(test_df.station)
                p_dir = dir_clf.predict_proba(dir_rows[clf_feats])
                y_pred_dir = np.argmax(p_dir, axis=1)

            m_dir = compute_cls_metrics(y_true, y_pred_dir, p_dir)
            all_classes = len(np.unique(y_true)) == 3
            auc = roc_auc_score(y_true, p_dir, multi_class="ovr", average="macro") if all_classes else np.nan
            pr = average_precision_score(np.eye(3)[y_true], p_dir, average="macro") if all_classes else np.nan
            reproduced_t1.append({
                "roc_auc_macro_ovr": 100 * auc, "average_precision_macro": 100 * pr,
                "horizon": lead_lbl, "split": split, "algorithm": dir_name,
                "confusion_matrix": json.dumps(m_dir["cm"].tolist()), "accuracy": m_dir["accuracy"], "balanced_accuracy": m_dir["balanced_accuracy"],
                "macro_precision": m_dir["macro_precision"], "macro_recall": m_dir["macro_recall"],
                "macro_f1": m_dir["macro_f1"],
                "decreasing_recall": m_dir["decreasing_recall"],
                "stable_recall": m_dir["stable_recall"],
                "increasing_recall": m_dir["increasing_recall"],
                "sample_count": n_samples
            })

            # --- PART C: DEDICATED SIGNIFICANT-CHANGE EVENT DETECTOR ---
            ev_feats = get_model_features(ev_clf)
            p_ev = ev_clf.predict_proba(test_df[ev_feats])[:, 1]
            tau_ev = 0.35
            y_pred_ev = (p_ev >= tau_ev).astype(int)

            reference_rows.append({
                "station": test_df.station.iloc[0], "origin": str(test_df.origin.iloc[0]),
                "horizon": lead_lbl, "split": split, "current": float(y_last[0]),
                "probabilities": json.dumps(p_dir[0].tolist()),
                "event_probability": float(p_ev[0]), "hw80": hw80, "hw90": hw90,
            })

            ev_tp = int(np.sum((is_event_true == 1) & (y_pred_ev == 1)))
            ev_fp = int(np.sum((is_event_true == 0) & (y_pred_ev == 1)))
            ev_fn = int(np.sum((is_event_true == 1) & (y_pred_ev == 0)))
            ev_tn = int(np.sum((is_event_true == 0) & (y_pred_ev == 0)))

            ev_acc = round(float(accuracy_score(is_event_true, y_pred_ev) * 100), 2)
            ev_rec = round(float(ev_tp / max(1, ev_tp + ev_fn) * 100), 2)
            ev_prec = round(float(ev_tp / max(1, ev_tp + ev_fp) * 100), 2)
            ev_f1 = round(float(2 * ev_prec * ev_rec / max(1e-4, ev_prec + ev_rec)), 2)
            ev_fpr = round(float(ev_fp / max(1, ev_fp + ev_tn) * 100), 2)

            try:
                ev_roc = round(float(roc_auc_score(is_event_true, p_ev) * 100), 2)
            except Exception:
                ev_roc = np.nan

            try:
                ev_pr = round(float(average_precision_score(is_event_true, p_ev) * 100), 2)
            except Exception:
                ev_pr = np.nan

            reproduced_t2.append({
                "horizon": lead_lbl, "split": split, "algorithm": "B5_Dedicated_Event_Detector",
                "confusion_matrix": json.dumps([[ev_tn, ev_fp], [ev_fn, ev_tp]]), "accuracy": ev_acc, "precision": ev_prec, "recall": ev_rec, "f1": ev_f1,
                "balanced_accuracy": 100 * balanced_accuracy_score(is_event_true, y_pred_ev),
                "macro_f1": 100 * f1_score(is_event_true, y_pred_ev, average="macro", zero_division=0),
                "pr_auc": ev_pr, "roc_auc": ev_roc, "false_positive_rate": ev_fpr,
                "missed_events": ev_fn, "total_events": int(np.sum(is_event_true)),
                "sample_count": n_samples
            })

            print(f"[{lead_lbl.rjust(3)} | {split.ljust(12)}] N={n_samples:5d} | MAE: {mae_pers:.4f} m | Dir Acc: {m_dir['accuracy']:5.2f}% (Bal: {m_dir['balanced_accuracy']:5.2f}%) | Ev Rec: {ev_rec:5.2f}% (ROC: {ev_roc:5.2f}%)")

    # 3. Print Reconciliation Summary Table
    df_rep_t1 = pd.DataFrame(reproduced_t1)
    df_rep_t2 = pd.DataFrame(reproduced_t2)
    df_rep_t3 = pd.DataFrame(reproduced_t3)
    df_rep_t4 = pd.DataFrame(reproduced_t4)

    from tempfile import mkdtemp
    output = Path(mkdtemp(prefix="codex_evaluation_", dir=ROOT / "reports"))
    print(f"Independent metrics directory: {output}")
    pd.DataFrame(reference_rows).to_csv(output / "reference_rows.csv", index=False)
    df_rep_t1.to_csv(output / 'independent_reproduced_table1_directional.csv', index=False)
    df_rep_t2.to_csv(output / 'independent_reproduced_table2_event.csv', index=False)
    df_rep_t3.to_csv(output / 'independent_reproduced_table3_numerical.csv', index=False)
    df_rep_t4.to_csv(output / 'independent_reproduced_table4_conformal.csv', index=False)

    print("\n" + "=" * 80)
    print("BENCHMARK RECONCILIATION AUDIT")
    print("=" * 80)
    # Check max discrepancies against saved benchmark
    for name, df_rep, df_bm in [
        ("Table 1 Directional", df_rep_t1, bm_t1),
        ("Table 2 Event Detection", df_rep_t2, bm_t2),
        ("Table 3 Numerical", df_rep_t3, bm_t3),
    ]:
        merged = pd.merge(df_rep, df_bm, on=["horizon", "split", "algorithm"], suffixes=("_rep", "_bm"))
        print(f"\nReconciled {len(merged)} cells in {name}:")
        if "accuracy_rep" in merged.columns and "accuracy_bm" in merged.columns:
            diff = np.abs(merged["accuracy_rep"] - merged["accuracy_bm"])
            print(f"  Max Accuracy Discrepancy: {diff.max():.4f}% (Mean diff: {diff.mean():.4f}%)")
        if "mae_rep" in merged.columns and "mae_bm" in merged.columns:
            diff = np.abs(merged["mae_rep"] - merged["mae_bm"])
            print(f"  Max MAE Discrepancy: {diff.max():.6f} m (Mean diff: {diff.mean():.6f} m)")
        if "roc_auc_rep" in merged.columns and "roc_auc_bm" in merged.columns:
            diff = np.abs(merged["roc_auc_rep"] - merged["roc_auc_bm"])
            print(f"  Max ROC-AUC Discrepancy: {diff.max():.4f}% (Mean diff: {diff.mean():.4f}%)")

    print("\nALL REPRODUCED CSVs EXPORTED TO the independent metrics directory above")
    print("Stage 2 Evaluation Complete.")


if __name__ == '__main__':
    main()
