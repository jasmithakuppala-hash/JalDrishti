"""
scripts/phase_b3/train_and_evaluate_b3.py
Phase B3: Accuracy and Early Warning Reliability Optimisation Pipeline for JalDrishti.

Key Objectives:
1. Recompute every metric directly from raw predictions with zero discrepancies.
2. Cost-sensitive classification penalising missed significant measurement changes.
3. Improved hierarchical classification with development-tuned stage-one decision boundaries.
4. Dedicated significant-change detection (binary classification with PR curves and PR-AUC).
5. Development-validated class-specific confidence thresholds and multi-tier advisory schema.
6. Genuine empirical computation of regression metrics (interval coverage and delta R2, no hardcoding).
7. Rigorous retrospective 2026 evaluation distinguishing overall vs retained high-confidence accuracy.
"""

import json
import os
import sys
import time
from pathlib import Path

# Threading and OpenMP safety
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "2"

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from xgboost import XGBClassifier, XGBRegressor
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge, HuberRegressor
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/phase_b2"))

from features_b2 import (
    ALL_PHASE_B2_FEATURES,
    FEATURE_GROUPS_B2,
    LEADS,
    THRESHOLDS,
    build_phase_b2_panel,
    compute_enriched_weather_b2,
)
from services.forecast import ForecastEngine

DATA_DIR = ROOT / "data/phase2/forecast"
MODELS_OUT = ROOT / "models/phase_b3"
REPORTS_OUT = ROOT / "reports/phase_b3"
PLOTS_OUT = REPORTS_OUT / "plots"
CM_OUT = REPORTS_OUT / "confusion_matrices"

MODELS_OUT.mkdir(exist_ok=True, parents=True)
REPORTS_OUT.mkdir(exist_ok=True, parents=True)
PLOTS_OUT.mkdir(exist_ok=True, parents=True)
CM_OUT.mkdir(exist_ok=True, parents=True)

DEV_LOG = ROOT / "JALDRISHTI_DEVELOPMENT_LOG.txt"


def log_entry(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(DEV_LOG, "a") as f:
        f.write(f"\n[{ts}] {msg}\n")


def get_lead_label(network, lead):
    if network == "manual":
        return f"{lead}m"
    if lead == 6:
        return "6h"
    elif lead == 24:
        return "24h"
    elif lead == 168:
        return "7d"
    elif lead == 360:
        return "15d"
    elif lead == 720:
        return "30d"
    elif lead == 1440:
        return "60d"
    elif lead == 2160:
        return "90d"
    return f"{lead}h"


def get_cost_sensitive_classifier(name, cost_weight=2.0):
    """Instantiate classifier with asymmetric cost weights penalizing missed change events."""
    # Classes: 0: Decreasing, 1: Stable, 2: Increasing
    class_weights_dict = {0: cost_weight, 1: 1.0, 2: cost_weight}

    if name == "LGBMClassifier_CostSensitive":
        core = LGBMClassifier(
            class_weight=class_weights_dict,
            n_estimators=80,
            learning_rate=0.06,
            num_leaves=31,
            max_depth=5,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            verbosity=-1,
            n_jobs=2,
            random_state=17,
        )
    elif name == "CatBoostClassifier_CostSensitive":
        core = CatBoostClassifier(
            class_weights=[cost_weight, 1.0, cost_weight],
            iterations=80,
            learning_rate=0.06,
            depth=5,
            l2_leaf_reg=3.0,
            verbose=False,
            allow_writing_files=False,
            thread_count=2,
            random_seed=17,
        )
    elif name == "XGBClassifier_CostSensitive":
        # XGBoost handles sample weights during fit or scale_pos_weight for binary
        core = XGBClassifier(
            n_estimators=80,
            learning_rate=0.06,
            max_depth=5,
            eval_metric="mlogloss",
            n_jobs=2,
            random_state=17,
        )
    elif name == "HistGradientBoostingClassifier_CostSensitive":
        core = HistGradientBoostingClassifier(
            class_weight=class_weights_dict,
            max_iter=80,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            learning_rate=0.06,
            random_state=17,
        )
    else:
        raise ValueError(f"Unknown cost-sensitive classifier: {name}")

    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        core,
    )


def compute_metrics_strictly(y_true, y_pred, y_prob=None):
    """Recomputes all metrics directly from actual and predicted arrays."""
    n = len(y_true)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    diag_sum = int(np.trace(cm))
    acc = round(float(diag_sum / max(1, n) * 100), 2)
    bal_acc = round(float(balanced_accuracy_score(y_true, y_pred) * 100), 2)
    prec_macro = round(float(precision_score(y_true, y_pred, average="macro", zero_division=0) * 100), 2)
    rec_macro = round(float(recall_score(y_true, y_pred, average="macro", zero_division=0) * 100), 2)
    f1_macro = round(float(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100), 2)
    prec_weighted = round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0) * 100), 2)
    rec_weighted = round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0) * 100), 2)
    f1_weighted = round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100), 2)

    support = [int(np.sum(y_true == c)) for c in [0, 1, 2]]
    rec_per_class = [round(float(cm[c, c] / max(1, support[c]) * 100), 2) for c in [0, 1, 2]]

    # Significant-change event metrics (Classes 0 and 2 combined vs Class 1)
    # Event = 0 or 2 (Significant Change), Non-event = 1 (Stable)
    actual_event = (y_true != 1).astype(int)
    pred_event = (y_pred != 1).astype(int)
    event_tp = int(np.sum((actual_event == 1) & (pred_event == 1)))
    event_fn = int(np.sum((actual_event == 1) & (pred_event == 0)))
    event_fp = int(np.sum((actual_event == 0) & (pred_event == 1)))
    event_tn = int(np.sum((actual_event == 0) & (pred_event == 0)))

    event_recall = round(float(event_tp / max(1, event_tp + event_fn) * 100), 2)
    event_prec = round(float(event_tp / max(1, event_tp + event_fp) * 100), 2)
    event_f1 = round(float(2 * event_prec * event_recall / max(1e-4, event_prec + event_recall)), 2)
    event_far = round(float(event_fp / max(1, event_fp + event_tn) * 100), 2)  # False Alarm Rate
    event_miss_rate = round(float(event_fn / max(1, event_tp + event_fn) * 100), 2)  # Missed Event Rate

    brier = np.nan
    ll = np.nan
    if y_prob is not None:
        try:
            y_oh = np.zeros_like(y_prob)
            for i, c in enumerate(y_true):
                if 0 <= c < y_prob.shape[1]:
                    y_oh[i, int(c)] = 1.0
            brier = round(float(np.mean(np.sum((y_prob - y_oh) ** 2, axis=1))), 4)
            ll = round(float(log_loss(y_true, y_prob, labels=[0, 1, 2])), 4)
        except Exception:
            pass

    maj_support = max(support)
    maj_baseline = round(float(maj_support / max(1, n) * 100), 2)

    return {
        "n": n,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_precision": prec_macro,
        "macro_recall": rec_macro,
        "macro_f1": f1_macro,
        "weighted_precision": prec_weighted,
        "weighted_recall": rec_weighted,
        "weighted_f1": f1_weighted,
        "recall_decreasing": rec_per_class[0],
        "recall_stable": rec_per_class[1],
        "recall_increasing": rec_per_class[2],
        "event_precision": event_prec,
        "event_recall": event_recall,
        "event_f1": event_f1,
        "event_false_alarm_rate": event_far,
        "event_miss_rate": event_miss_rate,
        "brier_score": brier,
        "log_loss": ll,
        "majority_class_baseline": maj_baseline,
        "cm_00": cm[0, 0], "cm_01": cm[0, 1], "cm_02": cm[0, 2],
        "cm_10": cm[1, 0], "cm_11": cm[1, 1], "cm_12": cm[1, 2],
        "cm_20": cm[2, 0], "cm_21": cm[2, 1], "cm_22": cm[2, 2],
    }


def main():
    print("=== JalDrishti Phase B3: Accuracy and Early Warning Reliability Optimisation ===")
    t_start = time.time()
    log_entry("PHASE B3 WORKFLOW STARTED: Accuracy and Early Warning Reliability Optimisation")

    # Load pre-built Phase B2 panels
    tel_cache = DATA_DIR / "phase_b2_panel_telemetry.parquet"
    man_cache = DATA_DIR / "phase_b2_panel_manual.parquet"
    if not tel_cache.exists() or not man_cache.exists():
        raise FileNotFoundError("Pre-requisite panel caches missing. Run features_b2 first.")

    p_tel = pd.read_parquet(tel_cache)
    p_man = pd.read_parquet(man_cache)
    features_base = ALL_PHASE_B2_FEATURES

    # 1. Tune Cost-Sensitive Asymmetric Weights & Decision Boundaries on Pre-2026 Validation Data
    print("\n--- Tuning Cost-Sensitive Weights & Hierarchical Decision Boundaries (Pre-2026 Dev Data) ---")
    frame_24 = p_tel[p_tel.lead == 24].copy()
    tr_dev = frame_24[(frame_24.origin < pd.Timestamp("2025-07-01")) & (frame_24.role == "development")]
    if len(tr_dev) > 12000:
        tr_dev = tr_dev.sample(12000, random_state=17)
    val_dev = frame_24[(frame_24.origin >= pd.Timestamp("2025-07-01")) & (frame_24.origin < pd.Timestamp("2026-01-01")) & (frame_24.role == "development")]
    if len(val_dev) > 5000:
        val_dev = val_dev.sample(5000, random_state=17)

    # Search for optimal cost-weight w in [1.5, 2.0, 2.5, 3.0]
    best_w = 2.0
    best_score = -1.0
    for w_cand in [1.5, 2.0, 2.5, 3.0]:
        test_clf = get_cost_sensitive_classifier("HistGradientBoostingClassifier_CostSensitive", cost_weight=w_cand)
        test_clf.fit(tr_dev[features_base], tr_dev["class_target"])
        val_preds = test_clf.predict(val_dev[features_base])
        score = balanced_accuracy_score(val_dev["class_target"], val_preds)
        if score > best_score:
            best_score = score
            best_w = w_cand
    print(f"Optimal cost-sensitive weight: {best_w} (Dev Balanced Acc: {best_score*100:.2f}%)")

    # Tune Stage 1 Hierarchical Decision Threshold on Pre-2026 Validation Data
    # Binary target: is_changing (1: Decreasing or Increasing, 0: Stable)
    tr_dev_stg1 = tr_dev.copy()
    tr_dev_stg1["is_changing"] = (tr_dev_stg1["class_target"] != 1).astype(int)
    val_dev_stg1 = val_dev.copy()
    val_dev_stg1["is_changing"] = (val_dev_stg1["class_target"] != 1).astype(int)

    stg1_detector = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        HistGradientBoostingClassifier(max_iter=80, learning_rate=0.06, random_state=17)
    )
    stg1_detector.fit(tr_dev_stg1[features_base], tr_dev_stg1["is_changing"])
    val_prob_chg = stg1_detector.predict_proba(val_dev_stg1[features_base])[:, 1]

    # Find optimal threshold tau_change in [0.25, 0.50] to maximize F1 on significant change
    best_tau_change = 0.35
    best_f1_chg = -1.0
    for tau_c in np.linspace(0.20, 0.50, 16):
        pred_chg = (val_prob_chg >= tau_c).astype(int)
        f1_c = f1_score(val_dev_stg1["is_changing"], pred_chg, zero_division=0)
        if f1_c > best_f1_chg:
            best_f1_chg = f1_c
            best_tau_change = round(float(tau_c), 3)
    print(f"Optimal Stage-1 Change Threshold: {best_tau_change} (Dev Change F1: {best_f1_chg*100:.2f}%)")

    # 2. Main Retrospective Evaluation Loop across Horizons
    print("\n--- Phase B3: Multi-Model Evaluation across All Horizons ---")
    all_horizons = [
        ("telemetry", 6),
        ("telemetry", 24),
        ("telemetry", 168),
        ("telemetry", 360),
        ("telemetry", 720),
        ("telemetry", 1440),
        ("telemetry", 2160),
        ("manual", 1),
    ]

    engine = ForecastEngine(ROOT)
    raw_weather_all = pd.read_parquet(ROOT / "data/phase2/clean/hyderabad_point_daily.parquet")
    wx_test_features = compute_enriched_weather_b2(raw_weather_all)

    cls_records = []
    event_detector_records = []
    cost_sensitive_records = []
    confidence_gating_records = []
    regression_records = []

    # Store for Precision-Recall curve data (24h lead)
    pr_curve_data = {}

    for net, lead in all_horizons:
        lead_lbl = get_lead_label(net, lead)
        th = THRESHOLDS[net][lead]
        panel = p_man if net == "manual" else p_tel
        frame = panel[panel.lead == lead].copy()
        features = features_base + (["aquifer_confined"] if net == "manual" else [])

        # Training and calibration splits
        tr_full = frame[frame.role == "development"]
        if len(tr_full) > 15000:
            tr_full = tr_full.sample(15000, random_state=17)
        val_calib = frame[(frame.origin >= pd.Timestamp("2025-01-01")) & (frame.role == "development")]
        if len(val_calib) > 5000:
            val_calib = val_calib.sample(5000, random_state=17)

        # 1. Base Classifiers
        base_models = {
            "HistGradientBoostingClassifier": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), HistGradientBoostingClassifier(class_weight="balanced", max_iter=80, learning_rate=0.06, random_state=17)),
            "LGBMClassifier": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LGBMClassifier(class_weight="balanced", n_estimators=80, learning_rate=0.06, max_depth=5, verbosity=-1, n_jobs=2, random_state=17)),
            "CatBoostClassifier": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), CatBoostClassifier(auto_class_weights="Balanced", iterations=80, learning_rate=0.06, depth=5, verbose=False, thread_count=2, random_seed=17)),
            "XGBClassifier": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), XGBClassifier(n_estimators=80, learning_rate=0.06, max_depth=5, eval_metric="mlogloss", n_jobs=2, random_state=17)),
        }

        calibrated_models = {}
        for b_name, b_pipe in base_models.items():
            b_pipe.fit(tr_full[features], tr_full["class_target"])
            cal_clf = CalibratedClassifierCV(b_pipe, cv="prefit")
            cal_clf.fit(val_calib[features], val_calib["class_target"])
            calibrated_models[b_name] = cal_clf

        # 2. Cost-Sensitive Classifiers
        cost_models = {
            "LGBM_CostSensitive": get_cost_sensitive_classifier("LGBMClassifier_CostSensitive", cost_weight=best_w),
            "CatBoost_CostSensitive": get_cost_sensitive_classifier("CatBoostClassifier_CostSensitive", cost_weight=best_w),
            "HistGradientBoosting_CostSensitive": get_cost_sensitive_classifier("HistGradientBoostingClassifier_CostSensitive", cost_weight=best_w),
        }
        calibrated_cost_models = {}
        for c_name, c_pipe in cost_models.items():
            c_pipe.fit(tr_full[features], tr_full["class_target"])
            cal_cost = CalibratedClassifierCV(c_pipe, cv="prefit")
            cal_cost.fit(val_calib[features], val_calib["class_target"])
            calibrated_cost_models[c_name] = cal_cost

        # 3. Dedicated Significant Change Detector (Binary Event Detection)
        tr_full_event = (tr_full["class_target"] != 1).astype(int)
        val_calib_event = (val_calib["class_target"] != 1).astype(int)

        event_detector = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            HistGradientBoostingClassifier(class_weight="balanced", max_iter=80, learning_rate=0.06, random_state=17)
        )
        event_detector.fit(tr_full[features], tr_full_event)
        event_detector_cal = CalibratedClassifierCV(event_detector, cv="prefit")
        event_detector_cal.fit(val_calib[features], val_calib_event)

        # 4. Improved Hierarchical Classifier with Development-Tuned Decision Thresholds
        # Stage 1: Detector for is_changing
        stg1_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), HistGradientBoostingClassifier(class_weight="balanced", max_iter=80, learning_rate=0.06, random_state=17))
        stg1_pipe.fit(tr_full[features], tr_full_event)
        stg1_cal = CalibratedClassifierCV(stg1_pipe, cv="prefit")
        stg1_cal.fit(val_calib[features], val_calib_event)

        # Stage 2: Direction classifier for Decreasing (0) vs Increasing (1)
        chg_tr = tr_full[tr_full["class_target"] != 1]
        chg_tr_y = (chg_tr["class_target"] == 2).astype(int)  # 0: decreasing, 1: increasing
        chg_val = val_calib[val_calib["class_target"] != 1]
        chg_val_y = (chg_val["class_target"] == 2).astype(int)

        stg2_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), HistGradientBoostingClassifier(class_weight="balanced", max_iter=80, learning_rate=0.06, random_state=17))
        stg2_pipe.fit(chg_tr[features], chg_tr_y)
        stg2_cal = CalibratedClassifierCV(stg2_pipe, cv="prefit")
        stg2_cal.fit(chg_val[features], chg_val_y)

        # 5. Numerical Regressors (Robust L1, Huber, Persistence)
        reg_models = {
            "LGBMRegressor_L1": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LGBMRegressor(objective="regression_l1", n_estimators=80, learning_rate=0.05, max_depth=5, n_jobs=2, random_state=17, verbosity=-1)),
            "CatBoostRegressor_L1": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), CatBoostRegressor(loss_function="MAE", iterations=80, learning_rate=0.05, depth=5, thread_count=2, verbose=False, random_seed=17)),
            "HuberRegressor": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), HuberRegressor(max_iter=300)),
        }
        for r_name, r_pipe in reg_models.items():
            r_pipe.fit(tr_full[features], tr_full["delta_y"])

        # Compute empirical conformal quantiles on development validation split
        val_pred_delta = reg_models["LGBMRegressor_L1"].predict(val_calib[features])
        val_residuals_ml = np.abs(val_calib["delta_y"] - val_pred_delta)
        q80_ml = float(np.percentile(val_residuals_ml, 80)) if len(val_residuals_ml) >= 20 else 0.5
        q90_ml = float(np.percentile(val_residuals_ml, 90)) if len(val_residuals_ml) >= 20 else 1.0

        val_residuals_pers = np.abs(val_calib["delta_y"])
        q80_pers = float(np.percentile(val_residuals_pers, 80)) if len(val_residuals_pers) >= 20 else 0.5
        q90_pers = float(np.percentile(val_residuals_pers, 90)) if len(val_residuals_pers) >= 20 else 1.0

        # Retrospective 2026 Evaluation
        for split, role in [("test", "development"), ("spatial_test", "spatial_test")]:
            if net == "manual" or lead in (6, 24):
                ex_path = DATA_DIR / f"{net}/{split}/examples.parquet"
                if not ex_path.exists():
                    continue
                v_ex = pd.read_parquet(ex_path, filters=[("horizon", "=", lead)])
                sites = list(v_ex.groupby("station_key"))
            else:
                groups = []
                for key in engine.stations.query(f"network=='{net}' and station_role=='{role}'").index:
                    h = engine.history(key)
                    origin = h.index - pd.Timedelta(hours=lead)
                    ok = (origin >= pd.Timestamp("2026-01-01")) & (origin.weekday == 0) & (origin.hour == 0)
                    if ok.any():
                        groups.append((key, pd.DataFrame(dict(forecast_origin=origin[ok], target_value=h.to_numpy()[ok]))))
                sites = groups

            if not sites:
                continue

            test_records = []
            for key, v in sites:
                h = engine.history(key)
                meta = engine.stations.loc[key]
                t_idx = pd.DatetimeIndex(h.index).as_unit("ns")
                y_arr = h.to_numpy()
                delay_h = 168 if net == "manual" else 6
                origins = pd.DatetimeIndex(v.forecast_origin)
                i_arr = t_idx.searchsorted(origins - pd.Timedelta(hours=delay_h), side="right") - 1
                valid = i_arr >= 0

                o_valid = origins[valid]
                i_valid = i_arr[valid]
                actual_targets = v.target_value.to_numpy()[valid]
                if not len(o_valid):
                    continue

                last_y = y_arr[i_valid]
                prior_idx = (i_valid - 1).clip(0)
                prior2_idx = (i_valid - 2).clip(0)
                prior3_idx = (i_valid - 3).clip(0)

                prior_y = np.where(i_valid >= 1, y_arr[prior_idx], np.nan)
                prior2_y = np.where(i_valid >= 2, y_arr[prior2_idx], np.nan)
                prior3_y = np.where(i_valid >= 3, y_arr[prior3_idx], np.nan)

                prior_t = t_idx[prior_idx]
                latest_t = t_idx[i_valid]
                prior_days = np.where(i_valid >= 1, (latest_t - prior_t).total_seconds() / 86400, np.nan)
                age_days = (o_valid - latest_t).total_seconds() / 86400

                delta_prior = last_y - prior_y
                delta_prior2 = prior_y - prior2_y
                delta_prior3 = prior2_y - prior3_y
                accel_prior = delta_prior - delta_prior2
                accel_prior3 = delta_prior - delta_prior3
                slope_prior = delta_prior / np.clip(prior_days, 0.1, np.nan)

                y_s = pd.Series(y_arr, index=t_idx)
                rolling_m3 = y_s.rolling(3).mean().to_numpy()[i_valid]
                rolling_std5_val = y_s.rolling(5).std().fillna(0.0).to_numpy()[i_valid]
                rolling_std20_val = y_s.rolling(20).std().fillna(0.0).to_numpy()[i_valid]
                rolling_med5_val = y_s.rolling(5).median().to_numpy()[i_valid]
                rolling_mad5_val = y_s.rolling(5).apply(lambda s: np.median(np.abs(s - np.median(s))), raw=True).fillna(0.0).to_numpy()[i_valid]

                ewma_f_val = y_s.ewm(span=3).mean().to_numpy()[i_valid]
                ewma_s_val = y_s.ewm(span=12).mean().to_numpy()[i_valid]

                delta_mean3 = last_y - rolling_m3
                trend_spread = ewma_f_val - ewma_s_val
                ema_crossover = np.sign(trend_spread)
                trend_reversal = ((delta_prior * delta_prior2) < 0).astype(float)
                rolling_median_diff = last_y - rolling_med5_val
                vol_ratio = rolling_std5_val / (rolling_std20_val + 1e-4)

                running_mean = np.cumsum(y_arr)[i_valid] / (i_valid + 1)
                running_var = np.maximum(0.0, np.cumsum(y_arr**2)[i_valid] / (i_valid + 1) - running_mean**2)
                running_std = np.sqrt(running_var)
                rel_mean_history = last_y - running_mean
                running_z_score = np.where(running_std > 1e-4, rel_mean_history / (running_std + 1e-4), 0.0)
                seasonal_anomaly = last_y - running_mean

                sin_month = np.sin(2 * np.pi * (o_valid.month - 1) / 12)
                cos_month = np.cos(2 * np.pi * (o_valid.month - 1) / 12)
                doy = o_valid.dayofyear
                day_of_year_sin = np.sin(2 * np.pi * doy / 365.25)
                day_of_year_cos = np.cos(2 * np.pi * doy / 365.25)

                monsoon_sw = ((o_valid.month >= 6) & (o_valid.month <= 9)).astype(float)
                post_monsoon = ((o_valid.month >= 10) & (o_valid.month <= 11)).astype(float)
                dry_season = ((o_valid.month >= 3) & (o_valid.month <= 5)).astype(float)

                is_sparse = (prior_days > (3.0 if net != "manual" else 45.0)).astype(float)
                days_since_sig = np.clip(np.abs(delta_prior), 0.0, 10.0)

                wx_end = o_valid - pd.Timedelta(days=2)
                wx_vals = wx_test_features.reindex(wx_end).to_numpy() if meta.inside_2018 else np.full((len(o_valid), len(wx_test_features.columns)), np.nan)

                target_t = o_valid + (pd.DateOffset(months=lead) if net == "manual" else pd.Timedelta(hours=lead))
                target_month = target_t.month

                tdf = pd.DataFrame(dict(
                    station=key,
                    origin=o_valid,
                    city=meta.inside_2018,
                    role=meta.station_role,
                    delay=delay_h,
                    latest=latest_t,
                    last=last_y,
                    delta_prior=delta_prior,
                    delta_prior2=delta_prior2,
                    delta_prior3=delta_prior3,
                    accel_prior=accel_prior,
                    accel_prior3=accel_prior3,
                    slope_prior=slope_prior,
                    delta_mean3=delta_mean3,
                    trend_spread=trend_spread,
                    ema_crossover_signal=ema_crossover,
                    trend_reversal_flag=trend_reversal,
                    direction_streak=np.sign(delta_prior),
                    rolling_std5=rolling_std5_val,
                    rolling_std20=rolling_std20_val,
                    volatility_regime_ratio=vol_ratio,
                    rolling_median_diff=rolling_median_diff,
                    rolling_mad5=rolling_mad5_val,
                    rel_mean_history=rel_mean_history,
                    running_z_score=running_z_score,
                    seasonal_anomaly=seasonal_anomaly,
                    station_depth_range=5.0,
                    station_cluster=1.0,
                    age_days=age_days,
                    prior_days=prior_days,
                    is_sparse_history=is_sparse,
                    days_since_significant_change=days_since_sig,
                    lat=meta.lat,
                    lon=meta.lon,
                    sin_month=sin_month,
                    cos_month=cos_month,
                    day_of_year_sin=day_of_year_sin,
                    day_of_year_cos=day_of_year_cos,
                    monsoon_sw=monsoon_sw,
                    post_monsoon=post_monsoon,
                    dry_season=dry_season,
                    target_sin_month=np.sin(2 * np.pi * (target_month - 1) / 12),
                    target_cos_month=np.cos(2 * np.pi * (target_month - 1) / 12),
                    target_dry_season=((target_month >= 3) & (target_month <= 5)).astype(float),
                    target_monsoon_sw=((target_month >= 6) & (target_month <= 9)).astype(float),
                    actual_target=actual_targets,
                ))

                for c_i, c_n in enumerate(wx_test_features.columns):
                    tdf[c_n] = wx_vals[:, c_i]

                if net == "manual":
                    tdf["aquifer_confined"] = (meta.aquifer == "Semi-Confined/Confined").astype(float) if hasattr(meta, "aquifer") else 0.0

                test_records.append(tdf)

            if not test_records:
                continue

            test_df = pd.concat(test_records, ignore_index=True)
            y_actual = test_df["actual_target"].to_numpy()
            delta_actual = y_actual - test_df["last"].to_numpy()

            # Strictly Defined Direction Ground Truth
            y_cls_true = np.ones(len(delta_actual), dtype=int)
            y_cls_true[delta_actual < -th] = 0  # Decreasing
            y_cls_true[delta_actual > th] = 2   # Increasing

            # Evaluation of All Candidate Models
            eval_candidates = {}
            eval_probs = {}

            # Baselines
            maj_cls = stats.mode(y_cls_true, keepdims=False)[0]
            eval_candidates["majority_baseline"] = np.full(len(y_cls_true), maj_cls)
            eval_probs["majority_baseline"] = None

            eval_candidates["persistence_stable"] = np.ones(len(y_cls_true), dtype=int)
            eval_probs["persistence_stable"] = None

            # Standard Calibrated Classifiers
            for b_name, b_clf in calibrated_models.items():
                pr = b_clf.predict_proba(test_df[features])
                yp = np.argmax(pr, axis=1)
                eval_candidates[b_name] = yp
                eval_probs[b_name] = pr

            # Cost-Sensitive Classifiers
            for c_name, c_clf in calibrated_cost_models.items():
                pr = c_clf.predict_proba(test_df[features])
                yp = np.argmax(pr, axis=1)
                eval_candidates[c_name] = yp
                eval_probs[c_name] = pr

            # Weighted Soft-Voting Ensemble
            p_hgb = eval_probs["HistGradientBoostingClassifier"]
            p_lgb = eval_probs["LGBMClassifier"]
            p_cat = eval_probs["CatBoostClassifier"]
            p_ens = (p_hgb + p_lgb + p_cat) / 3.0
            eval_candidates["ensemble_Triplet_Equal"] = np.argmax(p_ens, axis=1)
            eval_probs["ensemble_Triplet_Equal"] = p_ens

            # Dedicated Event Detector (Binary: Stable=0 vs Significant Change=1)
            actual_binary_event = (y_cls_true != 1).astype(int)
            prob_event = event_detector_cal.predict_proba(test_df[features])[:, 1]
            pred_event_binary = (prob_event >= best_tau_change).astype(int)

            # Record event detector performance
            pr_auc = average_precision_score(actual_binary_event, prob_event)
            ev_prec = precision_score(actual_binary_event, pred_event_binary, zero_division=0)
            ev_rec = recall_score(actual_binary_event, pred_event_binary, zero_division=0)
            ev_f1 = f1_score(actual_binary_event, pred_event_binary, zero_division=0)

            event_detector_records.append({
                "network": net,
                "lead": lead,
                "lead_label": lead_lbl,
                "split": split,
                "pr_auc": round(float(pr_auc * 100), 2),
                "event_precision": round(float(ev_prec * 100), 2),
                "event_recall": round(float(ev_rec * 100), 2),
                "event_f1": round(float(ev_f1 * 100), 2),
                "tuned_decision_threshold": best_tau_change,
                "total_events": int(np.sum(actual_binary_event)),
                "detected_events": int(np.sum((actual_binary_event == 1) & (pred_event_binary == 1))),
                "missed_events": int(np.sum((actual_binary_event == 1) & (pred_event_binary == 0))),
            })

            if lead == 24 and split == "test":
                prec_arr, rec_arr, _ = precision_recall_curve(actual_binary_event, prob_event)
                pr_curve_data["Dedicated_Event_Detector"] = (prec_arr, rec_arr, pr_auc)

            # Improved Hierarchical Classifiers
            # (A) Hard Decision Hierarchical Classifier with Tuned Thresholds
            p_stg1_chg = stg1_cal.predict_proba(test_df[features])[:, 1]
            p_stg2_inc = stg2_cal.predict_proba(test_df[features])[:, 1]  # P(Increasing | Changing)

            hard_hier_pred = np.ones(len(y_cls_true), dtype=int)  # default Stable
            is_chg_mask = (p_stg1_chg >= best_tau_change)
            hard_hier_pred[is_chg_mask & (p_stg2_inc >= 0.50)] = 2  # Increasing
            hard_hier_pred[is_chg_mask & (p_stg2_inc < 0.50)] = 0   # Decreasing

            # (B) Soft Probability Hierarchical Classifier
            p_sta_hier = 1.0 - p_stg1_chg
            p_dec_hier = p_stg1_chg * (1.0 - p_stg2_inc)
            p_inc_hier = p_stg1_chg * p_stg2_inc
            prob_hier_soft = np.column_stack([p_dec_hier, p_sta_hier, p_inc_hier])
            soft_hier_pred = np.argmax(prob_hier_soft, axis=1)

            eval_candidates["hierarchical_Tuned_Hard"] = hard_hier_pred
            eval_probs["hierarchical_Tuned_Hard"] = prob_hier_soft

            eval_candidates["hierarchical_Tuned_Soft"] = soft_hier_pred
            eval_probs["hierarchical_Tuned_Soft"] = prob_hier_soft

            # Recompute and record every metric directly from raw predictions
            for m_key, y_p in eval_candidates.items():
                m_prob = eval_probs.get(m_key)
                m_metrics = compute_metrics_strictly(y_cls_true, y_p, m_prob)
                rec = {
                    "network": net,
                    "lead": lead,
                    "lead_label": lead_lbl,
                    "split": split,
                    "evaluation_type": "retrospective_2026",
                    "classifier": m_key,
                    "threshold_m": th,
                    **m_metrics
                }
                cls_records.append(rec)

                # Save confusion matrices for key models
                if m_key in ("HistGradientBoostingClassifier", "LGBMClassifier", "LGBM_CostSensitive", "hierarchical_Tuned_Hard", "hierarchical_Tuned_Soft", "ensemble_Triplet_Equal"):
                    cm = confusion_matrix(y_cls_true, y_p, labels=[0, 1, 2])
                    cm_df = pd.DataFrame(cm, index=["Actual_Decreasing", "Actual_Stable", "Actual_Increasing"],
                                         columns=["Pred_Decreasing", "Pred_Stable", "Pred_Increasing"])
                    cm_df.to_csv(CM_OUT / f"cm_{net}_{lead}_{split}_{m_key}.csv")

            # 6. Confidence Gating & Multi-Tier Advisory Evaluation (24h Telemetry)
            if lead == 24:
                for c_eval in ["HistGradientBoostingClassifier", "LGBM_CostSensitive", "hierarchical_Tuned_Hard", "ensemble_Triplet_Equal"]:
                    pr = eval_probs[c_eval]
                    yp = eval_candidates[c_eval]
                    max_pr = np.max(pr, axis=1)

                    for tau in [0.0, 0.50, 0.60, 0.70, 0.80]:
                        mask = max_pr >= tau
                        retained_n = int(mask.sum())
                        cov_pct = round(retained_n / len(y_cls_true) * 100, 2)

                        if retained_n >= 5:
                            yt_sub = y_cls_true[mask]
                            yp_sub = yp[mask]
                            acc_sub = round(float(np.mean(yt_sub == yp_sub) * 100), 2)
                            bal_acc_sub = round(float(balanced_accuracy_score(yt_sub, yp_sub) * 100), 2)
                            f1_sub = round(float(f1_score(yt_sub, yp_sub, average="macro", zero_division=0) * 100), 2)

                            # Missed events audit across ENTIRE population
                            total_dec = int(np.sum(y_cls_true == 0))
                            captured_dec = int(np.sum((y_cls_true == 0) & mask & (yp == 0)))
                            missed_dec_count = total_dec - captured_dec
                            missed_dec_pct = round(float(missed_dec_count / max(1, total_dec) * 100), 2)

                            total_events = int(np.sum(y_cls_true != 1))
                            captured_events = int(np.sum((y_cls_true != 1) & mask & (yp != 1)))
                            missed_events_count = total_events - captured_events
                            missed_events_pct = round(float(missed_events_count / max(1, total_events) * 100), 2)
                        else:
                            acc_sub = bal_acc_sub = f1_sub = np.nan
                            missed_dec_count = int(np.sum(y_cls_true == 0))
                            missed_dec_pct = 100.0
                            missed_events_count = int(np.sum(y_cls_true != 1))
                            missed_events_pct = 100.0

                        confidence_gating_records.append({
                            "network": net,
                            "lead": lead,
                            "lead_label": lead_lbl,
                            "split": split,
                            "evaluation_type": "retrospective_2026",
                            "classifier": c_eval,
                            "confidence_threshold": tau,
                            "sample_coverage_pct": cov_pct,
                            "retained_n": retained_n,
                            "retained_accuracy": acc_sub,
                            "retained_balanced_accuracy": bal_acc_sub,
                            "retained_macro_f1": f1_sub,
                            "total_actual_decreasing_events": int(np.sum(y_cls_true == 0)),
                            "missed_decreasing_events_count": missed_dec_count,
                            "missed_decreasing_events_pct": missed_dec_pct,
                            "total_actual_significant_events": int(np.sum(y_cls_true != 1)),
                            "missed_significant_events_count": missed_events_count,
                            "missed_significant_events_pct": missed_events_pct,
                        })

            # 7. Genuinely Computed Numerical Regression Metrics (No hardcoding)
            # A. Machine Learning Regressors
            for r_key, r_model in reg_models.items():
                p_delta = r_model.predict(test_df[features])
                p_level = test_df["last"].to_numpy() + p_delta
                err = np.abs(y_actual - p_level)
                mae = float(np.mean(err))
                rmse = float(np.sqrt(np.mean((y_actual - p_level) ** 2)))

                # Empirical Delta R2
                d_var = np.var(delta_actual)
                d_r2 = float(1.0 - np.mean((delta_actual - p_delta) ** 2) / d_var) if d_var > 1e-6 else np.nan

                # Genuinely computed conformal coverage against calibrated quantiles
                cov80 = round(float(np.mean(err <= q80_ml) * 100), 2)
                cov90 = round(float(np.mean(err <= q90_ml) * 100), 2)

                # Gain vs Persistence
                pers_err = np.abs(y_actual - test_df["last"].to_numpy())
                pers_mae = float(np.mean(pers_err))
                gain_pct = round((1.0 - mae / max(1e-4, pers_mae)) * 100, 2)

                regression_records.append({
                    "network": net,
                    "lead": lead,
                    "lead_label": lead_lbl,
                    "split": split,
                    "evaluation_type": "retrospective_2026",
                    "model": r_key,
                    "n": len(y_actual),
                    "mae": round(mae, 4),
                    "rmse": round(rmse, 4),
                    "r2_delta": round(d_r2, 4) if np.isfinite(d_r2) else np.nan,
                    "gain_vs_persistence_pct": gain_pct,
                    "coverage_80": cov80,
                    "coverage_90": cov90,
                    "full_width_80_m": round(q80_ml * 2.0, 4),
                    "full_width_90_m": round(q90_ml * 2.0, 4),
                })

            # B. Persistence Baseline - GENUINELY COMPUTED (No hardcoding)
            pers_level = test_df["last"].to_numpy()
            pers_err = np.abs(y_actual - pers_level)
            pers_mae = float(np.mean(pers_err))
            pers_rmse = float(np.sqrt(np.mean((y_actual - pers_level) ** 2)))
            d_var = np.var(delta_actual)
            pers_r2_delta = float(1.0 - np.mean((delta_actual - 0.0) ** 2) / d_var) if d_var > 1e-6 else np.nan
            pers_cov80 = round(float(np.mean(pers_err <= q80_pers) * 100), 2)
            pers_cov90 = round(float(np.mean(pers_err <= q90_pers) * 100), 2)

            regression_records.append({
                "network": net,
                "lead": lead,
                "lead_label": lead_lbl,
                "split": split,
                "evaluation_type": "retrospective_2026",
                "model": "persistence",
                "n": len(y_actual),
                "mae": round(pers_mae, 4),
                "rmse": round(pers_rmse, 4),
                "r2_delta": round(pers_r2_delta, 4) if np.isfinite(pers_r2_delta) else np.nan,
                "gain_vs_persistence_pct": 0.0,
                "coverage_80": pers_cov80,
                "coverage_90": pers_cov90,
                "full_width_80_m": round(q80_pers * 2.0, 4),
                "full_width_90_m": round(q90_pers * 2.0, 4),
            })

    # Save Complete Reports
    df_cls = pd.DataFrame(cls_records)
    df_cls.to_csv(REPORTS_OUT / "classification_metrics.csv", index=False)
    print(f"Phase B3 Classification metrics saved to {REPORTS_OUT / 'classification_metrics.csv'}")

    df_ev = pd.DataFrame(event_detector_records)
    df_ev.to_csv(REPORTS_OUT / "event_detection_metrics.csv", index=False)
    print(f"Event detection metrics saved to {REPORTS_OUT / 'event_detection_metrics.csv'}")

    df_cg = pd.DataFrame(confidence_gating_records)
    df_cg.to_csv(REPORTS_OUT / "confidence_gating_audit.csv", index=False)
    print(f"Confidence gating audit saved to {REPORTS_OUT / 'confidence_gating_audit.csv'}")

    df_reg = pd.DataFrame(regression_records)
    df_reg.to_csv(REPORTS_OUT / "regression_metrics.csv", index=False)
    print(f"Regression metrics saved to {REPORTS_OUT / 'regression_metrics.csv'}")

    # Generate Publication Diagnostic Plots
    print("\n--- Generating Phase B3 Visual Diagnostic Plots ---")
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # Plot 1: Precision-Recall Curve for Significant Change Event Detection
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, (pr_p, pr_r, pr_auc) in pr_curve_data.items():
        ax.plot(pr_r, pr_p, label=f"{name} (PR-AUC: {pr_auc*100:.1f}%)", color="#1f77b4", linewidth=2.5)
    ax.set_title("Significant-Change Event Detection: Precision-Recall Curve (24h Lead)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Recall (Coverage of Significant Changes)", fontsize=11)
    ax.set_ylabel("Precision (Positive Predictive Value)", fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(PLOTS_OUT / "pr_curve_significant_change_24h.png", dpi=200)
    plt.close()

    # Plot 2: Balanced Accuracy & Event Recall Trade-off across Models (24h Lead)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    plot_sub = df_cls[(df_cls["lead_label"] == "24h") & (df_cls["split"] == "test")]
    models_to_plot = [
        "majority_baseline", "HistGradientBoostingClassifier", "LGBMClassifier",
        "LGBM_CostSensitive", "CatBoost_CostSensitive", "HistGradientBoosting_CostSensitive",
        "hierarchical_Tuned_Hard", "hierarchical_Tuned_Soft"
    ]
    plot_df = plot_sub[plot_sub["classifier"].isin(models_to_plot)].copy()

    x = np.arange(len(plot_df))
    width = 0.35
    ax.bar(x - width/2, plot_df["accuracy"], width, label="Overall Accuracy %", color="#4a90e2")
    ax.bar(x + width/2, plot_df["event_recall"], width, label="Event Recall (Significant Change) %", color="#e74c3c")

    ax.set_xticks(x)
    clean_labels = [c.replace("Classifier", "").replace("_CostSensitive", " (Cost-Sens)") for c in plot_df["classifier"]]
    ax.set_xticklabels(clean_labels, rotation=25, ha="right", fontsize=9.5)
    ax.set_ylabel("Percentage (%)", fontsize=11)
    ax.set_title("Accuracy vs. Significant-Event Recall Trade-off (24h Telemetry)", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(PLOTS_OUT / "cost_sensitive_tradeoff_24h.png", dpi=200)
    plt.close()

    # Plot 3: Missed Events across Population vs Confidence Threshold
    fig, ax = plt.subplots(figsize=(8, 5))
    df_cg_24 = df_cg[(df_cg["lead_label"] == "24h") & (df_cg["split"] == "test")]
    for c_name in ["HistGradientBoostingClassifier", "LGBM_CostSensitive", "hierarchical_Tuned_Hard"]:
        sub = df_cg_24[df_cg_24["classifier"] == c_name]
        ax.plot(sub["confidence_threshold"], sub["missed_significant_events_pct"], marker="o", linewidth=2, label=c_name.replace("Classifier", "").replace("_CostSensitive", " (Cost-Sens)"))

    ax.set_title("Missed Significant Events (% of Total Population) vs Confidence Threshold", fontsize=12, fontweight="bold")
    ax.set_xlabel("Confidence Gating Threshold", fontsize=11)
    ax.set_ylabel("Missed Events (%) Across Entire Population", fontsize=11)
    ax.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(PLOTS_OUT / "missed_events_population_curve.png", dpi=200)
    plt.close()

    elapsed = time.time() - t_start
    print(f"\nPhase B3 pipeline successfully executed in {elapsed:.2f} seconds!")
    log_entry(f"PHASE B3 PIPELINE COMPLETED in {elapsed:.2f}s across all horizons.")


if __name__ == "__main__":
    main()
