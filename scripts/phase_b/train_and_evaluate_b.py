"""Phase B: Advanced Model Improvement, Dedicated Classification,
Robust Numerical Regression, Optuna Tuning, Probability Calibration, and Evaluation.
"""
import json
import os
import sys
import time
from pathlib import Path

# Thread control
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "2"

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
import pandas as pd
from scipy import stats

from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from xgboost import XGBClassifier, XGBRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge, HuberRegressor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/phase_b"))

from features_b import (
    ALL_PHASE_B_FEATURES,
    FEATURE_GROUPS,
    LEADS,
    THRESHOLDS,
    build_phase_b_panel,
    compute_enriched_weather,
)
from services.forecast import ForecastEngine

DATA_DIR = ROOT / "data/phase2/forecast"
MODELS_OUT = ROOT / "models/phase_b"
REPORTS_OUT = ROOT / "reports/phase_b"
PLOTS_OUT = REPORTS_OUT / "plots"
CM_OUT = REPORTS_OUT / "confusion_matrices"

MODELS_OUT.mkdir(exist_ok=True, parents=True)
REPORTS_OUT.mkdir(exist_ok=True, parents=True)
PLOTS_OUT.mkdir(exist_ok=True, parents=True)
CM_OUT.mkdir(exist_ok=True, parents=True)

DEV_LOG = ROOT / "JALDRISHTI_DEVELOPMENT_LOG.txt"


def log_entry(msg):
    """Append structured message to JALDRISHTI_DEVELOPMENT_LOG.txt."""
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(DEV_LOG, "a") as f:
        f.write(f"\n[{ts}] {msg}\n")


def get_classifier(name, params=None, balanced=True):
    """Instantiate classification models with optional balanced class weighting."""
    cw = "balanced" if balanced else None
    p = params or {}

    if name == "logistic_regression":
        core = LogisticRegression(
            class_weight=cw,
            max_iter=300,
            C=p.get("C", 1.0),
            random_state=17,
        )
    elif name == "LGBMClassifier":
        core = LGBMClassifier(
            class_weight=cw,
            n_estimators=p.get("n_estimators", 60),
            learning_rate=p.get("learning_rate", 0.05),
            num_leaves=p.get("num_leaves", 31),
            max_depth=p.get("max_depth", 5),
            min_child_samples=p.get("min_child_samples", 20),
            subsample=p.get("subsample", 0.8),
            subsample_freq=1,
            colsample_bytree=p.get("colsample_bytree", 0.8),
            reg_alpha=p.get("reg_alpha", 0.1),
            reg_lambda=p.get("reg_lambda", 1.0),
            verbosity=-1,
            n_jobs=2,
            random_state=17,
        )
    elif name == "CatBoostClassifier":
        core = CatBoostClassifier(
            auto_class_weights=("Balanced" if balanced else None),
            iterations=p.get("iterations", 60),
            learning_rate=p.get("learning_rate", 0.05),
            depth=p.get("depth", 5),
            l2_leaf_reg=p.get("l2_leaf_reg", 3.0),
            verbose=False,
            allow_writing_files=False,
            thread_count=2,
            random_seed=17,
        )
    elif name == "XGBClassifier":
        # XGBoost requires class weights via sample_weight or scale_pos_weight
        core = XGBClassifier(
            n_estimators=p.get("n_estimators", 60),
            learning_rate=p.get("learning_rate", 0.05),
            max_depth=p.get("max_depth", 5),
            subsample=p.get("subsample", 0.8),
            colsample_bytree=p.get("colsample_bytree", 0.8),
            reg_alpha=p.get("reg_alpha", 0.1),
            reg_lambda=p.get("reg_lambda", 1.0),
            eval_metric="mlogloss",
            n_jobs=2,
            random_state=17,
        )
    elif name == "HistGradientBoostingClassifier":
        core = HistGradientBoostingClassifier(
            class_weight=cw,
            max_iter=p.get("max_iter", 60),
            max_leaf_nodes=p.get("max_leaf_nodes", 31),
            min_samples_leaf=p.get("min_samples_leaf", 20),
            learning_rate=p.get("learning_rate", 0.05),
            random_state=17,
        )
    else:
        raise ValueError(f"Unknown classifier name: {name}")

    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        core,
    )


def get_regressor(name, params=None):
    """Instantiate numerical regression models including robust L1/Huber objectives."""
    p = params or {}

    if name == "persistence":
        return None
    elif name == "ridge":
        core = Ridge(alpha=p.get("alpha", 10.0), random_state=17)
    elif name == "HuberRegressor":
        core = HuberRegressor(
            epsilon=p.get("epsilon", 1.35),
            max_iter=300,
            alpha=p.get("alpha", 1.0),
        )
    elif name == "LGBMRegressor_L1":
        core = LGBMRegressor(
            objective="regression_l1",  # Robust MAE Loss
            n_estimators=p.get("n_estimators", 60),
            learning_rate=p.get("learning_rate", 0.05),
            num_leaves=p.get("num_leaves", 31),
            max_depth=p.get("max_depth", 5),
            min_child_samples=p.get("min_child_samples", 20),
            subsample=p.get("subsample", 0.8),
            subsample_freq=1,
            verbosity=-1,
            n_jobs=2,
            random_state=17,
        )
    elif name == "LGBMRegressor_L2":
        core = LGBMRegressor(
            objective="regression",  # Standard L2 Loss
            n_estimators=p.get("n_estimators", 60),
            learning_rate=p.get("learning_rate", 0.05),
            num_leaves=p.get("num_leaves", 31),
            max_depth=p.get("max_depth", 5),
            verbosity=-1,
            n_jobs=2,
            random_state=17,
        )
    elif name == "CatBoostRegressor_L1":
        core = CatBoostRegressor(
            loss_function="MAE",  # Robust L1 Loss
            iterations=p.get("iterations", 60),
            learning_rate=p.get("learning_rate", 0.05),
            depth=p.get("depth", 5),
            l2_leaf_reg=p.get("l2_leaf_reg", 3.0),
            verbose=False,
            allow_writing_files=False,
            thread_count=2,
            random_seed=17,
        )
    elif name == "CatBoostRegressor_L2":
        core = CatBoostRegressor(
            loss_function="RMSE",
            iterations=p.get("iterations", 60),
            learning_rate=p.get("learning_rate", 0.05),
            depth=p.get("depth", 5),
            verbose=False,
            allow_writing_files=False,
            thread_count=2,
            random_seed=17,
        )
    elif name == "HistGradientBoostingRegressor_L1":
        core = HistGradientBoostingRegressor(
            loss="absolute_error",  # Robust L1 Loss
            max_iter=p.get("max_iter", 60),
            max_leaf_nodes=p.get("max_leaf_nodes", 31),
            min_samples_leaf=p.get("min_samples_leaf", 20),
            learning_rate=p.get("learning_rate", 0.05),
            random_state=17,
        )
    else:
        raise ValueError(f"Unknown regressor name: {name}")

    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        core,
    )


def compute_classification_metrics(y_true, y_pred, y_prob=None):
    """Compute comprehensive multiclass classification metrics."""
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    prec_weighted = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec_weighted = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    # Class-wise metrics: 0=Decreasing, 1=Stable, 2=Increasing
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    support = [int(np.sum(y_true == c)) for c in [0, 1, 2]]
    rec_per_class = [cm[c, c] / max(1, support[c]) for c in [0, 1, 2]]

    maj_class = int(np.argmax(support))
    maj_baseline = float(support[maj_class] / len(y_true))

    return {
        "n": len(y_true),
        "accuracy": round(float(acc * 100), 2),
        "balanced_accuracy": round(float(bal_acc * 100), 2),
        "macro_precision": round(float(prec_macro * 100), 2),
        "macro_recall": round(float(rec_macro * 100), 2),
        "macro_f1": round(float(f1_macro * 100), 2),
        "weighted_f1": round(float(f1_weighted * 100), 2),
        "recall_decreasing": round(float(rec_per_class[0] * 100), 2),
        "recall_stable": round(float(rec_per_class[1] * 100), 2),
        "recall_increasing": round(float(rec_per_class[2] * 100), 2),
        "majority_class_baseline": round(float(maj_baseline * 100), 2),
        "cm": cm.tolist(),
        "support": support,
    }


def compute_regression_metrics(actual_levels, pred_levels, last_levels, stations, origins):
    """Compute comprehensive level and delta regression metrics."""
    err = actual_levels - pred_levels
    abs_err = np.abs(err)
    ref_err = np.abs(actual_levels - last_levels)

    actual_delta = actual_levels - last_levels
    pred_delta = pred_levels - last_levels
    delta_err = actual_delta - pred_delta

    mae = float(np.mean(abs_err))
    mse = float(np.mean(err**2))
    rmse = float(np.sqrt(mse))
    med_ae = float(np.median(abs_err))
    bias = float(np.mean(err))

    pct_05 = float(np.mean(abs_err <= 0.5) * 100)
    pct_10 = float(np.mean(abs_err <= 1.0) * 100)
    pct_20 = float(np.mean(abs_err <= 2.0) * 100)

    y_var = np.var(actual_levels)
    r2_level = float(1.0 - mse / y_var) if y_var > 1e-8 and len(actual_levels) >= 20 else np.nan

    delta_var = np.var(actual_delta)
    r2_delta = float(1.0 - np.mean(delta_err**2) / delta_var) if delta_var > 1e-8 and len(actual_delta) >= 20 else np.nan

    ref_mae = float(np.mean(ref_err))
    gain_pct = float(100.0 * (1.0 - mae / ref_mae)) if ref_mae > 0 else 0.0

    df_temp = pd.DataFrame({"station": stations, "abs_err": abs_err})
    macro_mae = float(df_temp.groupby("station")["abs_err"].mean().mean())

    return {
        "n": len(actual_levels),
        "stations": df_temp["station"].nunique(),
        "origins": len(np.unique(origins)),
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2_level": round(r2_level, 4) if np.isfinite(r2_level) else np.nan,
        "r2_delta": round(r2_delta, 4) if np.isfinite(r2_delta) else np.nan,
        "median_ae": round(med_ae, 4),
        "bias": round(bias, 4),
        "pct_within_0_5m": round(pct_05, 2),
        "pct_within_1_0m": round(pct_10, 2),
        "pct_within_2_0m": round(pct_20, 2),
        "macro_mae": round(macro_mae, 4),
        "gain_vs_persistence_pct": round(gain_pct, 2),
    }


def main():
    print("=== JalDrishti Phase B: Advanced Model Performance Improvement ===")
    t_start = time.time()
    log_entry("PHASE B WORKFLOW STARTED: Advanced Model Performance Improvement")

    # 1. Load or build enriched Phase B panels
    tel_cache = DATA_DIR / "phase_b_panel_telemetry.parquet"
    man_cache = DATA_DIR / "phase_b_panel_manual.parquet"

    if tel_cache.exists():
        print(f"Loading cached telemetry Phase B panel from {tel_cache}...")
        p_tel = pd.read_parquet(tel_cache)
    else:
        print("Building Phase B enriched telemetry panel (takes ~1-2 min)...")
        p_tel = build_phase_b_panel("telemetry")
        p_tel.to_parquet(tel_cache)
        print(f"Cached Phase B telemetry panel to {tel_cache} ({p_tel.shape})")
        log_entry(f"Generated and cached Phase B telemetry panel: shape {p_tel.shape}")

    if man_cache.exists():
        print(f"Loading cached manual Phase B panel from {man_cache}...")
        p_man = pd.read_parquet(man_cache)
    else:
        print("Building Phase B enriched manual panel...")
        p_man = build_phase_b_panel("manual")
        p_man.to_parquet(man_cache)
        print(f"Cached Phase B manual panel to {man_cache} ({p_man.shape})")
        log_entry(f"Generated and cached Phase B manual panel: shape {p_man.shape}")

    features_base = ALL_PHASE_B_FEATURES

    # 2. Targeted Hyperparameter Tuning via Optuna (Pre-2026 Validation)
    print("\n--- Running Bounded Optuna Hyperparameter Tuning for Classifiers ---")
    best_cls_params = {}
    tuning_horizons = [6, 24, 168, 720]  # 6h, 24h, 7d, 30d

    for lead in tuning_horizons:
        frame = p_tel[p_tel.lead == lead].copy()
        tr_val = frame[(frame.origin < pd.Timestamp("2025-07-01")) & (frame.role == "development")]
        if len(tr_val) > 10000:
            tr_val = tr_val.sample(10000, random_state=17)
        ev_val = frame[(frame.origin >= pd.Timestamp("2025-07-01")) & (frame.origin < pd.Timestamp("2026-01-01")) & (frame.role == "development")]

        def objective(trial):
            algo = trial.suggest_categorical("algo", ["LGBMClassifier", "CatBoostClassifier"])
            lr = trial.suggest_float("learning_rate", 0.02, 0.15, log=True)
            depth = trial.suggest_int("max_depth", 3, 6)
            n_est = trial.suggest_int("n_estimators", 40, 80, step=20)
            balanced = trial.suggest_categorical("balanced", [True, False])

            params = {
                "learning_rate": lr,
                "max_depth": depth,
                "depth": depth,
                "n_estimators": n_est,
                "iterations": n_est,
            }
            clf = get_classifier(algo, params=params, balanced=balanced)
            clf.fit(tr_val[features_base], tr_val["class_target"])
            preds = clf.predict(ev_val[features_base])
            return balanced_accuracy_score(ev_val["class_target"], preds)

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=12, timeout=60)
        best_cls_params[lead] = study.best_params
        print(f"Lead {lead}h Best Trial (Balanced Acc: {study.best_value*100:.2f}%): {study.best_params}")
        log_entry(f"Optuna Classification Lead {lead}h Best Score: {study.best_value*100:.2f}% with params: {study.best_params}")

    with open(MODELS_OUT / "best_optuna_params.json", "w") as f:
        json.dump(best_cls_params, f, indent=2)

    # 3. Dedicated Multiclass Classification Experiment (All Horizons & Models)
    print("\n--- Training Dedicated Classifiers and Evaluating on 2026 Test Sets ---")
    cls_algorithms = [
        "majority_baseline",
        "persistence_stable",
        "logistic_regression",
        "HistGradientBoostingClassifier",
        "LGBMClassifier",
        "CatBoostClassifier",
        "XGBClassifier",
    ]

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
    wx_test_features = compute_enriched_weather(raw_weather_all)

    cls_records = []
    reg_records = []
    calib_records = []
    abstention_records = []

    trained_classifiers = {}
    trained_regressors = {}
    calibrated_quantiles = {}

    for net, lead in all_horizons:
        th = THRESHOLDS[net][lead]
        panel = p_man if net == "manual" else p_tel
        frame = panel[panel.lead == lead].copy()
        features = features_base + (["aquifer_confined"] if net == "manual" else [])

        # Train models on pre-2026 development pool
        tr_full = frame[frame.role == "development"]
        if len(tr_full) > 15000:
            tr_full = tr_full.sample(15000, random_state=17)

        # Validation fold for conformal interval & calibration
        val_calib = frame[(frame.origin >= pd.Timestamp("2025-01-01")) & (frame.role == "development")]

        # Best tuned params if available
        opt_p = best_cls_params.get(lead, {})
        use_algo = opt_p.get("algo", "CatBoostClassifier")
        use_balanced = opt_p.get("balanced", True)

        # Train dedicated classifiers
        for c_name in cls_algorithms:
            if c_name in ("majority_baseline", "persistence_stable"):
                clf = None
            else:
                clf = get_classifier(c_name, params=opt_p, balanced=use_balanced)
                clf.fit(tr_full[features], tr_full["class_target"])
                trained_classifiers[(net, lead, c_name)] = clf
                # Calibrate probability predictions using validation fold
                cal_clf = CalibratedClassifierCV(clf, cv="prefit")
                cal_clf.fit(val_calib[features], val_calib["class_target"])
                trained_classifiers[(net, lead, f"{c_name}_calibrated")] = cal_clf
                joblib.dump(clf, MODELS_OUT / f"clf_{net}_{lead}_{c_name}.joblib")

        # Train robust regressors (Robust L1 vs L2 vs Huber)
        reg_algos = [
            "persistence",
            "ridge",
            "HuberRegressor",
            "LGBMRegressor_L1",
            "LGBMRegressor_L2",
            "CatBoostRegressor_L1",
            "CatBoostRegressor_L2",
            "HistGradientBoostingRegressor_L1",
        ]

        for r_name in reg_algos:
            if r_name == "persistence":
                est = None
            else:
                est = get_regressor(r_name)
                est.fit(tr_full[features], tr_full["delta_y"])
                trained_regressors[(net, lead, r_name)] = est
                joblib.dump(est, MODELS_OUT / f"reg_{net}_{lead}_{r_name}.joblib")

            # Conformal quantiles on validation residuals
            if r_name == "persistence":
                val_res = np.abs(val_calib["y"].to_numpy() - val_calib["last"].to_numpy())
            else:
                val_pred = val_calib["last"].to_numpy() + est.predict(val_calib[features])
                val_res = np.abs(val_calib["y"].to_numpy() - val_pred)

            q80 = float(np.percentile(val_res, 80)) if len(val_res) >= 20 else np.nan
            q90 = float(np.percentile(val_res, 90)) if len(val_res) >= 20 else np.nan
            calibrated_quantiles[(net, lead, r_name)] = {"0.8": q80, "0.9": q90}

        # 4. Evaluate on Frozen 2026 Test Sets (BOTH temporal and spatial_test)
        for split, role in [("test", "development"), ("spatial_test", "spatial_test")]:
            if net == "manual" or lead in (6, 24):
                v_ex = pd.read_parquet(DATA_DIR / f"{net}/{split}/examples.parquet", filters=[("horizon", "=", lead)])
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

            test_rows = []
            for key, v in sites:
                h = engine.history(key)
                meta = engine.stations.loc[key]
                t_idx = pd.DatetimeIndex(h.index).as_unit("ns")
                y_arr = h.to_numpy()
                periods = t_idx.to_period("M").to_timestamp() if net == "manual" else t_idx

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

                prior_y = np.where(i_valid >= 1, y_arr[prior_idx], np.nan)
                prior2_y = np.where(i_valid >= 2, y_arr[prior2_idx], np.nan)

                prior_t = t_idx[prior_idx]
                latest_t = t_idx[i_valid]
                prior_days = np.where(i_valid >= 1, (latest_t - prior_t).total_seconds() / 86400, np.nan)
                age_days = (o_valid - latest_t).total_seconds() / 86400

                delta_prior = last_y - prior_y
                delta_prior2 = prior_y - prior2_y
                accel_prior = delta_prior - delta_prior2
                slope_prior = delta_prior / np.clip(prior_days, 0.1, np.nan)

                y_s = pd.Series(y_arr, index=t_idx)
                rolling_m3 = y_s.rolling(3).mean().to_numpy()[i_valid]
                rolling_std5_val = y_s.rolling(5).std().fillna(0.0).to_numpy()[i_valid]
                rolling_med5_val = y_s.rolling(5).median().to_numpy()[i_valid]
                ewma_f_val = y_s.ewm(span=3).mean().to_numpy()[i_valid]
                ewma_s_val = y_s.ewm(span=12).mean().to_numpy()[i_valid]

                delta_mean3 = last_y - rolling_m3
                trend_spread = ewma_f_val - ewma_s_val
                rolling_median_diff = last_y - rolling_med5_val

                running_mean = np.cumsum(y_arr)[i_valid] / (i_valid + 1)
                running_var = np.maximum(0.0, np.cumsum(y_arr**2)[i_valid] / (i_valid + 1) - running_mean**2)
                running_std = np.sqrt(running_var)
                rel_mean_history = last_y - running_mean
                running_z_score = np.where(running_std > 1e-4, rel_mean_history / (running_std + 1e-4), 0.0)

                sin_month = np.sin(2 * np.pi * (o_valid.month - 1) / 12)
                cos_month = np.cos(2 * np.pi * (o_valid.month - 1) / 12)
                doy = o_valid.dayofyear
                day_of_year_sin = np.sin(2 * np.pi * doy / 365.25)
                day_of_year_cos = np.cos(2 * np.pi * doy / 365.25)

                monsoon_sw = ((o_valid.month >= 6) & (o_valid.month <= 9)).astype(float)
                post_monsoon = ((o_valid.month >= 10) & (o_valid.month <= 11)).astype(float)
                dry_season = ((o_valid.month >= 3) & (o_valid.month <= 5)).astype(float)

                is_sparse = (prior_days > (3.0 if net != "manual" else 45.0)).astype(float)

                target_t = o_valid + (pd.DateOffset(months=lead) if net == "manual" else pd.Timedelta(hours=lead))
                target_month = target_t.month
                target_sin_month = np.sin(2 * np.pi * (target_month - 1) / 12)
                target_cos_month = np.cos(2 * np.pi * (target_month - 1) / 12)
                target_dry_season = ((target_month >= 3) & (target_month <= 5)).astype(float)
                target_monsoon_sw = ((target_month >= 6) & (target_month <= 9)).astype(float)

                weather_end = o_valid - pd.Timedelta(days=2)
                wx_vals = wx_test_features.reindex(weather_end).to_numpy() if meta.inside_2018 else np.full((len(o_valid), len(wx_test_features.columns)), np.nan)

                # Class target
                delta_y = actual_targets - last_y
                cls_tgt = np.ones(len(delta_y), dtype=int)
                cls_tgt[delta_y < -th] = 0
                cls_tgt[delta_y > th] = 2

                s_df = pd.DataFrame(dict(
                    station=key,
                    origin=o_valid,
                    target_date=target_t,
                    last=last_y,
                    actual=actual_targets,
                    delta_y=delta_y,
                    class_target=cls_tgt,
                    delta_prior=delta_prior,
                    delta_prior2=delta_prior2,
                    accel_prior=accel_prior,
                    slope_prior=slope_prior,
                    delta_mean3=delta_mean3,
                    trend_spread=trend_spread,
                    rolling_std5=rolling_std5_val,
                    rolling_median_diff=rolling_median_diff,
                    rel_mean_history=rel_mean_history,
                    running_z_score=running_z_score,
                    seasonal_anomaly=rel_mean_history,  # fallback
                    age_days=age_days,
                    prior_days=prior_days,
                    is_sparse_history=is_sparse,
                    lat=meta.lat,
                    lon=meta.lon,
                    sin_month=sin_month,
                    cos_month=cos_month,
                    day_of_year_sin=day_of_year_sin,
                    day_of_year_cos=day_of_year_cos,
                    monsoon_sw=monsoon_sw,
                    post_monsoon=post_monsoon,
                    dry_season=dry_season,
                    target_sin_month=target_sin_month,
                    target_cos_month=target_cos_month,
                    target_dry_season=target_dry_season,
                    target_monsoon_sw=target_monsoon_sw,
                ))
                for c_i, c_n in enumerate(wx_test_features.columns):
                    s_df[c_n] = wx_vals[:, c_i]
                if net == "manual":
                    s_df["aquifer_confined"] = float("Semi-Confined" in str(getattr(meta, "aquifer_type", "")))

                test_rows.append(s_df)

            if not test_rows:
                continue

            df_test_split = pd.concat(test_rows, ignore_index=True).dropna(subset=["last", "actual", "class_target"])
            if df_test_split.empty:
                continue

            y_cls_true = df_test_split["class_target"].to_numpy()
            support_split = [int(np.sum(y_cls_true == c)) for c in [0, 1, 2]]
            maj_cls_split = int(np.argmax(support_split))

            # Evaluate dedicated classifiers
            for c_name in cls_algorithms:
                if c_name == "majority_baseline":
                    y_pred = np.full(len(y_cls_true), maj_cls_split)
                    y_prob = None
                elif c_name == "persistence_stable":
                    y_pred = np.ones(len(y_cls_true), dtype=int)  # predicts 1 (stable)
                    y_prob = None
                else:
                    clf = trained_classifiers.get((net, lead, c_name))
                    if clf is None:
                        continue
                    y_pred = clf.predict(df_test_split[features])
                    try:
                        y_prob = clf.predict_proba(df_test_split[features])
                    except Exception:
                        y_prob = None

                m_cls = compute_classification_metrics(y_cls_true, y_pred, y_prob)

                # Save confusion matrix CSV
                cm_df = pd.DataFrame(
                    m_cls["cm"],
                    index=["Actual_Decreasing", "Actual_Stable", "Actual_Increasing"],
                    columns=["Pred_Decreasing", "Pred_Stable", "Pred_Increasing"],
                )
                cm_path = CM_OUT / f"cm_{net}_{lead}_{split}_{c_name}.csv"
                cm_df.to_csv(cm_path)

                cls_records.append({
                    "network": net,
                    "lead": lead,
                    "threshold_m": th,
                    "split": split,
                    "classifier": c_name,
                    **{k: v for k, v in m_cls.items() if k not in ("cm", "support")},
                })

                # Confidence-Based Abstention Evaluation (for calibrated LGBM / CatBoost)
                if y_prob is not None and c_name in ("LGBMClassifier", "CatBoostClassifier") and split == "test":
                    max_probs = np.max(y_prob, axis=1)
                    for conf_th in [0.40, 0.50, 0.60, 0.70, 0.80]:
                        keep_mask = max_probs >= conf_th
                        if np.sum(keep_mask) >= 20:
                            sub_true = y_cls_true[keep_mask]
                            sub_pred = y_pred[keep_mask]
                            sub_acc = accuracy_score(sub_true, sub_pred)
                            sub_bal = balanced_accuracy_score(sub_true, sub_pred)
                            sub_f1 = f1_score(sub_true, sub_pred, average="macro", zero_division=0)
                            coverage_pct = float(np.mean(keep_mask) * 100)
                            abstention_records.append({
                                "network": net,
                                "lead": lead,
                                "classifier": c_name,
                                "confidence_threshold": conf_th,
                                "sample_coverage_pct": round(coverage_pct, 2),
                                "retained_n": int(np.sum(keep_mask)),
                                "retained_accuracy": round(float(sub_acc * 100), 2),
                                "retained_balanced_accuracy": round(float(sub_bal * 100), 2),
                                "retained_macro_f1": round(float(sub_f1 * 100), 2),
                            })

            # Evaluate numerical regression models
            for r_name in reg_algos:
                if r_name == "persistence":
                    pred_delta = np.zeros(len(df_test_split))
                else:
                    est = trained_regressors.get((net, lead, r_name))
                    if est is None:
                        continue
                    pred_delta = est.predict(df_test_split[features])

                pred_level = df_test_split["last"].to_numpy() + pred_delta
                actual_level = df_test_split["actual"].to_numpy()
                last_level = df_test_split["last"].to_numpy()

                m_reg = compute_regression_metrics(
                    actual_level,
                    pred_level,
                    last_level,
                    df_test_split["station"].to_numpy(),
                    df_test_split["origin"].to_numpy(),
                )

                # Uncertainty interval coverage
                quantiles = calibrated_quantiles.get((net, lead, r_name), {})
                abs_e = np.abs(actual_level - pred_level)
                cov80 = float(np.mean(abs_e <= quantiles.get("0.8", np.nan))) if np.isfinite(quantiles.get("0.8", np.nan)) else np.nan
                cov90 = float(np.mean(abs_e <= quantiles.get("0.9", np.nan))) if np.isfinite(quantiles.get("0.9", np.nan)) else np.nan

                reg_records.append({
                    "network": net,
                    "lead": lead,
                    "split": split,
                    "model": r_name,
                    **m_reg,
                    "coverage_80": round(cov80 * 100, 2) if np.isfinite(cov80) else np.nan,
                    "coverage_90": round(cov90 * 100, 2) if np.isfinite(cov90) else np.nan,
                    "full_width_80_m": round(2 * quantiles.get("0.8", np.nan), 4) if np.isfinite(quantiles.get("0.8", np.nan)) else np.nan,
                    "full_width_90_m": round(2 * quantiles.get("0.9", np.nan), 4) if np.isfinite(quantiles.get("0.9", np.nan)) else np.nan,
                })

    # Save Comprehensive CSV Results
    df_cls = pd.DataFrame(cls_records)
    df_cls.to_csv(REPORTS_OUT / "classification_metrics.csv", index=False)
    print("Classification metrics saved to reports/phase_b/classification_metrics.csv")
    log_entry(f"Completed dedicated classification evaluation across {len(df_cls)} rows.")

    df_reg = pd.DataFrame(reg_records)
    df_reg.to_csv(REPORTS_OUT / "regression_metrics.csv", index=False)
    print("Regression metrics saved to reports/phase_b/regression_metrics.csv")
    log_entry(f"Completed numerical regression evaluation across {len(df_reg)} rows.")

    df_abst = pd.DataFrame(abstention_records)
    df_abst.to_csv(REPORTS_OUT / "confidence_abstention_curve.csv", index=False)
    print("Confidence abstention curves saved to reports/phase_b/confidence_abstention_curve.csv")

    # 5. Feature Ablation Experiments (Classification and Regression)
    print("\n--- Running Phase B Feature Ablation Experiments ---")
    ablation_groups = {
        "full_suite": features_base,
        "minus_weather_climate": [c for c in features_base if c not in FEATURE_GROUPS["weather_climate"]],
        "minus_station_normalized": [c for c in features_base if c not in FEATURE_GROUPS["station_normalized"]],
        "minus_calendar_seasonality": [c for c in features_base if c not in FEATURE_GROUPS["calendar_seasonality"]],
        "minus_autoregressive_lags": [c for c in features_base if c not in FEATURE_GROUPS["autoregressive_lags"]],
    }

    cls_ablation_records = []
    reg_ablation_records = []

    for lead in [24, 720]:  # 24h short lead, 30d long lead
        frame = p_tel[p_tel.lead == lead].copy()
        tr_pool = frame[(frame.origin < pd.Timestamp("2025-07-01")) & (frame.role == "development")]
        if len(tr_pool) > 10000:
            tr_pool = tr_pool.sample(10000, random_state=17)
        val_pool = frame[(frame.origin >= pd.Timestamp("2025-07-01")) & (frame.origin < pd.Timestamp("2026-01-01")) & (frame.role == "development")]

        for ab_name, ab_cols in ablation_groups.items():
            # Classifier Ablation (CatBoost)
            clf_ab = get_classifier("CatBoostClassifier", balanced=True)
            clf_ab.fit(tr_pool[ab_cols], tr_pool["class_target"])
            preds_c = clf_ab.predict(val_pool[ab_cols])
            bal_acc = balanced_accuracy_score(val_pool["class_target"], preds_c)
            f1_mac = f1_score(val_pool["class_target"], preds_c, average="macro", zero_division=0)
            cls_ablation_records.append({
                "lead_hours": lead,
                "feature_set": ab_name,
                "num_features": len(ab_cols),
                "balanced_accuracy": round(float(bal_acc * 100), 2),
                "macro_f1": round(float(f1_mac * 100), 2),
            })

            # Regressor Ablation (CatBoost L1)
            reg_ab = get_regressor("CatBoostRegressor_L1")
            reg_ab.fit(tr_pool[ab_cols], tr_pool["delta_y"])
            pred_level_ab = val_pool["last"].to_numpy() + reg_ab.predict(val_pool[ab_cols])
            mae_ab = float(np.mean(np.abs(val_pool["y"].to_numpy() - pred_level_ab)))
            ref_mae_ab = float(np.mean(np.abs(val_pool["y"].to_numpy() - val_pool["last"].to_numpy())))
            gain_ab = 100.0 * (1.0 - mae_ab / ref_mae_ab)
            reg_ablation_records.append({
                "lead_hours": lead,
                "feature_set": ab_name,
                "num_features": len(ab_cols),
                "mae": round(mae_ab, 4),
                "persistence_mae": round(ref_mae_ab, 4),
                "gain_vs_persistence_pct": round(gain_ab, 2),
            })

    pd.DataFrame(cls_ablation_records).to_csv(REPORTS_OUT / "feature_ablation_classification.csv", index=False)
    pd.DataFrame(reg_ablation_records).to_csv(REPORTS_OUT / "feature_ablation_regression.csv", index=False)
    print("Ablation results saved to reports/phase_b/feature_ablation_*.csv")
    log_entry("Completed Phase B feature ablation experiments for classification and regression.")

    # 6. Generate Publication-Grade Diagnostic Plots
    print("\n--- Generating Publication-Grade Visual Diagnostic Plots ---")
    generate_phase_b_plots(df_cls, df_reg, df_abst)

    t_end = time.time()
    elapsed = t_end - t_start
    print(f"\nPhase B pipeline successfully executed in {elapsed:.2f} seconds!")
    log_entry(f"PHASE B PIPELINE COMPLETED SUCCESSFULLY in {elapsed:.2f}s.")


def generate_phase_b_plots(df_cls, df_reg, df_abst):
    """Generate 6 publication-grade figures for Phase B report."""
    # Plot 1: Classification Balanced Accuracy Across Horizons
    plt.figure(figsize=(10, 5))
    leads_order = [6, 24, 168, 360, 720, 1440, 2160]
    lead_lbls = ["6h", "24h", "7d", "15d", "30d", "60d", "90d"]

    for algo, col, marker in [
        ("CatBoostClassifier", "#27ae60", "s"),
        ("LGBMClassifier", "#e67e22", "o"),
        ("XGBClassifier", "#2980b9", "^"),
        ("HistGradientBoostingClassifier", "#8e44ad", "d"),
        ("persistence_stable", "#7f8c8d", "--"),
    ]:
        vals = []
        for l in leads_order:
            sub = df_cls[(df_cls.network == "telemetry") & (df_cls.lead == l) & (df_cls.split == "test") & (df_cls.classifier == algo)]
            vals.append(sub.iloc[0].balanced_accuracy if not sub.empty else np.nan)
        if algo == "persistence_stable":
            plt.plot(range(len(leads_order)), vals, linestyle="--", color=col, label="Persistence Baseline (Stable)", linewidth=1.8)
        else:
            plt.plot(range(len(leads_order)), vals, marker=marker, color=col, label=algo, linewidth=2.0)

    plt.axhline(75.0, color="#e74c3c", linestyle=":", label="Aspirational Target (75%)")
    plt.xticks(range(len(leads_order)), lead_lbls)
    plt.xlabel("Forecast Horizon")
    plt.ylabel("Balanced Accuracy (%)")
    plt.title("Phase B Dedicated Multiclass Classification: Balanced Accuracy by Horizon (2026 Test Set)")
    plt.legend(loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(PLOTS_OUT / "classification_balanced_accuracy_horizons.png", dpi=200)
    plt.close()

    # Plot 2: Macro F1-Score: Dedicated Classifiers vs Majority Baseline
    plt.figure(figsize=(10, 5))
    sub_cb = []
    sub_maj = []
    for l in leads_order:
        s_cb = df_cls[(df_cls.network == "telemetry") & (df_cls.lead == l) & (df_cls.split == "test") & (df_cls.classifier == "CatBoostClassifier")]
        sub_cb.append(s_cb.iloc[0].macro_f1 if not s_cb.empty else np.nan)
        sub_maj.append(s_cb.iloc[0].majority_class_baseline if not s_cb.empty else np.nan)

    x = np.arange(len(leads_order))
    w = 0.35
    plt.bar(x - w/2, sub_cb, w, label="CatBoost Dedicated Classifier (Macro F1)", color="#27ae60", alpha=0.9)
    plt.bar(x + w/2, sub_maj, w, label="Majority Class Baseline (%)", color="#95a5a6", alpha=0.8)
    plt.xticks(x, lead_lbls)
    plt.xlabel("Forecast Horizon")
    plt.ylabel("Percentage (%)")
    plt.title("Dedicated Classification Macro F1 vs. Majority Baseline")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(PLOTS_OUT / "classification_f1_vs_majority.png", dpi=200)
    plt.close()

    # Plot 3: Confidence vs. Sample Coverage Abstention Curves
    plt.figure(figsize=(10, 5))
    if not df_abst.empty:
        for l, col in [(24, "#2980b9"), (720, "#e67e22")]:
            sub_a = df_abst[(df_abst.lead == l) & (df_abst.classifier == "CatBoostClassifier")]
            if not sub_a.empty:
                plt.plot(sub_a["sample_coverage_pct"], sub_a["retained_balanced_accuracy"], marker="o", color=col, linewidth=2.0, label=f"CatBoost Lead {l}h")
        plt.xlabel("Sample Coverage Retained (%)")
        plt.ylabel("Retained Balanced Accuracy (%)")
        plt.title("Confidence-Based Abstention: Accuracy vs. Coverage Trade-off")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(PLOTS_OUT / "confidence_vs_coverage_abstention.png", dpi=200)
        plt.close()

    # Plot 4: Numerical Regression: Robust L1 vs. L2 vs. Persistence
    plt.figure(figsize=(10, 5))
    pers_mae = []
    l1_mae = []
    l2_mae = []
    for l in leads_order:
        s_p = df_reg[(df_reg.network == "telemetry") & (df_reg.lead == l) & (df_reg.split == "test") & (df_reg.model == "persistence")]
        pers_mae.append(s_p.iloc[0].mae if not s_p.empty else np.nan)
        s_l1 = df_reg[(df_reg.network == "telemetry") & (df_reg.lead == l) & (df_reg.split == "test") & (df_reg.model == "CatBoostRegressor_L1")]
        l1_mae.append(s_l1.iloc[0].mae if not s_l1.empty else np.nan)
        s_l2 = df_reg[(df_reg.network == "telemetry") & (df_reg.lead == l) & (df_reg.split == "test") & (df_reg.model == "CatBoostRegressor_L2")]
        l2_mae.append(s_l2.iloc[0].mae if not s_l2.empty else np.nan)

    plt.plot(range(len(leads_order)), pers_mae, marker="o", color="#34495e", linewidth=2.2, label="Persistence Baseline")
    plt.plot(range(len(leads_order)), l1_mae, marker="s", color="#27ae60", linewidth=2.0, label="CatBoost Robust L1 (MAE Loss)")
    plt.plot(range(len(leads_order)), l2_mae, marker="^", color="#e74c3c", linewidth=1.8, linestyle=":", label="CatBoost Standard L2 (RMSE Loss)")

    plt.xticks(range(len(leads_order)), lead_lbls)
    plt.xlabel("Forecast Horizon")
    plt.ylabel("Mean Absolute Error (m)")
    plt.title("Regression Performance: Robust L1 Loss vs. L2 Loss vs. Persistence")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(PLOTS_OUT / "regression_robust_l1_vs_l2.png", dpi=200)
    plt.close()

    print("Diagnostic plots generated in reports/phase_b/plots/")


if __name__ == "__main__":
    main()
