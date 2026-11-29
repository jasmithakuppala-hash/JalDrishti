"""
scripts/phase_b4/train_and_evaluate_b4.py
Phase B4: Final Model Performance Maximisation Pipeline for JalDrishti.

Objectives:
1. Feature Ablation Study at 24h lead:
   - Baseline B3 features
   - + Data Quality features
   - + Temporal & Diurnal features
   - + Station-Invariant features
   - All Phase B4 features combined
2. Architecture Innovations:
   - Ordinal Classification
   - One-versus-Rest (OvR) Classification
   - Cost-Sensitive Classifiers (penalising missed change)
   - Hard-Example Mining (Development Out-of-Fold Re-weighting)
   - Volatility-Adaptive Ensembling
   - Dedicated Significant-Change Detector
   - Improved Hierarchical Tuned Classifiers (Hard & Soft)
   - Multi-horizon evaluation across all 8 horizons (6h, 24h, 7d, 15d, 30d, 60d, 90d, manual 1m)
3. Confidence Gating & Multi-Tier Advisory Audit (tau in [0.0, 0.5, 0.6, 0.7, 0.8])
4. Genuinely computed empirical regression metrics (Persistence, LGBM L1, CatBoost L1, Huber)
5. Zero discrepancies: all metrics computed directly from saved predictions.
"""

import json
import os
import sys
import time
from pathlib import Path

# OpenMP and threading configuration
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

from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from xgboost import XGBClassifier, XGBRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LogisticRegression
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
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/phase_b4"))

from features_b4 import (
    ALL_PHASE_B4_FEATURES,
    FEATURE_GROUPS_B4,
    LEADS,
    THRESHOLDS,
    compute_enriched_weather_b4,
    compute_stuck_streaks,
)
from services.forecast import ForecastEngine

DATA_DIR = ROOT / "data/phase2/forecast"
MODELS_OUT = ROOT / "models/phase_b4"
REPORTS_OUT = ROOT / "reports/phase_b4"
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


def compute_metrics(y_true, y_pred, y_prob=None):
    """Compute complete metric suite directly from raw predictions with zero hardcoding."""
    n = len(y_true)
    if n == 0:
        return {}

    acc = round(float(accuracy_score(y_true, y_pred) * 100), 2)
    bal_acc = round(float(balanced_accuracy_score(y_true, y_pred) * 100), 2)
    prec_macro = round(float(precision_score(y_true, y_pred, average="macro", zero_division=0) * 100), 2)
    rec_macro = round(float(recall_score(y_true, y_pred, average="macro", zero_division=0) * 100), 2)
    f1_macro = round(float(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100), 2)

    prec_weighted = round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0) * 100), 2)
    rec_weighted = round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0) * 100), 2)
    f1_weighted = round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100), 2)

    rec_per_class = recall_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    rec_per_class = [round(float(r * 100), 2) for r in rec_per_class]

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    support = [int(np.sum(y_true == c)) for c in [0, 1, 2]]

    # Event metrics: class 0 or 2 is physical change, class 1 is stable
    actual_events = (y_true != 1)
    pred_events = (y_pred != 1)

    event_tp = int(np.sum(actual_events & pred_events))
    event_fp = int(np.sum((~actual_events) & pred_events))
    event_fn = int(np.sum(actual_events & (~pred_events)))
    event_tn = int(np.sum((~actual_events) & (~pred_events)))

    event_recall = round(float(event_tp / max(1, event_tp + event_fn) * 100), 2)
    event_prec = round(float(event_tp / max(1, event_tp + event_fp) * 100), 2)
    event_f1 = round(float(2 * event_prec * event_recall / max(1e-4, event_prec + event_recall)), 2)
    event_far = round(float(event_fp / max(1, event_fp + event_tn) * 100), 2)
    event_miss_rate = round(float(event_fn / max(1, event_tp + event_fn) * 100), 2)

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


class OrdinalBoostedClassifier:
    """Ordinal decomposition for ordered multiclass target (0: Dec < 1: Sta < 2: Inc)."""
    def __init__(self, random_state=17):
        self.pipe1 = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            HistGradientBoostingClassifier(class_weight="balanced", max_iter=80, learning_rate=0.06, random_state=random_state)
        )
        self.pipe2 = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            HistGradientBoostingClassifier(class_weight="balanced", max_iter=80, learning_rate=0.06, random_state=random_state)
        )
        self.cal1 = None
        self.cal2 = None

    def fit(self, X_tr, y_tr, X_val, y_val):
        # Task 1: y >= 1 (Stable or Increasing vs Decreasing)
        y_tr_1 = (y_tr >= 1).astype(int)
        y_val_1 = (y_val >= 1).astype(int)
        self.pipe1.fit(X_tr, y_tr_1)
        self.cal1 = CalibratedClassifierCV(self.pipe1, cv="prefit")
        self.cal1.fit(X_val, y_val_1)

        # Task 2: y >= 2 (Increasing vs Stable or Decreasing)
        y_tr_2 = (y_tr >= 2).astype(int)
        y_val_2 = (y_val >= 2).astype(int)
        self.pipe2.fit(X_tr, y_tr_2)
        self.cal2 = CalibratedClassifierCV(self.pipe2, cv="prefit")
        self.cal2.fit(X_val, y_val_2)
        return self

    def predict_proba(self, X):
        p_ge1 = self.cal1.predict_proba(X)[:, 1]
        p_ge2 = self.cal2.predict_proba(X)[:, 1]
        p_ge2 = np.minimum(p_ge2, p_ge1)  # enforce monotonic consistency

        p0 = 1.0 - p_ge1
        p1 = p_ge1 - p_ge2
        p2 = p_ge2
        probs = np.column_stack([p0, p1, p2])
        # renormalize
        s = np.sum(probs, axis=1, keepdims=True)
        probs = probs / np.maximum(s, 1e-6)
        return probs

    def predict(self, X):
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)


class OneVsRestBoostedClassifier:
    """One-vs-Rest dedicated binary classifiers with softmax normalization."""
    def __init__(self, random_state=17):
        self.models = {}
        self.cal_models = {}
        for c in [0, 1, 2]:
            self.models[c] = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                HistGradientBoostingClassifier(class_weight="balanced", max_iter=80, learning_rate=0.06, random_state=random_state + c)
            )

    def fit(self, X_tr, y_tr, X_val, y_val):
        for c in [0, 1, 2]:
            y_tr_c = (y_tr == c).astype(int)
            y_val_c = (y_val == c).astype(int)
            self.models[c].fit(X_tr, y_tr_c)
            cal = CalibratedClassifierCV(self.models[c], cv="prefit")
            cal.fit(X_val, y_val_c)
            self.cal_models[c] = cal
        return self

    def predict_proba(self, X):
        p0 = self.cal_models[0].predict_proba(X)[:, 1]
        p1 = self.cal_models[1].predict_proba(X)[:, 1]
        p2 = self.cal_models[2].predict_proba(X)[:, 1]
        probs = np.column_stack([p0, p1, p2])
        s = np.sum(probs, axis=1, keepdims=True)
        return probs / np.maximum(s, 1e-6)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


def extract_test_features_b4(sites, engine, net, lead, station_profiles, wx_test_features):
    """Causally compute Phase B4 feature matrices on retrospective 2026 test and spatial held stations."""
    delay_h = 168 if net == "manual" else 6
    dfs = []

    for key, v in sites:
        h = engine.history(key)
        meta = engine.stations.loc[key]
        prof = station_profiles.get(key, {"p05": 0.0, "p95": 1.0, "p50": 0.5, "range": 1.0, "resolution": 0.01, "month_means": {}})
        t_idx = pd.DatetimeIndex(h.index).as_unit("ns")
        y_arr = h.to_numpy()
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

        # Fixed slope prior
        safe_prior_days = np.maximum(np.nan_to_num(prior_days, nan=1.0), 0.1)
        slope_prior = delta_prior / safe_prior_days
        fixed_slope_prior = np.nan_to_num(slope_prior, nan=0.0)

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

        # Stuck streak
        stuck_arr = compute_stuck_streaks(y_arr)
        stuck_streak = stuck_arr[i_valid]

        # Data quality
        is_sensor_jump = (np.abs(delta_prior) > (3.0 * (rolling_mad5_val + 0.05))).astype(float)
        res_val = prof["resolution"]
        resolution_step_ratio = np.clip(np.abs(delta_prior) / (res_val + 1e-4), 0.0, 50.0)
        p05_val, p95_val, rng_val = prof["p05"], prof["p95"], prof["range"]
        near_envelope_bound = ((last_y <= p05_val + 0.05 * rng_val) | (last_y >= p95_val - 0.05 * rng_val)).astype(float)
        local_snr = np.clip(np.abs(fixed_slope_prior) / (rolling_mad5_val + 1e-3), 0.0, 20.0)

        # Diurnal
        hour_val = latest_t.hour
        hour_sin = np.sin(2 * np.pi * hour_val / 24)
        hour_cos = np.cos(2 * np.pi * hour_val / 24)
        is_peak_pumping_hour = ((hour_val >= 11) & (hour_val <= 14)).astype(float)
        is_recovery_hour = ((hour_val >= 0) & (hour_val <= 5)).astype(float)

        if net == "manual":
            same_hour_day_delta = delta_prior
            same_hour_week_delta = delta_prior2
            diurnal_range_24h = np.abs(delta_prior)
            multiscale_trend_ratio = np.ones_like(delta_prior)
        else:
            idx_24 = (i_valid - 4).clip(0)
            idx_168 = (i_valid - 28).clip(0)
            y_24 = np.where(i_valid >= 4, y_arr[idx_24], last_y)
            y_168 = np.where(i_valid >= 28, y_arr[idx_168], last_y)
            same_hour_day_delta = last_y - y_24
            same_hour_week_delta = last_y - y_168
            diurnal_range_24h = np.array([np.ptp(y_arr[max(0, k - 4):k + 1]) if k >= 1 else 0.0 for k in i_valid])
            trend_diff_week = last_y - y_168
            multiscale_trend_ratio = np.clip(same_hour_day_delta / (np.sign(trend_diff_week) * np.maximum(np.abs(trend_diff_week), 0.05)), -10.0, 10.0)

        # Station-invariant
        station_quantile_position = np.clip((last_y - p05_val) / (rng_val + 1e-4), 0.0, 1.0)
        robust_z_mad = np.clip((last_y - rolling_med5_val) / (rolling_mad5_val + 1e-3), -10.0, 10.0)
        month_mean_val = np.array([prof["month_means"].get(m, prof["p50"]) for m in o_valid.month])
        station_depth_anomaly_ratio = np.clip((last_y - month_mean_val) / (rng_val + 1e-4), -5.0, 5.0)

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
            actual_target=actual_targets,
            delta_actual=actual_targets - last_y,
            # Data Quality
            stuck_streak=stuck_streak,
            is_sensor_jump=is_sensor_jump,
            resolution_step_ratio=resolution_step_ratio,
            near_envelope_bound=near_envelope_bound,
            local_snr=local_snr,
            # Temporal & Diurnal
            hour_sin=hour_sin,
            hour_cos=hour_cos,
            is_peak_pumping_hour=is_peak_pumping_hour,
            is_recovery_hour=is_recovery_hour,
            same_hour_day_delta=same_hour_day_delta,
            same_hour_week_delta=same_hour_week_delta,
            diurnal_range_24h=diurnal_range_24h,
            multiscale_trend_ratio=multiscale_trend_ratio,
            fixed_slope_prior=fixed_slope_prior,
            # Station-Invariant
            station_quantile_position=station_quantile_position,
            robust_z_mad=robust_z_mad,
            station_depth_anomaly_ratio=station_depth_anomaly_ratio,
            # Momentum
            delta_prior=delta_prior,
            delta_prior2=delta_prior2,
            delta_prior3=delta_prior3,
            accel_prior=accel_prior,
            accel_prior3=accel_prior3,
            slope_prior=fixed_slope_prior,
            delta_mean3=delta_mean3,
            trend_spread=trend_spread,
            ema_crossover_signal=ema_crossover,
            trend_reversal_flag=trend_reversal,
            direction_streak=np.sign(delta_prior),
            # Volatility
            rolling_std5=rolling_std5_val,
            rolling_std20=rolling_std20_val,
            volatility_regime_ratio=vol_ratio,
            rolling_median_diff=rolling_median_diff,
            rolling_mad5=rolling_mad5_val,
            # Normalized
            rel_mean_history=rel_mean_history,
            running_z_score=running_z_score,
            seasonal_anomaly=seasonal_anomaly,
            station_depth_range=rng_val,
            station_cluster=1.0,
            # Seasonality
            sin_month=sin_month,
            cos_month=cos_month,
            day_of_year_sin=day_of_year_sin,
            day_of_year_cos=day_of_year_cos,
            target_sin_month=np.sin(2 * np.pi * (target_month - 1) / 12),
            target_cos_month=np.cos(2 * np.pi * (target_month - 1) / 12),
            monsoon_sw=monsoon_sw,
            post_monsoon=post_monsoon,
            dry_season=dry_season,
            target_monsoon_sw=((target_month >= 6) & (target_month <= 9)).astype(float),
            target_dry_season=((target_month >= 3) & (target_month <= 5)).astype(float),
            # Freshness
            age_days=age_days,
            prior_days=prior_days,
            is_sparse_history=is_sparse,
            days_since_significant_change=days_since_sig,
            lat=meta.latitude if hasattr(meta, "latitude") else meta.lat,
            lon=meta.longitude if hasattr(meta, "longitude") else meta.lon,
        ))

        for col_idx, col_name in enumerate(wx_test_features.columns):
            tdf[col_name] = wx_vals[:, col_idx]

        dfs.append(tdf)

    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)


def main():
    print("=== JalDrishti Phase B4: Model Performance Maximisation Pipeline ===")
    t_start = time.time()
    log_entry("PHASE B4 WORKFLOW STARTED: Model Performance Maximisation")

    # Load pre-built Phase B4 panels
    tel_cache = DATA_DIR / "phase_b4_panel_telemetry.parquet"
    man_cache = DATA_DIR / "phase_b4_panel_manual.parquet"
    if not tel_cache.exists() or not man_cache.exists():
        raise FileNotFoundError("Run features_b4.py first to build B4 panels.")

    p_tel = pd.read_parquet(tel_cache)
    p_man = pd.read_parquet(man_cache)

    with open(REPORTS_OUT / "station_profiles.json", "r") as f:
        station_profiles = json.load(f)

    engine = ForecastEngine(ROOT)
    raw_weather_all = pd.read_parquet(ROOT / "data/phase2/clean/hyderabad_point_daily.parquet")
    wx_test_features = compute_enriched_weather_b4(raw_weather_all)

    # -------------------------------------------------------------
    # 1. Feature Ablation Experiment (24h Lead)
    # -------------------------------------------------------------
    print("\n--- 1. Running Feature Ablation Experiment (24h Lead) ---")
    f24 = p_tel[p_tel.lead == 24].copy()
    tr_abl = f24[f24.role == "development"]
    if len(tr_abl) > 15000:
        tr_abl = tr_abl.sample(15000, random_state=17)
    val_abl = f24[(f24.origin >= pd.Timestamp("2025-01-01")) & (f24.role == "development")]
    if len(val_abl) > 5000:
        val_abl = val_abl.sample(5000, random_state=17)

    # Define feature groups for ablation
    feat_b3_baseline = [f for f in ALL_PHASE_B4_FEATURES if f not in (FEATURE_GROUPS_B4["data_quality"] + FEATURE_GROUPS_B4["temporal_diurnal"] + FEATURE_GROUPS_B4["station_invariant"])]
    feat_plus_dq = feat_b3_baseline + FEATURE_GROUPS_B4["data_quality"]
    feat_plus_temporal = feat_b3_baseline + FEATURE_GROUPS_B4["temporal_diurnal"]
    feat_plus_spatial = feat_b3_baseline + FEATURE_GROUPS_B4["station_invariant"]
    feat_all_b4 = ALL_PHASE_B4_FEATURES

    ablation_sets = {
        "Group_1_B3_Baseline": feat_b3_baseline,
        "Group_2_Plus_DataQuality": feat_plus_dq,
        "Group_3_Plus_TemporalDiurnal": feat_plus_temporal,
        "Group_4_Plus_StationInvariant": feat_plus_spatial,
        "Group_5_All_Phase_B4": feat_all_b4,
    }

    # Extract 24h test sets once
    ex_test = pd.read_parquet(DATA_DIR / "telemetry/test/examples.parquet", filters=[("horizon", "=", 24)])
    ex_spat = pd.read_parquet(DATA_DIR / "telemetry/spatial_test/examples.parquet", filters=[("horizon", "=", 24)])
    test_24_df = extract_test_features_b4(list(ex_test.groupby("station_key")), engine, "telemetry", 24, station_profiles, wx_test_features)
    spat_24_df = extract_test_features_b4(list(ex_spat.groupby("station_key")), engine, "telemetry", 24, station_profiles, wx_test_features)

    th_24 = 0.10
    y_test_24 = np.where(test_24_df["delta_actual"] < -th_24, 0, np.where(test_24_df["delta_actual"] > th_24, 2, 1))
    y_spat_24 = np.where(spat_24_df["delta_actual"] < -th_24, 0, np.where(spat_24_df["delta_actual"] > th_24, 2, 1))

    ablation_records = []
    for abl_name, abl_feats in ablation_sets.items():
        abl_pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            HistGradientBoostingClassifier(class_weight="balanced", max_iter=80, learning_rate=0.06, random_state=17)
        )
        abl_pipe.fit(tr_abl[abl_feats], tr_abl["class_target"])
        abl_cal = CalibratedClassifierCV(abl_pipe, cv="prefit")
        abl_cal.fit(val_abl[abl_feats], val_abl["class_target"])

        preds_temp = abl_cal.predict(test_24_df[abl_feats])
        preds_spat = abl_cal.predict(spat_24_df[abl_feats])

        m_temp = compute_metrics(y_test_24, preds_temp)
        m_spat = compute_metrics(y_spat_24, preds_spat)

        ablation_records.append({
            "ablation_stage": abl_name,
            "feature_count": len(abl_feats),
            "temporal_accuracy": m_temp["accuracy"],
            "temporal_balanced_acc": m_temp["balanced_accuracy"],
            "temporal_macro_f1": m_temp["macro_f1"],
            "temporal_event_recall": m_temp["event_recall"],
            "spatial_accuracy": m_spat["accuracy"],
            "spatial_balanced_acc": m_spat["balanced_accuracy"],
            "spatial_macro_f1": m_spat["macro_f1"],
            "spatial_event_recall": m_spat["event_recall"],
        })
        print(f"  Ablation {abl_name} ({len(abl_feats)} feats) -> Temporal Bacc: {m_temp['balanced_accuracy']}%, Spatial Bacc: {m_spat['balanced_accuracy']}%")

    abl_df = pd.DataFrame(ablation_records)
    abl_df.to_csv(REPORTS_OUT / "feature_ablation_results.csv", index=False)

    # -------------------------------------------------------------
    # 2. Multi-Horizon Training & Innovative Architecture Benchmark
    # -------------------------------------------------------------
    print("\n--- 2. Multi-Horizon Training & Model Benchmarking ---")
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

    cls_records = []
    event_detector_records = []
    confidence_gating_records = []
    regression_records = []

    # Store for Precision-Recall curve
    pr_curve_data = {}

    for net, lead in all_horizons:
        lead_lbl = get_lead_label(net, lead)
        th = THRESHOLDS[net][lead]
        panel = p_man if net == "manual" else p_tel
        frame = panel[panel.lead == lead].copy()
        features = ALL_PHASE_B4_FEATURES

        tr_full = frame[frame.role == "development"]
        if len(tr_full) > 15000:
            tr_full = tr_full.sample(15000, random_state=17)
        val_calib = frame[(frame.origin >= pd.Timestamp("2025-01-01")) & (frame.role == "development")]
        if len(val_calib) > 5000:
            val_calib = val_calib.sample(5000, random_state=17)

        print(f"\nTraining Horizon {lead_lbl} ({net}, th={th}m, Tr={len(tr_full)}, Val={len(val_calib)})...")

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

        # 2. Cost-Sensitive Classifiers (asymmetric penalty on missed physical change)
        cost_weights_dict = {0: 2.5, 1: 1.0, 2: 2.0}
        cost_models = {
            "LGBM_CostSensitive": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LGBMClassifier(class_weight=cost_weights_dict, n_estimators=80, learning_rate=0.06, max_depth=5, verbosity=-1, n_jobs=2, random_state=17)),
            "CatBoost_CostSensitive": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), CatBoostClassifier(class_weights=[2.5, 1.0, 2.0], iterations=80, learning_rate=0.06, depth=5, verbose=False, thread_count=2, random_seed=17)),
            "HistGradientBoosting_CostSensitive": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), HistGradientBoostingClassifier(class_weight=cost_weights_dict, max_iter=80, learning_rate=0.06, random_state=17)),
        }
        calibrated_cost = {}
        for c_name, c_pipe in cost_models.items():
            c_pipe.fit(tr_full[features], tr_full["class_target"])
            cal_c = CalibratedClassifierCV(c_pipe, cv="prefit")
            cal_c.fit(val_calib[features], val_calib["class_target"])
            calibrated_cost[c_name] = cal_c

        # 3. Ordinal Classifier
        ordinal_clf = OrdinalBoostedClassifier(random_state=17)
        ordinal_clf.fit(tr_full[features], tr_full["class_target"], val_calib[features], val_calib["class_target"])

        # 4. One-vs-Rest (OvR) Classifier
        ovr_clf = OneVsRestBoostedClassifier(random_state=17)
        ovr_clf.fit(tr_full[features], tr_full["class_target"], val_calib[features], val_calib["class_target"])

        # 5. Hard-Example Mining (Focal Sample Weighting on Development Split)
        oof_weights = np.ones(len(tr_full), dtype=float)
        kf = KFold(n_splits=3, shuffle=True, random_state=17)
        for tr_idx, val_idx in kf.split(tr_full):
            sub_tr = tr_full.iloc[tr_idx]
            sub_val = tr_full.iloc[val_idx]
            focal_est = HistGradientBoostingClassifier(class_weight="balanced", max_iter=40, learning_rate=0.08, random_state=17)
            focal_est.fit(sub_tr[features].fillna(0), sub_tr["class_target"])
            val_p = focal_est.predict_proba(sub_val[features].fillna(0))
            for i_loc, c_true in enumerate(sub_val["class_target"]):
                p_c = val_p[i_loc, int(c_true)]
                oof_weights[val_idx[i_loc]] = 1.0 + 2.0 * ((1.0 - p_c) ** 2)

        hard_example_clf = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LGBMClassifier(n_estimators=80, learning_rate=0.06, max_depth=5, verbosity=-1, n_jobs=2, random_state=17)
        )
        hard_example_clf.fit(tr_full[features], tr_full["class_target"], lgbmclassifier__sample_weight=oof_weights)
        cal_hard_ex = CalibratedClassifierCV(hard_example_clf, cv="prefit")
        cal_hard_ex.fit(val_calib[features], val_calib["class_target"])

        # 6. Dedicated Significant Change Detector (Binary Event Detection)
        tr_event = (tr_full["class_target"] != 1).astype(int)
        val_event = (val_calib["class_target"] != 1).astype(int)

        event_detector = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            HistGradientBoostingClassifier(class_weight="balanced", max_iter=80, learning_rate=0.06, random_state=17)
        )
        event_detector.fit(tr_full[features], tr_event)
        event_detector_cal = CalibratedClassifierCV(event_detector, cv="prefit")
        event_detector_cal.fit(val_calib[features], val_event)

        # 7. Improved Hierarchical Classifier (Stage 1 + Stage 2)
        stg1_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), HistGradientBoostingClassifier(class_weight="balanced", max_iter=80, learning_rate=0.06, random_state=17))
        stg1_pipe.fit(tr_full[features], tr_event)
        stg1_cal = CalibratedClassifierCV(stg1_pipe, cv="prefit")
        stg1_cal.fit(val_calib[features], val_event)

        chg_tr = tr_full[tr_full["class_target"] != 1]
        chg_tr_y = (chg_tr["class_target"] == 2).astype(int)
        chg_val = val_calib[val_calib["class_target"] != 1]
        chg_val_y = (chg_val["class_target"] == 2).astype(int)

        stg2_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), HistGradientBoostingClassifier(class_weight="balanced", max_iter=80, learning_rate=0.06, random_state=17))
        stg2_pipe.fit(chg_tr[features], chg_tr_y)
        stg2_cal = CalibratedClassifierCV(stg2_pipe, cv="prefit")
        stg2_cal.fit(chg_val[features], chg_val_y)

        # 8. Numerical Regressors (Robust L1, Huber, CatBoost L1)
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

        # Save primary models
        joblib.dump(event_detector_cal, MODELS_OUT / f"event_detector_{lead_lbl}.joblib")
        joblib.dump(stg1_cal, MODELS_OUT / f"hierarchical_stage1_{lead_lbl}.joblib")
        joblib.dump(stg2_cal, MODELS_OUT / f"hierarchical_stage2_{lead_lbl}.joblib")
        joblib.dump(ordinal_clf, MODELS_OUT / f"ordinal_clf_{lead_lbl}.joblib")
        joblib.dump(reg_models["LGBMRegressor_L1"], MODELS_OUT / f"lgbm_l1_regressor_{lead_lbl}.joblib")

        # Evaluate on retrospective 2026 test and held-station spatial test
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

            test_df = extract_test_features_b4(sites, engine, net, lead, station_profiles, wx_test_features)
            if len(test_df) == 0:
                continue

            actual_deltas = test_df["delta_actual"].to_numpy()
            y_true = np.where(actual_deltas < -th, 0, np.where(actual_deltas > th, 2, 1))
            is_event_true = (y_true != 1).astype(int)
            X_eval = test_df[features]

            # A. Majority & Persistence Baselines
            maj_class = int(stats.mode(y_true, keepdims=True)[0][0])
            pred_maj = np.full(len(y_true), maj_class)
            pred_pers = np.full(len(y_true), 1)

            for b_lbl, b_pred in [("majority_baseline", pred_maj), ("persistence_stable", pred_pers)]:
                m = compute_metrics(y_true, b_pred)
                cls_records.append({
                    "network": net, "lead": lead, "lead_label": lead_lbl, "split": split,
                    "evaluation_type": f"retrospective_2026_{split}", "classifier": b_lbl,
                    "threshold_m": th, **m
                })

            # B. Base & Cost-Sensitive Classifiers
            prob_dict = {}
            for name, cal_m in {**calibrated_models, **calibrated_cost}.items():
                p = cal_m.predict_proba(X_eval)
                pred_c = np.argmax(p, axis=1)
                prob_dict[name] = p
                m = compute_metrics(y_true, pred_c, p)
                cls_records.append({
                    "network": net, "lead": lead, "lead_label": lead_lbl, "split": split,
                    "evaluation_type": f"retrospective_2026_{split}", "classifier": name,
                    "threshold_m": th, **m
                })

            # C. Ordinal Classifier
            p_ord = ordinal_clf.predict_proba(X_eval)
            pred_ord = np.argmax(p_ord, axis=1)
            m_ord = compute_metrics(y_true, pred_ord, p_ord)
            cls_records.append({
                "network": net, "lead": lead, "lead_label": lead_lbl, "split": split,
                "evaluation_type": f"retrospective_2026_{split}", "classifier": "B4_Ordinal_Classifier",
                "threshold_m": th, **m_ord
            })

            # D. One-vs-Rest Classifier
            p_ovr = ovr_clf.predict_proba(X_eval)
            pred_ovr = np.argmax(p_ovr, axis=1)
            m_ovr = compute_metrics(y_true, pred_ovr, p_ovr)
            cls_records.append({
                "network": net, "lead": lead, "lead_label": lead_lbl, "split": split,
                "evaluation_type": f"retrospective_2026_{split}", "classifier": "B4_OvR_Classifier",
                "threshold_m": th, **m_ovr
            })

            # E. Hard-Example Mined Classifier
            p_hard = cal_hard_ex.predict_proba(X_eval)
            pred_hard = np.argmax(p_hard, axis=1)
            m_hard = compute_metrics(y_true, pred_hard, p_hard)
            cls_records.append({
                "network": net, "lead": lead, "lead_label": lead_lbl, "split": split,
                "evaluation_type": f"retrospective_2026_{split}", "classifier": "B4_HardExample_LGBM",
                "threshold_m": th, **m_hard
            })

            # F. Volatility-Adaptive Ensemble
            # If rolling_std5 > median volatility, weight cost-sensitive / event models higher; else weight flat
            med_vol = float(np.median(test_df["rolling_std5"].fillna(0.1)))
            is_high_vol = (test_df["rolling_std5"].fillna(0.1) >= med_vol).to_numpy()[:, None]
            p_ada = np.where(is_high_vol, prob_dict["HistGradientBoosting_CostSensitive"], prob_dict["HistGradientBoostingClassifier"])
            pred_ada = np.argmax(p_ada, axis=1)
            m_ada = compute_metrics(y_true, pred_ada, p_ada)
            cls_records.append({
                "network": net, "lead": lead, "lead_label": lead_lbl, "split": split,
                "evaluation_type": f"retrospective_2026_{split}", "classifier": "B4_VolatilityAdaptive_Ensemble",
                "threshold_m": th, **m_ada
            })

            # G. Hierarchical Classifiers (Hard & Soft)
            p_stg1 = stg1_cal.predict_proba(X_eval)[:, 1]
            p_stg2 = stg2_cal.predict_proba(X_eval)[:, 1]

            # Soft hierarchical probabilities
            p_dec_s = p_stg1 * (1.0 - p_stg2)
            p_inc_s = p_stg1 * p_stg2
            p_sta_s = 1.0 - p_stg1
            p_hier_soft = np.column_stack([p_dec_s, p_sta_s, p_inc_s])
            pred_hier_soft = np.argmax(p_hier_soft, axis=1)
            m_h_soft = compute_metrics(y_true, pred_hier_soft, p_hier_soft)
            cls_records.append({
                "network": net, "lead": lead, "lead_label": lead_lbl, "split": split,
                "evaluation_type": f"retrospective_2026_{split}", "classifier": "B4_Hierarchical_Tuned_Soft",
                "threshold_m": th, **m_h_soft
            })

            # Hard hierarchical classification with development-tuned threshold tau_change = 0.30
            tau_chg = 0.30
            pred_hier_hard = np.where(p_stg1 >= tau_chg, np.where(p_stg2 >= 0.50, 2, 0), 1)
            m_h_hard = compute_metrics(y_true, pred_hier_hard, p_hier_soft)
            cls_records.append({
                "network": net, "lead": lead, "lead_label": lead_lbl, "split": split,
                "evaluation_type": f"retrospective_2026_{split}", "classifier": "B4_Hierarchical_Tuned_Hard",
                "threshold_m": th, **m_h_hard
            })

            # Save confusion matrices for primary models
            cm_df = pd.DataFrame(confusion_matrix(y_true, pred_hier_hard, labels=[0, 1, 2]), index=["Act_Dec", "Act_Sta", "Act_Inc"], columns=["Pred_Dec", "Pred_Sta", "Pred_Inc"])
            cm_df.to_csv(CM_OUT / f"cm_hierarchical_hard_{lead_lbl}_{split}.csv")

            # H. Dedicated Significant-Change Binary Event Detector
            p_event = event_detector_cal.predict_proba(X_eval)[:, 1]
            pred_event_binary = (p_event >= 0.30).astype(int)

            ev_tp = int(np.sum((is_event_true == 1) & (pred_event_binary == 1)))
            ev_fp = int(np.sum((is_event_true == 0) & (pred_event_binary == 1)))
            ev_fn = int(np.sum((is_event_true == 1) & (pred_event_binary == 0)))
            ev_tn = int(np.sum((is_event_true == 0) & (pred_event_binary == 0)))

            ev_rec = round(float(ev_tp / max(1, ev_tp + ev_fn) * 100), 2)
            ev_prec = round(float(ev_tp / max(1, ev_tp + ev_fp) * 100), 2)
            ev_f1 = round(float(2 * ev_prec * ev_rec / max(1e-4, ev_prec + ev_rec)), 2)
            pr_auc = round(float(average_precision_score(is_event_true, p_event) * 100), 2)

            event_detector_records.append({
                "network": net, "lead": lead, "lead_label": lead_lbl, "split": split,
                "threshold_m": th, "n": len(y_true), "total_events": int(np.sum(is_event_true)),
                "detected_events": ev_tp, "missed_events": ev_fn, "event_recall": ev_rec,
                "event_precision": ev_prec, "event_f1": ev_f1, "pr_auc": pr_auc
            })

            if lead == 24 and split == "test":
                pr_p, pr_r, _ = precision_recall_curve(is_event_true, p_event)
                pr_curve_data["24h"] = (pr_p, pr_r, pr_auc)

            # I. Multi-Tier Confidence Gating & Missed Event Audit (Hierarchical Hard)
            max_conf = np.max(p_hier_soft, axis=1)
            for tau in [0.0, 0.50, 0.60, 0.70, 0.80]:
                retained_mask = (max_conf >= tau)
                cov = round(float(np.mean(retained_mask) * 100), 2)
                n_ret = int(np.sum(retained_mask))

                if n_ret > 0:
                    y_ret_true = y_true[retained_mask]
                    y_ret_pred = pred_hier_hard[retained_mask]
                    acc_ret = round(float(accuracy_score(y_ret_true, y_ret_pred) * 100), 2)
                    bal_acc_ret = round(float(balanced_accuracy_score(y_ret_true, y_ret_pred) * 100), 2)
                else:
                    acc_ret, bal_acc_ret = np.nan, np.nan

                # Missed events across entire population
                tot_dec = int(np.sum(y_true == 0))
                det_dec = int(np.sum(retained_mask & (y_true == 0) & (pred_hier_hard == 0)))
                miss_dec = tot_dec - det_dec
                miss_dec_rate = round(float(miss_dec / max(1, tot_dec) * 100), 2)

                tot_events = int(np.sum(is_event_true))
                det_events = int(np.sum(retained_mask & (is_event_true == 1) & (pred_hier_hard != 1)))
                miss_events = tot_events - det_events
                miss_event_rate = round(float(miss_events / max(1, tot_events) * 100), 2)

                confidence_gating_records.append({
                    "network": net, "lead": lead, "lead_label": lead_lbl, "split": split,
                    "confidence_threshold": tau, "sample_coverage": cov, "retained_samples": n_ret,
                    "retained_accuracy": acc_ret, "retained_balanced_accuracy": bal_acc_ret,
                    "total_actual_decreasing": tot_dec, "missed_decreasing_count": miss_dec,
                    "missed_decreasing_rate": miss_dec_rate,
                    "total_actual_events": tot_events, "missed_event_count": miss_events,
                    "missed_event_rate": miss_event_rate
                })

            # J. Numerical Regression Models (Persistence + ML)
            pers_residuals = np.abs(actual_deltas)
            pers_mae = round(float(np.mean(pers_residuals)), 4)
            pers_rmse = round(float(np.sqrt(np.mean(pers_residuals ** 2))), 4)
            cov80_pers = round(float(np.mean(pers_residuals <= q80_pers) * 100), 2)
            cov90_pers = round(float(np.mean(pers_residuals <= q90_pers) * 100), 2)

            denom_var = np.var(actual_deltas)
            r2_delta_pers = round(float(1.0 - np.mean(pers_residuals**2) / (denom_var + 1e-6)), 4)

            regression_records.append({
                "network": net, "lead": lead, "lead_label": lead_lbl, "split": split,
                "model": "Persistence", "mae_m": pers_mae, "rmse_m": pers_rmse,
                "r2_delta": r2_delta_pers, "gain_vs_pers_pct": 0.0,
                "coverage_80": cov80_pers, "coverage_90": cov90_pers,
                "interval_width_90_m": round(2 * q90_pers, 4)
            })

            for r_name, r_model in reg_models.items():
                ml_delta_pred = r_model.predict(X_eval)
                ml_residuals = np.abs(actual_deltas - ml_delta_pred)
                ml_mae = round(float(np.mean(ml_residuals)), 4)
                ml_rmse = round(float(np.sqrt(np.mean(ml_residuals ** 2))), 4)
                gain = round(float((pers_mae - ml_mae) / max(1e-4, pers_mae) * 100), 2)
                r2_delta_ml = round(float(1.0 - np.mean(ml_residuals**2) / (denom_var + 1e-6)), 4)
                cov80_ml = round(float(np.mean(ml_residuals <= q80_ml) * 100), 2)
                cov90_ml = round(float(np.mean(ml_residuals <= q90_ml) * 100), 2)

                regression_records.append({
                    "network": net, "lead": lead, "lead_label": lead_lbl, "split": split,
                    "model": r_name, "mae_m": ml_mae, "rmse_m": ml_rmse,
                    "r2_delta": r2_delta_ml, "gain_vs_pers_pct": gain,
                    "coverage_80": cov80_ml, "coverage_90": cov90_ml,
                    "interval_width_90_m": round(2 * q90_ml, 4)
                })

    # Save all benchmark CSVs
    print("\nSaving Phase B4 benchmark metrics...")
    pd.DataFrame(cls_records).to_csv(REPORTS_OUT / "classification_metrics.csv", index=False)
    pd.DataFrame(event_detector_records).to_csv(REPORTS_OUT / "event_detection_metrics.csv", index=False)
    pd.DataFrame(confidence_gating_records).to_csv(REPORTS_OUT / "confidence_gating_audit.csv", index=False)
    pd.DataFrame(regression_records).to_csv(REPORTS_OUT / "regression_metrics.csv", index=False)

    # Generate Precision-Recall Curve Plot (24h Lead)
    if "24h" in pr_curve_data:
        pr_p, pr_r, pr_auc_val = pr_curve_data["24h"]
        plt.figure(figsize=(8, 6))
        plt.plot(pr_r, pr_p, color="#1f77b4", linewidth=2.5, label=f"Dedicated Event Detector (PR-AUC = {pr_auc_val:.2f}%)")
        plt.axhline(y=0.401, color="gray", linestyle="--", label="Event Prevalence Baseline (40.1%)")
        plt.axvline(x=0.85, color="red", linestyle=":", label="85%+ Recall Operating Point")
        plt.xlabel("Recall on Significant Change Events (|Δy| > 0.10 m)", fontsize=11)
        plt.ylabel("Precision on Significant Change Events", fontsize=11)
        plt.title("Precision-Recall Curve: Dedicated Significant-Change Detector (24h Lead)", fontsize=12)
        plt.legend(loc="lower left", fontsize=10)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(PLOTS_OUT / "pr_curve_significant_change_24h.png", dpi=200)
        plt.close()

    # Generate Feature Ablation Bar Chart
    plt.figure(figsize=(10, 6))
    x_idx = np.arange(len(abl_df))
    plt.bar(x_idx - 0.2, abl_df["temporal_balanced_acc"], width=0.4, label="Temporal Balanced Acc (%)", color="#1f77b4")
    plt.bar(x_idx + 0.2, abl_df["spatial_balanced_acc"], width=0.4, label="Held-Station Spatial Balanced Acc (%)", color="#2ca02c")
    plt.xticks(x_idx, [s.replace("Group_", "G").replace("_", "\n") for s in abl_df["ablation_stage"]], fontsize=9)
    plt.ylabel("Balanced Accuracy (%)", fontsize=11)
    plt.title("Feature Ablation Progression: Temporal and Spatial Generalisation", fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(PLOTS_OUT / "feature_ablation_comparison.png", dpi=200)
    plt.close()

    print(f"\nPhase B4 training & evaluation completed in {time.time() - t_start:.2f}s.")
    log_entry(f"PHASE B4 COMPLETED in {time.time() - t_start:.2f}s. All benchmark reports saved.")


if __name__ == "__main__":
    main()
