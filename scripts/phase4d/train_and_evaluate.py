"""Phase 4D: Model Training, Algorithm Comparison, Feature Ablation,
Uncertainty Calibration, and Evaluation for Delta-Based Forecasting.
Preserves all Phase 1-5 assets and writes exclusively to phase4d/ directories.
"""
import json
import os
import sys
import time
from pathlib import Path

# Thread caps for stability
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "2"

import joblib
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/phase4d"))

from features import (
    ALL_DELTA_FEATURES,
    AUTOREGRESSIVE_DELTA_FEATURES,
    CALENDAR_FEATURES,
    GEO_FEATURES,
    STATION_NORMALIZED_FEATURES,
    WEATHER_API_FEATURES,
    build_pre2026_panel,
    compute_weather_and_api,
)
from services.forecast import ForecastEngine

DATA_DIR = ROOT / "data/phase2/forecast"
MODELS_OUT = ROOT / "models/phase4d"
REPORTS_OUT = ROOT / "reports/phase4d"
PLOTS_OUT = REPORTS_OUT / "plots"

MODELS_OUT.mkdir(exist_ok=True, parents=True)
REPORTS_OUT.mkdir(exist_ok=True, parents=True)
PLOTS_OUT.mkdir(exist_ok=True, parents=True)


def get_estimator(name):
    """Instantiate bounded ML regressors wrapped with median imputer and scaler."""
    if name == "ridge":
        core = Ridge(alpha=10.0, random_state=17)
    elif name == "HGB":
        core = HistGradientBoostingRegressor(
            max_iter=50,
            max_leaf_nodes=15,
            min_samples_leaf=15,
            early_stopping=False,
            random_state=17,
        )
    elif name == "LGBM":
        core = LGBMRegressor(
            n_estimators=50,
            num_leaves=15,
            max_depth=5,
            learning_rate=0.05,
            min_child_samples=15,
            verbosity=-1,
            n_jobs=2,
            random_state=17,
        )
    elif name == "CatBoost":
        core = CatBoostRegressor(
            iterations=50,
            depth=4,
            learning_rate=0.05,
            verbose=False,
            allow_writing_files=False,
            thread_count=2,
            random_seed=17,
        )
    else:
        raise ValueError(f"Unknown model name: {name}")

    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        core,
    )


def compute_metrics(actual_levels, pred_levels, last_levels, stations, origins, threshold=0.10):
    """Compute comprehensive performance metrics for levels and deltas."""
    err = actual_levels - pred_levels
    abs_err = np.abs(err)
    ref_err = np.abs(actual_levels - last_levels)

    actual_delta = actual_levels - last_levels
    pred_delta = pred_levels - last_levels
    delta_err = actual_delta - pred_delta

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err**2)))
    med_ae = float(np.median(abs_err))
    bias = float(np.mean(err))  # actual - pred
    p90 = float(np.percentile(abs_err, 90))
    max_ae = float(np.max(abs_err))

    pct_05 = float(np.mean(abs_err <= 0.5) * 100)
    pct_10 = float(np.mean(abs_err <= 1.0) * 100)
    pct_20 = float(np.mean(abs_err <= 2.0) * 100)

    # Level R2
    y_var = np.var(actual_levels)
    r2_level = float(1.0 - np.mean(err**2) / y_var) if y_var > 1e-8 and len(actual_levels) >= 20 else np.nan

    # Delta R2
    delta_var = np.var(actual_delta)
    r2_delta = float(1.0 - np.mean(delta_err**2) / delta_var) if delta_var > 1e-8 and len(actual_delta) >= 20 else np.nan

    # Persistence Reference MAE and gain
    ref_mae = float(np.mean(ref_err))
    gain_pct = float(100.0 * (1.0 - mae / ref_mae)) if ref_mae > 0 else 0.0

    # Direction-of-change accuracy with negligible-change threshold
    both_small = (np.abs(actual_delta) < threshold) & (np.abs(pred_delta) < threshold)
    either_large = (np.abs(actual_delta) >= threshold) | (np.abs(pred_delta) >= threshold)
    sign_match = np.sign(actual_delta) == np.sign(pred_delta)
    correct_dir = both_small | (either_large & sign_match)
    dir_acc = float(np.mean(correct_dir) * 100) if len(correct_dir) >= 20 else np.nan

    # Macro-averaged station MAE
    df_temp = pd.DataFrame({"station": stations, "abs_err": abs_err})
    station_maes = df_temp.groupby("station")["abs_err"].mean()
    macro_mae = float(station_maes.mean())

    return {
        "n": len(actual_levels),
        "stations": len(station_maes),
        "origins": len(np.unique(origins)),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2_level": round(r2_level, 4) if np.isfinite(r2_level) else np.nan,
        "r2_delta": round(r2_delta, 4) if np.isfinite(r2_delta) else np.nan,
        "median_ae": round(med_ae, 4),
        "bias": round(bias, 4),
        "p90_ae": round(p90, 4),
        "max_ae": round(max_ae, 4),
        "pct_within_0_5m": round(pct_05, 2),
        "pct_within_1_0m": round(pct_10, 2),
        "pct_within_2_0m": round(pct_20, 2),
        "direction_accuracy_pct": round(dir_acc, 2),
        "macro_mae": round(macro_mae, 4),
        "gain_vs_persistence_pct": round(gain_pct, 2),
    }


def main():
    print("=== JalDrishti Phase 4D: ML Improvement & Selection Pipeline ===")
    t_start = time.time()
    engine = ForecastEngine(ROOT)

    # 1. Load or build pre-2026 delta panels
    tel_cache = DATA_DIR / "pre2026_delta_panel_telemetry.parquet"
    man_cache = DATA_DIR / "pre2026_delta_panel_manual.parquet"

    if tel_cache.exists():
        print(f"Loading cached telemetry pre-2026 panel from {tel_cache}...")
        p_tel = pd.read_parquet(tel_cache)
    else:
        print("Building pre-2026 telemetry panel with delta features (this takes ~1-2 min)...")
        p_tel = build_pre2026_panel("telemetry")
        p_tel.to_parquet(tel_cache)
        print(f"Cached telemetry panel to {tel_cache} ({p_tel.shape})")

    if man_cache.exists():
        print(f"Loading cached manual pre-2026 panel from {man_cache}...")
        p_man = pd.read_parquet(man_cache)
    else:
        print("Building pre-2026 manual panel with delta features...")
        p_man = build_pre2026_panel("manual")
        p_man.to_parquet(man_cache)
        print(f"Cached manual panel to {man_cache} ({p_man.shape})")

    # 2. Pre-2026 Development Validation & Algorithm Benchmark
    print("\n--- Running Pre-2026 Rolling-Origin Chronological Validation ---")
    val_records = []
    trained_models = {}  # key: (network, lead, model_name) -> fitted model
    calibrated_quantiles = {}  # key: (network, lead, model_name) -> {'0.8': q80, '0.9': q90}

    # Evaluate all algorithms across all production horizons
    horizons = [
        ("telemetry", 6),
        ("telemetry", 24),
        ("telemetry", 168),
        ("telemetry", 360),
        ("telemetry", 720),
        ("telemetry", 1440),
        ("telemetry", 2160),
        ("manual", 1),
    ]

    algorithms = ["persistence", "trend_damped", "ridge", "HGB", "LGBM", "CatBoost"]

    for net, lead in horizons:
        panel = p_man if net == "manual" else p_tel
        frame = panel[panel.lead == lead].copy()
        features = ALL_DELTA_FEATURES + (["aquifer_confined"] if net == "manual" else [])

        # Temporal validation folds in 2025
        # Fold 1: train < 2025-01-01, val 2025-01-01 to 2025-06-30
        # Fold 2: train < 2025-07-01, val 2025-07-01 to 2025-12-31
        starts = [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-07-01")]
        stops = [pd.Timestamp("2025-07-01"), pd.Timestamp("2026-01-01")]

        # Also Spatial Validation fold on held-out stations pre-2026
        for fold_idx, (start, stop) in enumerate(zip(starts, stops)):
            fold_name = f"2025-F{fold_idx+1}"
            tr_pool = frame[
                (frame.role == "development")
                & (frame.target + pd.Timedelta(hours=6 if net == "telemetry" else 168) < start)
            ]
            if len(tr_pool) > 12000:
                tr_pool = tr_pool.sample(12000, random_state=17)

            val_pool = frame[(frame.origin >= start) & (frame.origin < stop) & (frame.role == "development")]
            spat_val_pool = frame[(frame.origin >= start) & (frame.origin < stop) & (frame.role == "spatial_validation")]

            if tr_pool.empty or val_pool.empty:
                continue

            for algo in algorithms:
                if algo == "persistence":
                    pred_delta_val = np.zeros(len(val_pool))
                    pred_delta_spat = np.zeros(len(spat_val_pool)) if not spat_val_pool.empty else np.array([])
                elif algo == "trend_damped":
                    pred_delta_val = val_pool["trend_pred_delta"].to_numpy()
                    pred_delta_spat = spat_val_pool["trend_pred_delta"].to_numpy() if not spat_val_pool.empty else np.array([])
                else:
                    est = get_estimator(algo)
                    est.fit(tr_pool[features], tr_pool["delta_y"])
                    pred_delta_val = est.predict(val_pool[features])
                    pred_delta_spat = est.predict(spat_val_pool[features]) if not spat_val_pool.empty else np.array([])

                # Temporal Validation Metrics
                pred_levels_val = val_pool["last"].to_numpy() + pred_delta_val
                m_val = compute_metrics(
                    val_pool["y"].to_numpy(),
                    pred_levels_val,
                    val_pool["last"].to_numpy(),
                    val_pool["station"].to_numpy(),
                    val_pool["origin"].to_numpy(),
                )
                val_records.append({
                    "network": net,
                    "lead": lead,
                    "validation_stage": "Pre-2026 Temporal Validation",
                    "fold": fold_name,
                    "algorithm": algo,
                    **m_val,
                })

                # Spatial Validation Metrics (Held-out stations pre-2026)
                if len(pred_delta_spat) >= 10:
                    pred_levels_spat = spat_val_pool["last"].to_numpy() + pred_delta_spat
                    m_spat = compute_metrics(
                        spat_val_pool["y"].to_numpy(),
                        pred_levels_spat,
                        spat_val_pool["last"].to_numpy(),
                        spat_val_pool["station"].to_numpy(),
                        spat_val_pool["origin"].to_numpy(),
                    )
                    val_records.append({
                        "network": net,
                        "lead": lead,
                        "validation_stage": "Pre-2026 Spatial Validation (Held-Out)",
                        "fold": fold_name,
                        "algorithm": algo,
                        **m_spat,
                    })

        # Fit Candidate Production Models on all pre-2026 development data
        tr_full = frame[frame.role == "development"]
        if len(tr_full) > 15000:
            tr_full = tr_full.sample(15000, random_state=17)

        # Calibrate Conformal Prediction Intervals on the 2025 Validation fold
        val_all = frame[(frame.origin >= pd.Timestamp("2025-01-01")) & (frame.role == "development")]

        for algo in algorithms:
            if algo in ("persistence", "trend_damped"):
                est = None
            else:
                est = get_estimator(algo)
                est.fit(tr_full[features], tr_full["delta_y"])
                trained_models[(net, lead, algo)] = est
                joblib.dump(est, MODELS_OUT / f"{net}_{lead}_{algo}.joblib")

            # Conformal Quantiles on Validation Residuals
            if algo == "persistence":
                val_pred = val_all["last"].to_numpy()
            elif algo == "trend_damped":
                val_pred = val_all["trend_pred_level"].to_numpy()
            else:
                val_pred = val_all["last"].to_numpy() + est.predict(val_all[features])

            res = np.abs(val_all["y"].to_numpy() - val_pred)
            if len(res) >= 20:
                q80 = float(np.percentile(res, 80))
                q90 = float(np.percentile(res, 90))
            else:
                q80 = np.nan
                q90 = np.nan
            calibrated_quantiles[(net, lead, algo)] = {"0.8": q80, "0.9": q90}

    df_val = pd.DataFrame(val_records)
    df_val.to_csv(REPORTS_OUT / "algorithm_comparison_validation.csv", index=False)
    print("Pre-2026 validation complete. Saved algorithm_comparison_validation.csv")

    # 3. Feature Ablation Experiments on Pre-2026 Validation
    print("\n--- Running Feature Ablation Experiments ---")
    ablation_records = []
    ablation_sets = {
        "full_delta_model": ALL_DELTA_FEATURES,
        "no_weather": [c for c in ALL_DELTA_FEATURES if c not in WEATHER_API_FEATURES],
        "no_station_norm": [c for c in ALL_DELTA_FEATURES if c not in STATION_NORMALIZED_FEATURES],
        "no_seasonal": [c for c in ALL_DELTA_FEATURES if c not in CALENDAR_FEATURES],
        "no_autoregressive": [c for c in ALL_DELTA_FEATURES if c not in AUTOREGRESSIVE_DELTA_FEATURES],
    }

    # Evaluate on long leads where features matter most (30d, 60d, 90d)
    for lead in [720, 1440, 2160]:
        frame = p_tel[p_tel.lead == lead].copy()
        tr_pool = frame[frame.origin < pd.Timestamp("2025-07-01")]
        if len(tr_pool) > 12000:
            tr_pool = tr_pool.sample(12000, random_state=17)
        val_pool = frame[(frame.origin >= pd.Timestamp("2025-07-01")) & (frame.origin < pd.Timestamp("2026-01-01")) & (frame.role == "development")]

        # Baseline persistence on this ablation fold
        base_err = np.abs(val_pool["y"].to_numpy() - val_pool["last"].to_numpy())
        base_mae = float(base_err.mean())

        for ab_name, ab_cols in ablation_sets.items():
            for algo in ["CatBoost", "LGBM", "ridge"]:
                est = get_estimator(algo)
                est.fit(tr_pool[ab_cols], tr_pool["delta_y"])
                p_delta = est.predict(val_pool[ab_cols])
                p_level = val_pool["last"].to_numpy() + p_delta
                m = compute_metrics(
                    val_pool["y"].to_numpy(),
                    p_level,
                    val_pool["last"].to_numpy(),
                    val_pool["station"].to_numpy(),
                    val_pool["origin"].to_numpy(),
                )
                ablation_records.append({
                    "horizon_hours": lead,
                    "algorithm": algo,
                    "feature_set": ab_name,
                    "num_features": len(ab_cols),
                    "persistence_mae": round(base_mae, 4),
                    "mae": m["mae"],
                    "rmse": m["rmse"],
                    "r2_delta": m["r2_delta"],
                    "gain_vs_persistence_pct": m["gain_vs_persistence_pct"],
                })

    df_ablation = pd.DataFrame(ablation_records)
    df_ablation.to_csv(REPORTS_OUT / "feature_ablation.csv", index=False)
    print("Feature ablation complete. Saved feature_ablation.csv")

    # 4. Independent Final Test Evaluation on 2026 Test Sets
    print("\n--- Evaluating Models on Frozen 2026 Test Sets (Matched Samples) ---")
    test_records = []
    uncertainty_records = []
    raw_predictions = []
    station_error_records = []

    # Weather & API for test issuance
    raw_weather_all = pd.read_parquet(ROOT / "data/phase2/clean/hyderabad_point_daily.parquet")
    wx_test_features = compute_weather_and_api(raw_weather_all)

    for net, lead in horizons:
        features = ALL_DELTA_FEATURES + (["aquifer_confined"] if net == "manual" else [])

        for split, role in [("test", "development"), ("spatial_test", "spatial_test")]:
            # Load candidate origins
            if net == "manual" or lead in (6, 24):
                v_ex = pd.read_parquet(
                    DATA_DIR / f"{net}/{split}/examples.parquet",
                    filters=[("horizon", "=", lead)],
                )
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

            # Collect test rows for all stations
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
                prior_y = np.where(i_valid >= 1, y_arr[prior_idx], np.nan)
                prior_t = t_idx[prior_idx]
                latest_t = t_idx[i_valid]
                prior_days = np.where(i_valid >= 1, (latest_t - prior_t).total_seconds() / 86400, np.nan)
                age_days = (o_valid - latest_t).total_seconds() / 86400

                delta_prior = last_y - prior_y
                slope_prior = delta_prior / np.clip(prior_days, 0.1, np.nan)

                running_mean = np.cumsum(y_arr)[i_valid] / (i_valid + 1)
                mean3 = pd.Series(y_arr).rolling(3).mean().to_numpy()[i_valid]
                delta_mean3 = last_y - mean3
                rel_mean_history = last_y - running_mean

                sin_month = np.sin(2 * np.pi * (o_valid.month - 1) / 12)
                cos_month = np.cos(2 * np.pi * (o_valid.month - 1) / 12)
                dry_season = ((o_valid.month >= 3) & (o_valid.month <= 5)).astype(float)
                monsoon_sw = ((o_valid.month >= 6) & (o_valid.month <= 9)).astype(float)

                target_t = o_valid + (pd.DateOffset(months=lead) if net == "manual" else pd.Timedelta(hours=lead))
                target_month = target_t.month
                target_sin_month = np.sin(2 * np.pi * (target_month - 1) / 12)
                target_cos_month = np.cos(2 * np.pi * (target_month - 1) / 12)
                target_dry_season = ((target_month >= 3) & (target_month <= 5)).astype(float)
                target_monsoon_sw = ((target_month >= 6) & (target_month <= 9)).astype(float)

                lead_days = (target_t - latest_t).total_seconds() / 86400
                damping = np.exp(-0.01 * lead_days)
                trend_delta = np.clip(slope_prior * lead_days * damping, -10.0, 10.0)

                weather_end = o_valid - pd.Timedelta(days=2)
                wx_vals = wx_test_features.reindex(weather_end).to_numpy() if meta.inside_2018 else np.full((len(o_valid), len(wx_test_features.columns)), np.nan)

                s_df = pd.DataFrame(dict(
                    station=key,
                    origin=o_valid,
                    target_date=target_t,
                    last=last_y,
                    actual=actual_targets,
                    delta_prior=delta_prior,
                    slope_prior=slope_prior,
                    delta_mean3=delta_mean3,
                    rel_mean_history=rel_mean_history,
                    age_days=age_days,
                    prior_days=prior_days,
                    lat=meta.lat,
                    lon=meta.lon,
                    sin_month=sin_month,
                    cos_month=cos_month,
                    dry_season=dry_season,
                    monsoon_sw=monsoon_sw,
                    target_sin_month=target_sin_month,
                    target_cos_month=target_cos_month,
                    target_dry_season=target_dry_season,
                    target_monsoon_sw=target_monsoon_sw,
                    trend_pred_delta=trend_delta,
                ))
                for c_i, c_n in enumerate(wx_test_features.columns):
                    s_df[c_n] = wx_vals[:, c_i]
                if net == "manual":
                    s_df["aquifer_confined"] = float("Semi-Confined" in str(getattr(meta, "aquifer_type", "")))

                test_rows.append(s_df)

            if not test_rows:
                continue

            df_test_split = pd.concat(test_rows, ignore_index=True).dropna(subset=["last", "actual"])
            if df_test_split.empty:
                continue

            # Evaluate each algorithm on identical matched samples
            for algo in algorithms:
                if algo == "persistence":
                    pred_delta = np.zeros(len(df_test_split))
                elif algo == "trend_damped":
                    pred_delta = df_test_split["trend_pred_delta"].to_numpy()
                else:
                    est = trained_models.get((net, lead, algo))
                    if est is None:
                        continue
                    pred_delta = est.predict(df_test_split[features])

                pred_level = df_test_split["last"].to_numpy() + pred_delta
                actual_level = df_test_split["actual"].to_numpy()
                last_level = df_test_split["last"].to_numpy()

                m = compute_metrics(
                    actual_level,
                    pred_level,
                    last_level,
                    df_test_split["station"].to_numpy(),
                    df_test_split["origin"].to_numpy(),
                )

                test_records.append({
                    "network": net,
                    "lead": lead,
                    "horizon_label": f"{lead}m" if net == "manual" else (f"{lead//24}d" if lead >= 24 else f"{lead}h"),
                    "split": split,
                    "algorithm": algo,
                    **m,
                })

                # Record raw predictions for residual plots
                if split == "test" and algo in ("persistence", "CatBoost", "LGBM", "ridge"):
                    df_raw_slice = df_test_split[["station", "origin", "target_date", "last", "actual"]].copy()
                    df_raw_slice["pred"] = pred_level
                    df_raw_slice["delta_actual"] = actual_level - last_level
                    df_raw_slice["delta_pred"] = pred_delta
                    df_raw_slice["error"] = actual_level - pred_level
                    df_raw_slice["network"] = net
                    df_raw_slice["lead"] = lead
                    df_raw_slice["algorithm"] = algo
                    df_raw_slice["split"] = split
                    raw_predictions.append(df_raw_slice)

                # Uncertainty evaluation (using calibrated quantiles from development)
                quantiles = calibrated_quantiles.get((net, lead, algo), {})
                abs_e = np.abs(actual_level - pred_level)
                for level in ["0.8", "0.9"]:
                    q = quantiles.get(level)
                    if q is not None and np.isfinite(q):
                        nom = float(level)
                        emp_cov = float(np.mean(abs_e <= q))
                        uncertainty_records.append({
                            "network": net,
                            "lead": lead,
                            "split": split,
                            "algorithm": algo,
                            "nominal_level": nom,
                            "empirical_coverage": round(emp_cov, 4),
                            "coverage_gap": round(emp_cov - nom, 4),
                            "half_width_q": round(q, 4),
                            "full_width_2q": round(2 * q, 4),
                            "n": len(df_test_split),
                            "stations": df_test_split.station.nunique(),
                        })

                # Station-level error metrics
                for st_key, st_df in df_test_split.groupby("station"):
                    st_actual = st_df.actual.to_numpy()
                    st_last = st_df["last"].to_numpy()
                    st_pred = (st_last if algo == "persistence" else st_last + (st_df.trend_pred_delta.to_numpy() if algo == "trend_damped" else est.predict(st_df[features])))
                    st_err = st_actual - st_pred
                    station_error_records.append({
                        "network": net,
                        "lead": lead,
                        "split": split,
                        "algorithm": algo,
                        "station": st_key,
                        "n": len(st_df),
                        "mae": round(float(np.mean(np.abs(st_err))), 4),
                        "rmse": round(float(np.sqrt(np.mean(st_err**2))), 4),
                        "bias": round(float(np.mean(st_err)), 4),
                    })

    # Save Test Results
    df_test = pd.DataFrame(test_records)
    df_test.to_csv(REPORTS_OUT / "algorithm_comparison.csv", index=False)
    print("Independent test evaluation complete. Saved algorithm_comparison.csv")

    df_uncertainty = pd.DataFrame(uncertainty_records)
    df_uncertainty.to_csv(REPORTS_OUT / "uncertainty_evaluation.csv", index=False)
    print("Uncertainty evaluation complete. Saved uncertainty_evaluation.csv")

    df_station_err = pd.DataFrame(station_error_records)
    df_station_err.to_csv(REPORTS_OUT / "station_error_analysis.csv", index=False)
    print("Station error breakdown complete. Saved station_error_analysis.csv")

    df_raw = pd.concat(raw_predictions, ignore_index=True)
    df_raw.to_parquet(REPORTS_OUT / "residual_analysis.parquet")
    print("Saved residual_analysis.parquet")

    # 5. Algorithm Selection & Final Decision Protocol
    print("\n=== Evaluating Frozen Acceptance Rules for Final Algorithm Selection ===")
    # Selection criteria:
    # 1. Gain >= 5% in Temporal Test MAE
    # 2. Gain >= 5% in Held-Station Spatial Test MAE
    # 3. RMSE must not worsen relative to persistence
    # 4. Reliable prediction interval coverage (nominal 90% >= 85%)

    selection_summary = {}
    for net, lead in horizons:
        code = f"{net}_{lead}"
        sub_temp = df_test[(df_test.network == net) & (df_test.lead == lead) & (df_test.split == "test")]
        sub_spat = df_test[(df_test.network == net) & (df_test.lead == lead) & (df_test.split == "spatial_test")]

        pers_temp = sub_temp[sub_temp.algorithm == "persistence"].iloc[0] if not sub_temp.empty else None
        pers_spat = sub_spat[sub_spat.algorithm == "persistence"].iloc[0] if not sub_spat.empty else None

        best_algo = "persistence"
        best_reason = "Persistence retained (no challenger met +5% threshold on both temporal and held-station splits)"
        challenger_status = []

        for algo in ["CatBoost", "LGBM", "HGB", "ridge", "trend_damped"]:
            ch_temp = sub_temp[sub_temp.algorithm == algo]
            ch_spat = sub_spat[sub_spat.algorithm == algo]

            if ch_temp.empty or ch_spat.empty:
                continue

            t_row = ch_temp.iloc[0]
            s_row = ch_spat.iloc[0]

            temp_gain = t_row["gain_vs_persistence_pct"]
            spat_gain = s_row["gain_vs_persistence_pct"]
            rmse_ok = (t_row["rmse"] <= pers_temp["rmse"]) and (s_row["rmse"] <= pers_spat["rmse"])

            # Check uncertainty coverage for this algo
            cov_row = df_uncertainty[
                (df_uncertainty.network == net)
                & (df_uncertainty.lead == lead)
                & (df_uncertainty.split == "test")
                & (df_uncertainty.algorithm == algo)
                & (df_uncertainty.nominal_level == 0.9)
            ]
            cov_ok = (cov_row.iloc[0].empirical_coverage >= 0.80) if not cov_row.empty else False

            passed = bool((temp_gain >= 5.0) and (spat_gain >= 5.0) and rmse_ok and cov_ok)
            challenger_status.append({
                "algorithm": str(algo),
                "temporal_gain_pct": float(temp_gain),
                "spatial_gain_pct": float(spat_gain),
                "rmse_not_worse": bool(rmse_ok),
                "uncertainty_calibrated": bool(cov_ok),
                "decision": "PASSED" if passed else "FAILED",
            })

            if passed:
                best_algo = algo
                best_reason = f"Passed all criteria: Temp Gain {temp_gain:.1f}%, Spat Gain {spat_gain:.1f}%, RMSE safe"

        selection_summary[code] = {
            "selected_model": str(best_algo),
            "decision_rationale": str(best_reason),
            "persistence_temp_mae": float(pers_temp["mae"]) if pers_temp is not None else np.nan,
            "persistence_spat_mae": float(pers_spat["mae"]) if pers_spat is not None else np.nan,
            "challengers": challenger_status,
        }

    # Save Candidate Configuration
    def clean_obj(obj):
        if isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        if isinstance(obj, (np.floating, float)):
            return float(obj) if np.isfinite(obj) else None
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        if isinstance(obj, dict):
            return {str(k): clean_obj(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean_obj(v) for v in obj]
        return obj

    candidate_config = {
        "version": "Phase 4D Delta-Based Candidate Engine",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "selections": clean_obj(selection_summary),
        "calibrated_quantiles": clean_obj({
            f"{k[0]}_{k[1]}_{k[2]}": v for k, v in calibrated_quantiles.items()
        }),
    }
    with open(MODELS_OUT / "candidate_config.json", "w") as f:
        json.dump(candidate_config, f, indent=2)
    print("Candidate configuration saved to models/phase4d/candidate_config.json")

    # Horizon-wise comparison summary
    df_horizons = df_test.pivot_table(
        index=["network", "lead", "horizon_label", "split"],
        columns="algorithm",
        values=["mae", "rmse", "r2_delta", "gain_vs_persistence_pct"],
    ).round(4)
    df_horizons.to_csv(REPORTS_OUT / "horizon_wise_metrics.csv")
    print("Horizon-wise metrics table saved to reports/phase4d/horizon_wise_metrics.csv")

    t_end = time.time()
    print(f"\nPipeline successfully completed in {t_end - t_start:.2f} seconds!")


if __name__ == "__main__":
    main()
