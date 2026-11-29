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
    global REPORTS_OUT
    engine = ForecastEngine(ROOT)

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

    algorithms = [
        "persistence", "trend_damped",
        "ridge", "HGB", "LGBM", "CatBoost"
    ]

    trained_models = {}
    calibrated_quantiles = {}

    config = json.loads(
        (MODELS_OUT / "candidate_config.json")
        .read_text()
    )

    for net, lead in horizons:
        for algo in algorithms:
            key = (net, lead, algo)

            if algo not in ("persistence", "trend_damped"):
                path = MODELS_OUT / f"{net}_{lead}_{algo}.joblib"
                trained_models[key] = joblib.load(path)

            calibrated_quantiles[key] = (
                config["calibrated_quantiles"].get(
                    f"{net}_{lead}_{algo}", {}
                )
            )

    print("Loaded all 32 existing trained models.")
    print("No retraining will be performed.")


    REPORTS_OUT = ROOT / "reports/independent_recovery"
    REPORTS_OUT.mkdir(parents=True, exist_ok=True)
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
            print(f"Evaluating {net} {lead} {split}", flush=True)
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
                if True:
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



if __name__ == "__main__":
    main()
