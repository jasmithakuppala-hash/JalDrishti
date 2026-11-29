"""
scripts/phase_b5/features_b5.py
Phase B5 Advanced Spatiotemporal Feature Engineering Pipeline for JalDrishti.

Integrates:
1. Complete Telangana Statewide Monitoring Network (CGWB + TGWWD).
2. Spatiotemporal Cross-Station Features (Distance-weighted neighbour deltas, regional concordance, drawdown/recharge intensity).
3. Multi-Scale Historical Sequence Windows (24h, 3d, 7d, 14d, 30d).
4. Diurnal Harmonics & Peak Midday Extraction Proxies.
5. Station-Invariant Normalisation & Data Quality Reliability Filters.

Strict temporal causality: all features use exclusively data observed at or before (origin - delay).
Zero spatial leakage: all cross-station neighbours are strictly development stations.
"""

import json
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
END = pd.Timestamp("2026-01-01")
LEADS = {"manual": [1, 2, 3], "telemetry": [6, 24, 168, 360, 720, 1440, 2160]}
DELAYS = {"manual": [7 * 24], "telemetry": [6]}

THRESHOLDS = {
    "telemetry": {6: 0.05, 24: 0.10, 168: 0.25, 360: 0.50, 720: 0.75, 1440: 1.00, 2160: 1.50},
    "manual": {1: 0.50, 2: 0.75, 3: 1.00},
}

FEATURE_GROUPS_B5 = {
    "spatiotemporal": [
        "spatial_nbr_mean_delta24", "spatial_nbr_concordance",
        "regional_drawdown_intensity", "regional_recharge_intensity",
        "spatial_nbr_mean_volatility"
    ],
    "multiscale_windows": [
        "trend_3d", "trend_7d", "trend_14d", "trend_30d"
    ],
    "data_quality": [
        "stuck_streak", "is_sensor_jump", "resolution_step_ratio",
        "near_envelope_bound", "local_snr"
    ],
    "temporal_diurnal": [
        "hour_sin", "hour_cos", "is_peak_pumping_hour", "is_recovery_hour",
        "same_hour_day_delta", "same_hour_week_delta", "diurnal_range_24h",
        "multiscale_trend_ratio", "fixed_slope_prior"
    ],
    "station_invariant": [
        "station_quantile_position", "robust_z_mad", "station_depth_anomaly_ratio"
    ],
    "multiscale_momentum": [
        "delta_prior", "delta_prior2", "delta_prior3", "accel_prior", "accel_prior3",
        "slope_prior", "delta_mean3", "trend_spread", "ema_crossover_signal",
        "trend_reversal_flag", "direction_streak"
    ],
    "volatility_regimes": [
        "rolling_std5", "rolling_std20", "volatility_regime_ratio",
        "rolling_median_diff", "rolling_mad5"
    ],
    "station_normalized": [
        "rel_mean_history", "running_z_score", "seasonal_anomaly",
        "station_depth_range", "station_cluster"
    ],
    "calendar_seasonality": [
        "sin_month", "cos_month", "day_of_year_sin", "day_of_year_cos",
        "target_sin_month", "target_cos_month",
        "monsoon_sw", "post_monsoon", "dry_season",
        "target_monsoon_sw", "target_dry_season"
    ],
    "weather_climate": [
        "rain3", "rain7", "rain14", "rain30", "rain60", "rain90",
        "api30", "api90", "rain_lag3", "rain_lag7", "rain_lag14", "rain_lag30",
        "dry_spell_days", "temp7", "temp30", "et7", "et30"
    ],
    "freshness_missingness": [
        "age_days", "prior_days", "is_sparse_history", "days_since_significant_change"
    ],
    "geography": [
        "lat", "lon"
    ]
}

ALL_PHASE_B5_FEATURES = (
    FEATURE_GROUPS_B5["spatiotemporal"]
    + FEATURE_GROUPS_B5["multiscale_windows"]
    + FEATURE_GROUPS_B5["data_quality"]
    + FEATURE_GROUPS_B5["temporal_diurnal"]
    + FEATURE_GROUPS_B5["station_invariant"]
    + FEATURE_GROUPS_B5["multiscale_momentum"]
    + FEATURE_GROUPS_B5["volatility_regimes"]
    + FEATURE_GROUPS_B5["station_normalized"]
    + FEATURE_GROUPS_B5["calendar_seasonality"]
    + FEATURE_GROUPS_B5["weather_climate"]
    + FEATURE_GROUPS_B5["freshness_missingness"]
    + FEATURE_GROUPS_B5["geography"]
)


def compute_enriched_weather_b5(weather_df):
    """Compute comprehensive cumulative, antecedent, lagged, and dry-spell weather indicators."""
    wx = weather_df.copy().sort_values("day").set_index("day")
    p = wx["rain_mm"].fillna(0.0)

    w30 = 0.90 ** np.arange(30)
    w90 = 0.95 ** np.arange(90)
    api30 = p.rolling(30).apply(lambda s: np.dot(s[::-1], w30), raw=True)
    api90 = p.rolling(90).apply(lambda s: np.dot(s[::-1], w90), raw=True)

    dry = (p < 1.0).astype(int)
    dry_spell = dry.groupby((~dry.astype(bool)).cumsum()).cumsum()

    out = pd.DataFrame(index=wx.index)
    out["rain3"] = p.rolling(3).sum()
    out["rain7"] = p.rolling(7).sum()
    out["rain14"] = p.rolling(14).sum()
    out["rain30"] = p.rolling(30).sum()
    out["rain60"] = p.rolling(60).sum()
    out["rain90"] = p.rolling(90).sum()
    out["api30"] = api30
    out["api90"] = api90
    out["rain_lag3"] = p.shift(3)
    out["rain_lag7"] = p.shift(7)
    out["rain_lag14"] = p.shift(14)
    out["rain_lag30"] = p.shift(30)
    out["dry_spell_days"] = dry_spell
    out["temp7"] = ((wx["tmin_c"] + wx["tmax_c"]) / 2).rolling(7).mean()
    out["temp30"] = ((wx["tmin_c"] + wx["tmax_c"]) / 2).rolling(30).mean()
    out["et7"] = wx["et0_mm"].rolling(7).sum()
    out["et30"] = wx["et0_mm"].rolling(30).sum()
    return out


def compute_stuck_streaks(y_arr):
    n = len(y_arr)
    streaks = np.zeros(n, dtype=float)
    if n <= 1:
        return streaks
    diffs = np.abs(np.diff(y_arr)) < 1e-4
    curr = 0
    for idx in range(1, n):
        if diffs[idx - 1]:
            curr = min(10.0, curr + 1.0)
        else:
            curr = 0.0
        streaks[idx] = curr
    return streaks


def build_phase_b5_panel(network="telemetry"):
    """Build complete pre-2026 training panel exploiting statewide Telangana groundwater observations."""
    print(f"Building complete pre-2026 {network} panel for Phase B5...")
    manual = network == "manual"
    reg = pd.read_csv(ROOT / "reports/phase2/verified_station_register.csv")
    # Quarantining spatial test stations strictly for independent evaluation
    reg = reg[(reg.network == network) & reg.station_role.ne("spatial_test")]
    path = (ROOT / f"data/phase2/clean/{network}/*.parquet").as_posix()
    flags = (ROOT / f"reports/phase2/{network}_step_review.parquet").as_posix()
    col = "depth_mbgl" if manual else "sensor_level_m"
    grid = "" if manual else "and minute(observed_at)=0 and hour(observed_at)%6=0"

    db = duckdb.connect()
    db.register("reg", reg[["station_key"]])
    obs = db.sql(f"""
        select c.station_key, c.observed_at, c.{col} as y
        from '{path}' c
        join reg using(station_key)
        where observed_at < '2026-01-01' {grid}
          and not exists (
              select 1 from '{flags}' f
              where f.station_key=c.station_key and f.observed_at=c.observed_at
          )
        order by station_key, observed_at
    """).df()
    db.close()

    print(f"Loaded {len(obs):,} pre-2026 {network} observations across {obs['station_key'].nunique()} stations.")

    raw_weather = pd.read_parquet(ROOT / "data/phase2/clean/hyderabad_point_daily.parquet", filters=[("day", "<", END)])
    wx_features = compute_enriched_weather_b5(raw_weather)

    # Load station profiles
    with open(ROOT / "reports/phase_b4/station_profiles.json", "r") as f:
        station_profiles = json.load(f)

    # Load spatiotemporal graph
    with open(ROOT / "reports/phase_b5/station_relationship_graph.json", "r") as f:
        spatio_graph = json.load(f)

    # Pre-index station histories for rapid cross-station neighbour lookup
    station_hist_dict = {}
    for skey, g_sub in obs.groupby("station_key"):
        station_hist_dict[skey] = (pd.DatetimeIndex(g_sub.observed_at).as_unit("ns"), g_sub.y.to_numpy())

    parts = []
    reg = reg.set_index("station_key")

    for key, g in obs.groupby("station_key", sort=False):
        meta = reg.loc[key] if key in reg.index else None
        if meta is None:
            continue
        prof = station_profiles.get(key, {"p05": 0.0, "p95": 1.0, "p50": 0.5, "range": 1.0, "resolution": 0.01, "month_means": {}})
        t = pd.DatetimeIndex(g.observed_at).as_unit("ns")
        y = g.y.to_numpy()
        periods = t.to_period("M").to_timestamp() if manual else t
        if not periods.is_unique:
            continue
        origins = pd.date_range(periods.min().normalize(), periods.max().normalize(), freq="MS" if manual else "W-MON")
        if not len(origins):
            continue

        stuck_arr = compute_stuck_streaks(y)

        # Precompute rolling series
        y_series = pd.Series(y, index=t)
        rolling_mean3 = y_series.rolling(3).mean().to_numpy()
        rolling_std5 = y_series.rolling(5).std().fillna(0.0).to_numpy()
        rolling_std20 = y_series.rolling(20).std().fillna(0.0).to_numpy()
        rolling_med5 = y_series.rolling(5).median().to_numpy()
        rolling_mad5 = y_series.rolling(5).apply(lambda s: np.median(np.abs(s - np.median(s))), raw=True).fillna(0.0).to_numpy()

        ewma_fast = y_series.ewm(span=3).mean().to_numpy()
        ewma_slow = y_series.ewm(span=12).mean().to_numpy()

        # Multi-scale windows (3d, 7d, 14d, 30d)
        idx_3d = np.maximum(0, np.arange(len(y)) - (12 if not manual else 1))
        idx_7d = np.maximum(0, np.arange(len(y)) - (28 if not manual else 2))
        idx_14d = np.maximum(0, np.arange(len(y)) - (56 if not manual else 3))
        idx_30d = np.maximum(0, np.arange(len(y)) - (120 if not manual else 4))

        trend_3d_arr = y - y[idx_3d]
        trend_7d_arr = y - y[idx_7d]
        trend_14d_arr = y - y[idx_14d]
        trend_30d_arr = y - y[idx_30d]

        for delay in DELAYS[network]:
            i = t.searchsorted(origins - pd.Timedelta(hours=delay), side="right") - 1
            valid = (i >= 0)
            o = origins[valid]
            i = i[valid]
            if not len(o):
                continue

            last_y = y[i]
            prior_idx = (i - 1).clip(0)
            prior2_idx = (i - 2).clip(0)
            prior3_idx = (i - 3).clip(0)

            prior_y = np.where(i >= 1, y[prior_idx], np.nan)
            prior2_y = np.where(i >= 2, y[prior2_idx], np.nan)
            prior3_y = np.where(i >= 3, y[prior3_idx], np.nan)

            prior_t = t[prior_idx]
            latest_t = t[i]
            prior_days = np.where(i >= 1, (latest_t - prior_t).total_seconds() / 86400, np.nan)
            age_days = (o - latest_t).total_seconds() / 86400

            delta_prior = last_y - prior_y
            delta_prior2 = prior_y - prior2_y
            delta_prior3 = prior2_y - prior3_y
            accel_prior = delta_prior - delta_prior2
            accel_prior3 = delta_prior - delta_prior3

            safe_prior_days = np.maximum(np.nan_to_num(prior_days, nan=1.0), 0.1)
            slope_prior = delta_prior / safe_prior_days
            fixed_slope_prior = np.nan_to_num(slope_prior, nan=0.0)

            delta_mean3 = last_y - rolling_mean3[i]
            trend_spread = ewma_fast[i] - ewma_slow[i]
            ema_crossover = np.sign(trend_spread)
            trend_reversal = ((delta_prior * delta_prior2) < 0).astype(float)
            rolling_median_diff = last_y - rolling_med5[i]

            std5 = rolling_std5[i]
            std20 = rolling_std20[i]
            vol_ratio = std5 / (std20 + 1e-4)
            direction_streak = np.sign(delta_prior)

            running_mean = np.cumsum(y)[i] / (i + 1)
            running_var = np.maximum(0.0, np.cumsum(y**2)[i] / (i + 1) - running_mean**2)
            running_std = np.sqrt(running_var)
            rel_mean_history = last_y - running_mean
            running_z_score = np.where(running_std > 1e-4, rel_mean_history / (running_std + 1e-4), 0.0)
            seasonal_anomaly = last_y - running_mean

            # Data Quality
            stuck_streak = stuck_arr[i]
            mad5_val = rolling_mad5[i]
            is_sensor_jump = (np.abs(delta_prior) > (3.0 * (mad5_val + 0.05))).astype(float)
            res_val = prof["resolution"]
            resolution_step_ratio = np.clip(np.abs(delta_prior) / (res_val + 1e-4), 0.0, 50.0)
            p05_val, p95_val, rng_val = prof["p05"], prof["p95"], prof["range"]
            near_envelope_bound = ((last_y <= p05_val + 0.05 * rng_val) | (last_y >= p95_val - 0.05 * rng_val)).astype(float)
            local_snr = np.clip(np.abs(fixed_slope_prior) / (mad5_val + 1e-3), 0.0, 20.0)

            # Temporal & Diurnal
            hour_val = latest_t.hour
            hour_sin = np.sin(2 * np.pi * hour_val / 24)
            hour_cos = np.cos(2 * np.pi * hour_val / 24)
            is_peak_pumping_hour = ((hour_val >= 11) & (hour_val <= 14)).astype(float)
            is_recovery_hour = ((hour_val >= 0) & (hour_val <= 5)).astype(float)

            if manual:
                same_hour_day_delta = delta_prior
                same_hour_week_delta = delta_prior2
                diurnal_range_24h = np.abs(delta_prior)
                multiscale_trend_ratio = np.ones_like(delta_prior)
            else:
                idx_24 = (i - 4).clip(0)
                idx_168 = (i - 28).clip(0)
                y_24 = np.where(i >= 4, y[idx_24], last_y)
                y_168 = np.where(i >= 28, y[idx_168], last_y)
                same_hour_day_delta = last_y - y_24
                same_hour_week_delta = last_y - y_168
                diurnal_range_24h = np.array([np.ptp(y[max(0, k - 4):k + 1]) if k >= 1 else 0.0 for k in i])
                trend_diff_week = last_y - y_168
                multiscale_trend_ratio = np.clip(same_hour_day_delta / (np.sign(trend_diff_week) * np.maximum(np.abs(trend_diff_week), 0.05)), -10.0, 10.0)

            # Station-Invariant
            station_quantile_position = np.clip((last_y - p05_val) / (rng_val + 1e-4), 0.0, 1.0)
            robust_z_mad = np.clip((last_y - rolling_med5[i]) / (mad5_val + 1e-3), -10.0, 10.0)
            month_mean_val = np.array([prof["month_means"].get(m, prof["p50"]) for m in o.month])
            station_depth_anomaly_ratio = np.clip((last_y - month_mean_val) / (rng_val + 1e-4), -5.0, 5.0)

            # Multi-Scale Windows
            trend_3d = trend_3d_arr[i]
            trend_7d = trend_7d_arr[i]
            trend_14d = trend_14d_arr[i]
            trend_30d = trend_30d_arr[i]

            # Spatiotemporal Cross-Station Features
            nbr_info = spatio_graph.get(key, {}).get("neighbors", [])
            spatial_delta_list = []
            spatial_mad_list = []
            nbr_dropping = np.zeros(len(o), dtype=float)
            nbr_rising = np.zeros(len(o), dtype=float)
            total_active_nbrs = np.zeros(len(o), dtype=float)

            cutoff_times = o - pd.Timedelta(hours=delay)
            for n in nbr_info:
                n_key = n["station_key"]
                if n_key in station_hist_dict:
                    t_n, y_n = station_hist_dict[n_key]
                    i_n = t_n.searchsorted(cutoff_times, side="right") - 1
                    valid_n = (i_n >= (4 if not manual else 1))
                    if valid_n.any():
                        step_back = 4 if not manual else 1
                        d24_n = np.where(valid_n, y_n[i_n] - y_n[i_n - step_back], 0.0)
                        spatial_delta_list.append(d24_n * n["weight"])
                        nbr_dropping += (valid_n & (d24_n < -0.10)).astype(float)
                        nbr_rising += (valid_n & (d24_n > 0.10)).astype(float)
                        total_active_nbrs += valid_n.astype(float)

            if spatial_delta_list:
                spatial_nbr_mean_delta24 = np.sum(spatial_delta_list, axis=0)
            else:
                spatial_nbr_mean_delta24 = np.zeros(len(o), dtype=float)

            active_divisor = np.maximum(total_active_nbrs, 1.0)
            regional_drawdown_intensity = nbr_dropping / active_divisor
            regional_recharge_intensity = nbr_rising / active_divisor
            spatial_nbr_concordance = np.sign(delta_prior) * np.sign(spatial_nbr_mean_delta24)
            spatial_nbr_mean_volatility = np.full(len(o), float(np.mean([n.get("weight", 0.33) for n in nbr_info]) if nbr_info else 0.1))

            sin_month = np.sin(2 * np.pi * (o.month - 1) / 12)
            cos_month = np.cos(2 * np.pi * (o.month - 1) / 12)
            doy = o.dayofyear
            day_of_year_sin = np.sin(2 * np.pi * doy / 365.25)
            day_of_year_cos = np.cos(2 * np.pi * doy / 365.25)

            monsoon_sw = ((o.month >= 6) & (o.month <= 9)).astype(float)
            post_monsoon = ((o.month >= 10) & (o.month <= 11)).astype(float)
            dry_season = ((o.month >= 3) & (o.month <= 5)).astype(float)

            is_sparse = (prior_days > (3.0 if not manual else 45.0)).astype(float)
            days_since_sig = np.clip(np.abs(delta_prior), 0.0, 10.0)

            wx_end = o - pd.Timedelta(days=2)
            wx_vals = wx_features.reindex(wx_end).to_numpy() if meta.inside_2018 else np.full((len(o), len(wx_features.columns)), np.nan)

            for lead in LEADS[network]:
                target_t = o + (pd.DateOffset(months=lead) if manual else pd.Timedelta(hours=lead))
                ti = t.searchsorted(target_t, side="left")
                ok = (ti < len(t)) & (t[ti.clip(0, len(t) - 1)] == target_t) if manual else (ti < len(t)) & (np.abs((t[ti.clip(0, len(t) - 1)] - target_t).total_seconds()) <= 3600)
                if not ok.any():
                    continue

                lead_o = o[ok]
                lead_last_y = last_y[ok]
                lead_y = y[ti[ok]]
                delta_y = lead_y - lead_last_y

                th = THRESHOLDS[network][lead]
                class_target = np.where(delta_y < -th, 0, np.where(delta_y > th, 2, 1))

                lead_target_month = target_t[ok].month
                target_sin_month = np.sin(2 * np.pi * (lead_target_month - 1) / 12)
                target_cos_month = np.cos(2 * np.pi * (lead_target_month - 1) / 12)
                target_monsoon_sw = ((lead_target_month >= 6) & (lead_target_month <= 9)).astype(float)
                target_dry_season = ((lead_target_month >= 3) & (lead_target_month <= 5)).astype(float)

                pdf = pd.DataFrame(dict(
                    station_key=key,
                    origin=lead_o,
                    lead=lead,
                    network=network,
                    role=meta.station_role,
                    inside_2018=bool(meta.inside_2018),
                    # Spatiotemporal Cross-Station
                    spatial_nbr_mean_delta24=spatial_nbr_mean_delta24[ok],
                    spatial_nbr_concordance=spatial_nbr_concordance[ok],
                    regional_drawdown_intensity=regional_drawdown_intensity[ok],
                    regional_recharge_intensity=regional_recharge_intensity[ok],
                    spatial_nbr_mean_volatility=spatial_nbr_mean_volatility[ok],
                    # Multi-Scale Windows
                    trend_3d=trend_3d[ok],
                    trend_7d=trend_7d[ok],
                    trend_14d=trend_14d[ok],
                    trend_30d=trend_30d[ok],
                    # Targets & Labels
                    last_observed_time=latest_t[ok],
                    last_y=lead_last_y,
                    target_y=lead_y,
                    delta_y=delta_y,
                    class_target=class_target,
                    # Data Quality
                    stuck_streak=stuck_streak[ok],
                    is_sensor_jump=is_sensor_jump[ok],
                    resolution_step_ratio=resolution_step_ratio[ok],
                    near_envelope_bound=near_envelope_bound[ok],
                    local_snr=local_snr[ok],
                    # Temporal & Diurnal
                    hour_sin=hour_sin[ok],
                    hour_cos=hour_cos[ok],
                    is_peak_pumping_hour=is_peak_pumping_hour[ok],
                    is_recovery_hour=is_recovery_hour[ok],
                    same_hour_day_delta=same_hour_day_delta[ok],
                    same_hour_week_delta=same_hour_week_delta[ok],
                    diurnal_range_24h=diurnal_range_24h[ok],
                    multiscale_trend_ratio=multiscale_trend_ratio[ok] if isinstance(multiscale_trend_ratio, np.ndarray) else multiscale_trend_ratio,
                    fixed_slope_prior=fixed_slope_prior[ok],
                    # Station-Invariant
                    station_quantile_position=station_quantile_position[ok],
                    robust_z_mad=robust_z_mad[ok],
                    station_depth_anomaly_ratio=station_depth_anomaly_ratio[ok],
                    # Momentum
                    delta_prior=delta_prior[ok],
                    delta_prior2=delta_prior2[ok],
                    delta_prior3=delta_prior3[ok],
                    accel_prior=accel_prior[ok],
                    accel_prior3=accel_prior3[ok],
                    slope_prior=fixed_slope_prior[ok],
                    delta_mean3=delta_mean3[ok],
                    trend_spread=trend_spread[ok],
                    ema_crossover_signal=ema_crossover[ok],
                    trend_reversal_flag=trend_reversal[ok],
                    direction_streak=direction_streak[ok],
                    # Volatility
                    rolling_std5=std5[ok],
                    rolling_std20=std20[ok],
                    volatility_regime_ratio=vol_ratio[ok],
                    rolling_median_diff=rolling_median_diff[ok],
                    rolling_mad5=mad5_val[ok],
                    # Normalized
                    rel_mean_history=rel_mean_history[ok],
                    running_z_score=running_z_score[ok],
                    seasonal_anomaly=seasonal_anomaly[ok],
                    station_depth_range=rng_val,
                    station_cluster=1.0,
                    # Seasonality
                    sin_month=sin_month[ok],
                    cos_month=cos_month[ok],
                    day_of_year_sin=day_of_year_sin[ok],
                    day_of_year_cos=day_of_year_cos[ok],
                    target_sin_month=target_sin_month,
                    target_cos_month=target_cos_month,
                    monsoon_sw=monsoon_sw[ok],
                    post_monsoon=post_monsoon[ok],
                    dry_season=dry_season[ok],
                    target_monsoon_sw=target_monsoon_sw,
                    target_dry_season=target_dry_season,
                    # Freshness
                    age_days=age_days[ok],
                    prior_days=prior_days[ok],
                    is_sparse_history=is_sparse[ok],
                    days_since_significant_change=days_since_sig[ok],
                    lat=meta.lat,
                    lon=meta.lon,
                ))

                for col_idx, col_name in enumerate(wx_features.columns):
                    pdf[col_name] = wx_vals[ok, col_idx]

                parts.append(pdf)

    res_df = pd.concat(parts, ignore_index=True)
    out_file = ROOT / f"data/phase2/forecast/phase_b5_panel_{network}.parquet"
    res_df.to_parquet(out_file, index=False)
    print(f"Built Phase B5 complete {network} panel: {len(res_df):,} rows -> {out_file}")
    return res_df


if __name__ == "__main__":
    build_phase_b5_panel("telemetry")
    build_phase_b5_panel("manual")
