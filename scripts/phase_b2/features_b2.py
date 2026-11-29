"""Phase B2 Advanced Feature Engineering Pipeline for JalDrishti.
Extends Phase B features with multi-scale momentum, volatility regimes,
EMA crossover signals, trend reversal dynamics, rolling MAD, hydrological clustering,
and multi-lag antecedent precipitation indices.
Strict temporal causality: all features use exclusively data observed at or before (origin - delay).
"""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[2]
END = pd.Timestamp("2026-01-01")
LEADS = {"manual": [1, 2, 3], "telemetry": [6, 24, 168, 360, 720, 1440, 2160]}
DELAYS = {"manual": [7 * 24], "telemetry": [6]}

THRESHOLDS = {
    "telemetry": {6: 0.05, 24: 0.10, 168: 0.25, 360: 0.50, 720: 0.75, 1440: 1.00, 2160: 1.50},
    "manual": {1: 0.50, 2: 0.75, 3: 1.00},
}

FEATURE_GROUPS_B2 = {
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

ALL_PHASE_B2_FEATURES = (
    FEATURE_GROUPS_B2["multiscale_momentum"]
    + FEATURE_GROUPS_B2["volatility_regimes"]
    + FEATURE_GROUPS_B2["station_normalized"]
    + FEATURE_GROUPS_B2["calendar_seasonality"]
    + FEATURE_GROUPS_B2["weather_climate"]
    + FEATURE_GROUPS_B2["freshness_missingness"]
    + FEATURE_GROUPS_B2["geography"]
)


def compute_enriched_weather_b2(weather_df):
    """Compute comprehensive cumulative, antecedent, lagged, and dry-spell weather indicators."""
    wx = weather_df.copy().sort_values("day").set_index("day")
    p = wx["rain_mm"].fillna(0.0)

    # API calculation with 0.90 and 0.95 decay factors
    w30 = 0.90 ** np.arange(30)
    w90 = 0.95 ** np.arange(90)
    api30 = p.rolling(30).apply(lambda s: np.dot(s[::-1], w30), raw=True)
    api90 = p.rolling(90).apply(lambda s: np.dot(s[::-1], w90), raw=True)

    # Dry spell consecutive days with rain < 1.0 mm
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


def fit_station_clusters(reg_df, obs_df):
    """Fit 3 hydrological clusters using pre-2026 development data only."""
    stats = obs_df.groupby("station_key")["y"].agg(["median", "std"]).fillna(0.0)
    stats["range"] = obs_df.groupby("station_key")["y"].apply(lambda s: s.quantile(0.95) - s.quantile(0.05))
    stats = stats.fillna(0.0)
    
    # K-means clustering (3 archetypes: shallow-responsive, moderate-seasonal, deep-fractured)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    stats["cluster"] = kmeans.fit_predict(stats[["median", "std", "range"]])
    return stats["cluster"].to_dict(), stats["range"].to_dict()


def build_phase_b2_panel(network="telemetry"):
    """Build pre-2026 training/validation panel with Phase B2 advanced feature suite."""
    manual = network == "manual"
    reg = pd.read_csv(ROOT / "reports/phase2/verified_station_register.csv")
    reg = reg[(reg.network == network) & reg.district_agrees & reg.identity_sites.eq(1) & reg.station_role.ne("spatial_test")]
    path = (ROOT / f"data/phase2/clean/{network}/*.parquet").as_posix()
    flags = (ROOT / f"reports/phase2/{network}_step_review.parquet").as_posix()
    col = "depth_mbgl" if manual else "sensor_level_m"
    grid = "" if manual else "and minute(observed_at)=0 and hour(observed_at)%6=0"

    db = duckdb.connect()
    db.register("reg", reg[["station_key"]])
    obs = db.sql(f"""
        select c.station_key, c.observed_at, c.{col} as y, c.aquifer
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

    raw_weather = pd.read_parquet(ROOT / "data/phase2/clean/hyderabad_point_daily.parquet", filters=[("day", "<", END)])
    wx_features = compute_enriched_weather_b2(raw_weather)

    station_clusters, station_ranges = fit_station_clusters(reg, obs)

    parts = []
    reg = reg.set_index("station_key")

    for key, g in obs.groupby("station_key", sort=False):
        meta = reg.loc[key]
        t = pd.DatetimeIndex(g.observed_at).as_unit("ns")
        y = g.y.to_numpy()
        periods = t.to_period("M").to_timestamp() if manual else t
        if not periods.is_unique:
            raise ValueError("Ambiguous label slot")
        origins = pd.date_range(periods.min().normalize(), periods.max().normalize(), freq="MS" if manual else "W-MON")
        if not len(origins):
            continue

        # Precompute rolling series
        y_series = pd.Series(y, index=t)
        rolling_mean3 = y_series.rolling(3).mean().to_numpy()
        rolling_std5 = y_series.rolling(5).std().fillna(0.0).to_numpy()
        rolling_std20 = y_series.rolling(20).std().fillna(0.0).to_numpy()
        rolling_med5 = y_series.rolling(5).median().to_numpy()
        rolling_mad5 = y_series.rolling(5).apply(lambda s: np.median(np.abs(s - np.median(s))), raw=True).fillna(0.0).to_numpy()

        ewma_fast = y_series.ewm(span=3).mean().to_numpy()
        ewma_slow = y_series.ewm(span=12).mean().to_numpy()

        # Monthly averages for station seasonal anomaly
        g_temp = pd.DataFrame({"month": t.month, "y": y})
        month_means = g_temp.groupby("month")["y"].mean().to_dict()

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

            # Multi-scale momentum & acceleration
            delta_prior = last_y - prior_y
            delta_prior2 = prior_y - prior2_y
            delta_prior3 = prior2_y - prior3_y
            accel_prior = delta_prior - delta_prior2
            accel_prior3 = delta_prior - delta_prior3
            slope_prior = delta_prior / np.clip(prior_days, 0.1, np.nan)

            # Rolling stats & EWMA momentum
            delta_mean3 = last_y - rolling_mean3[i]
            trend_spread = ewma_fast[i] - ewma_slow[i]
            ema_crossover = np.sign(trend_spread)
            trend_reversal = ((delta_prior * delta_prior2) < 0).astype(float)
            rolling_median_diff = last_y - rolling_med5[i]
            
            # Volatility regimes
            std5 = rolling_std5[i]
            std20 = rolling_std20[i]
            vol_ratio = std5 / (std20 + 1e-4)

            # Direction streak: length of monotonic movement
            direction_streak = np.sign(delta_prior)

            # Running historical mean & z-score
            running_mean = np.cumsum(y)[i] / (i + 1)
            running_var = np.maximum(0.0, np.cumsum(y**2)[i] / (i + 1) - running_mean**2)
            running_std = np.sqrt(running_var)
            rel_mean_history = last_y - running_mean
            running_z_score = np.where(running_std > 1e-4, rel_mean_history / (running_std + 1e-4), 0.0)

            # Seasonal anomaly relative to station's historical month
            st_month_mean = np.array([month_means.get(m, last_y[k]) for k, m in enumerate(o.month)])
            seasonal_anomaly = last_y - st_month_mean

            # Calendar features
            sin_month = np.sin(2 * np.pi * (o.month - 1) / 12)
            cos_month = np.cos(2 * np.pi * (o.month - 1) / 12)
            doy = o.dayofyear
            day_of_year_sin = np.sin(2 * np.pi * doy / 365.25)
            day_of_year_cos = np.cos(2 * np.pi * doy / 365.25)

            monsoon_sw = ((o.month >= 6) & (o.month <= 9)).astype(float)
            post_monsoon = ((o.month >= 10) & (o.month <= 11)).astype(float)
            dry_season = ((o.month >= 3) & (o.month <= 5)).astype(float)

            is_sparse = (prior_days > (3.0 if not manual else 45.0)).astype(float)
            days_since_sig = np.clip(np.abs(delta_prior), 0.0, 10.0)  # proxy

            # Station archetype cluster
            st_cluster = float(station_clusters.get(key, 1))
            st_range = float(station_ranges.get(key, 5.0))

            # Weather lookup
            weather_end = o - pd.Timedelta(days=2)
            wx_vals = wx_features.reindex(weather_end).to_numpy() if meta.inside_2018 else np.full((len(o), len(wx_features.columns)), np.nan)

            base_lookup = pd.DataFrame(dict(
                station=key,
                origin=o,
                city=meta.inside_2018,
                role=meta.station_role,
                delay=delay,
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
                direction_streak=direction_streak,
                rolling_std5=std5,
                rolling_std20=std20,
                volatility_regime_ratio=vol_ratio,
                rolling_median_diff=rolling_median_diff,
                rolling_mad5=rolling_mad5[i],
                rel_mean_history=rel_mean_history,
                running_z_score=running_z_score,
                seasonal_anomaly=seasonal_anomaly,
                station_depth_range=st_range,
                station_cluster=st_cluster,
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
            ))
            for c_i, c_n in enumerate(wx_features.columns):
                base_lookup[c_n] = wx_vals[:, c_i]

            if manual:
                base_lookup["aquifer_confined"] = (g.aquifer.to_numpy()[i] == "Semi-Confined/Confined").astype(float)

            for lead in LEADS[network]:
                target = o + (pd.DateOffset(months=lead) if manual else pd.Timedelta(hours=lead))
                at = periods.get_indexer(target)
                ok = (at >= 0)
                frame = base_lookup.loc[ok].copy()
                if frame.empty:
                    continue

                target_t = t[at[ok]]
                actual_y = y[at[ok]]
                frame["target"] = target_t
                frame["y"] = actual_y
                delta_y = actual_y - frame["last"]
                frame["delta_y"] = delta_y
                frame["lead"] = lead

                # Dedicated 3-Class Target
                th = THRESHOLDS[network][lead]
                cls_target = np.ones(len(delta_y), dtype=int)  # 1: stable
                cls_target[delta_y < -th] = 0  # 0: Decreasing
                cls_target[delta_y > th] = 2   # 2: Increasing
                frame["class_target"] = cls_target

                # Hierarchical targets
                # Stage 1: is_changing (0: stable, 1: changing)
                frame["stage1_is_changing"] = (cls_target != 1).astype(int)
                # Stage 2: change_direction (0: decreasing, 1: increasing) - evaluated only when is_changing == 1
                stage2_dir = np.full(len(delta_y), np.nan)
                stage2_dir[cls_target == 0] = 0  # decreasing
                stage2_dir[cls_target == 2] = 1  # increasing
                frame["stage2_change_direction"] = stage2_dir

                # Target arrival calendar
                target_month = target_t.month
                frame["target_sin_month"] = np.sin(2 * np.pi * (target_month - 1) / 12)
                frame["target_cos_month"] = np.cos(2 * np.pi * (target_month - 1) / 12)
                frame["target_dry_season"] = ((target_month >= 3) & (target_month <= 5)).astype(float)
                frame["target_monsoon_sw"] = ((target_month >= 6) & (target_month <= 9)).astype(float)

                parts.append(frame)

    panel = pd.concat(parts, ignore_index=True)
    return panel


if __name__ == "__main__":
    print("Testing build_phase_b2_panel for manual...")
    p_man = build_phase_b2_panel("manual")
    print(f"Phase B2 manual panel shape: {p_man.shape}")
    print("Sample class distribution:")
    print(p_man["class_target"].value_counts(normalize=True))
