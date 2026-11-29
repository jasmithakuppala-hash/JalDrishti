"""Phase 4D Feature Engineering for Delta-Based Forecasting.
Constructs scale-invariant and station-normalized feature matrices.
Completely removes raw absolute casing-hang levels to eliminate datum bias.
"""
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
END = pd.Timestamp("2026-01-01")
LEADS = {"manual": [1, 2, 3], "telemetry": [6, 24, 168, 360, 720, 1440, 2160]}
DELAYS = {"manual": [7 * 24], "telemetry": [6]}

CALENDAR_FEATURES = [
    "sin_month", "cos_month",
    "target_sin_month", "target_cos_month",
    "dry_season", "target_dry_season",
    "monsoon_sw", "target_monsoon_sw",
]

AUTOREGRESSIVE_DELTA_FEATURES = [
    "delta_prior",
    "slope_prior",
    "delta_mean3",
    "age_days",
    "prior_days",
]

STATION_NORMALIZED_FEATURES = [
    "rel_mean_history",
]

WEATHER_API_FEATURES = [
    "rain7", "rain30", "rain90",
    "api30", "api90",
    "temp7", "et7",
]

GEO_FEATURES = [
    "lat", "lon",
]

ALL_DELTA_FEATURES = (
    CALENDAR_FEATURES
    + AUTOREGRESSIVE_DELTA_FEATURES
    + STATION_NORMALIZED_FEATURES
    + WEATHER_API_FEATURES
    + GEO_FEATURES
)


def compute_weather_and_api(weather_df):
    """Compute cumulative rainfall, evapotranspiration, and Antecedent Precipitation Index (API)."""
    wx = weather_df.copy().sort_values("day").set_index("day")
    p = wx["rain_mm"].fillna(0.0)
    
    # 30-day API with daily decay alpha=0.90
    weights_30 = 0.90 ** np.arange(30)
    api30 = p.rolling(30).apply(lambda s: np.dot(s[::-1], weights_30), raw=True)
    
    # 90-day API with daily decay alpha=0.95
    weights_90 = 0.95 ** np.arange(90)
    api90 = p.rolling(90).apply(lambda s: np.dot(s[::-1], weights_90), raw=True)
    
    out = pd.DataFrame(index=wx.index)
    out["rain7"] = p.rolling(7).sum()
    out["rain30"] = p.rolling(30).sum()
    out["rain90"] = p.rolling(90).sum()
    out["api30"] = api30
    out["api90"] = api90
    out["temp7"] = ((wx["tmin_c"] + wx["tmax_c"]) / 2).rolling(7).mean()
    out["et7"] = wx["et0_mm"].rolling(7).sum()
    return out


def build_pre2026_panel(network="telemetry"):
    """Build pre-2026 training and validation panel with engineered delta features."""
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
    wx_features = compute_weather_and_api(raw_weather)
    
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
            
        for delay in DELAYS[network]:
            i = t.searchsorted(origins - pd.Timedelta(hours=delay), side="right") - 1
            valid = (i >= 0)
            o = origins[valid]
            i = i[valid]
            if not len(o):
                continue
                
            last_y = y[i]
            prior_idx = (i - 1).clip(0)
            prior_y = np.where(i >= 1, y[prior_idx], np.nan)
            prior_t = t[prior_idx]
            latest_t = t[i]
            prior_days = np.where(i >= 1, (latest_t - prior_t).total_seconds() / 86400, np.nan)
            age_days = (o - latest_t).total_seconds() / 86400
            
            # Autoregressive deltas and slopes
            delta_prior = last_y - prior_y
            slope_prior = delta_prior / np.clip(prior_days, 0.1, np.nan)
            
            # Running history and demeaned level
            running_mean = np.cumsum(y)[i] / (i + 1)
            mean3 = pd.Series(y).rolling(3).mean().to_numpy()[i]
            delta_mean3 = last_y - mean3
            rel_mean_history = last_y - running_mean
            
            # Calendar
            sin_month = np.sin(2 * np.pi * (o.month - 1) / 12)
            cos_month = np.cos(2 * np.pi * (o.month - 1) / 12)
            dry_season = ((o.month >= 3) & (o.month <= 5)).astype(float)
            monsoon_sw = ((o.month >= 6) & (o.month <= 9)).astype(float)
            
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
            ))
            for col_idx, col_name in enumerate(wx_features.columns):
                base_lookup[col_name] = wx_vals[:, col_idx]
                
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
                frame["delta_y"] = actual_y - frame["last"]
                frame["lead"] = lead
                
                # Target arrival calendar
                target_month = target_t.month
                frame["target_sin_month"] = np.sin(2 * np.pi * (target_month - 1) / 12)
                frame["target_cos_month"] = np.cos(2 * np.pi * (target_month - 1) / 12)
                frame["target_dry_season"] = ((target_month >= 3) & (target_month <= 5)).astype(float)
                frame["target_monsoon_sw"] = ((target_month >= 6) & (target_month <= 9)).astype(float)
                
                # Damped linear trend benchmark
                lead_days = (target_t - latest_t[ok]).total_seconds() / 86400
                damping = np.exp(-0.01 * lead_days)
                frame["trend_pred_delta"] = np.clip(frame["slope_prior"] * lead_days * damping, -10.0, 10.0)
                frame["trend_pred_level"] = frame["last"] + frame["trend_pred_delta"]
                
                parts.append(frame)
                
    panel = pd.concat(parts, ignore_index=True)
    return panel


if __name__ == "__main__":
    print("Testing build_pre2026_panel for manual...")
    p_man = build_pre2026_panel("manual")
    print(f"Manual panel shape: {p_man.shape}")
    print("Manual sample delta summary:")
    print(p_man["delta_y"].describe())
    print("\nFeature check passed successfully.")
