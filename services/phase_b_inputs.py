"""Phase B holdout transformation from train_and_evaluate_b.py, shared by serving and evaluation."""
import numpy as np
import pandas as pd


def phase_b_rows(key, v, engine, net, lead, th, wx_test_features, *, historical_protocol=False):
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
        return pd.DataFrame()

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

    if not historical_protocol:
        # The Phase B training panel used pre-2026 station-month normals.
        before_freeze = h[h.index < pd.Timestamp("2026-01-01")]
        normals = before_freeze.groupby(before_freeze.index.month).mean()
        month_mean = pd.Series(o_valid.month).map(normals)
        s_df["seasonal_anomaly"] = last_y - month_mean.fillna(pd.Series(last_y)).to_numpy()
        if net == "manual":
            observations = pd.read_parquet(
                engine.root / "data/phase2/clean/manual", columns=["observed_at", "aquifer"],
                filters=[("station_key", "=", key)],
            ).set_index("observed_at")
            aquifer = observations.aquifer.reindex(latest_t)
            s_df["aquifer_confined"] = aquifer.eq("Semi-Confined/Confined").to_numpy(dtype=float)
    return s_df


def b5_rows(sites, engine, network, lead, profiles, graph, weather):
    """Use development donors from the frozen graph, including donors outside the UI catalog."""
    from types import SimpleNamespace
    from scripts.phase_b5.train_and_evaluate_b5 import extract_test_features_b5

    keys = {key for key, _ in sites}
    donors = {neighbor["station_key"] for key in keys
              for neighbor in graph.get(key, {}).get("neighbors", [])
              if graph.get(neighbor["station_key"], {}).get("role") == "development"
              and neighbor["station_key"].startswith(network + "-")}
    local_graph = {key: graph[key] for key in keys | donors if key in graph}
    source = SimpleNamespace(stations=engine.stations,
                             history=lambda key: engine.network_history(key, network))
    return extract_test_features_b5(sites, source, network, lead, profiles, local_graph, weather)
