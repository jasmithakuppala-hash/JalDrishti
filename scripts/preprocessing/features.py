"""Forecast samples, strict feature allowlist and separate retrospective candidates."""
import numpy as np
import pandas as pd

CUTOFFS={"manual":("2025-07-01","2026-01-01"),"telemetry":("2025-01-01","2026-01-01")}
HORIZONS={"manual":(1,3),"telemetry":(6,24)}
SAFE=["month_sin","month_cos","southwest_monsoon"]
META=["station_key","forecast_origin","horizon","target_observed_at","target_value"]


def weather_windows(frame,point):
    frame=frame.set_index("day").sort_index().asfreq("D")
    prefix="point" if point else "mandal"
    values={}
    for n in (7,30):
        values[f"{prefix}_rain_{n}d_mm"]=frame.rain_mm.rolling(n,min_periods=n).sum()
    if point:
        weights=0.85**np.arange(6,-1,-1)
        values["point_rain_api7_mm"]=frame.rain_mm.rolling(7).apply(lambda x:np.dot(x,weights),raw=True)
        values["point_et0_7d_mm"]=frame.et0_mm.rolling(7).sum()
    for name in ("tmin","tmax"):
        values[f"{prefix}_{name}_7d_c"]=frame[f"{name}_c"].rolling(7).mean()
    return pd.DataFrame(values)


def observations_at_origins(obs,origins,network,city_weather,mandal_weather):
    # Reindex exact calendar slots. A missing slot must stay missing.
    frequency=pd.offsets.MonthBegin(1) if network=="manual" else pd.Timedelta(hours=6)
    if network=="manual":
        periods=obs.observed_at.dt.to_period("M").dt.to_timestamp()
        if periods.duplicated().any():
            raise ValueError("Unresolved well-month with multiple measurements")
    else:
        periods=obs.observed_at
    values=pd.Series(obs.value.to_numpy(),index=periods)
    out=pd.DataFrame(index=origins)
    for k in (1,2,3):
        out[f"gw_lag{k}"]=values.reindex(origins-k*frequency).to_numpy()
    out["gw_mean3"]=out[["gw_lag1","gw_lag2","gw_lag3"]].mean(axis=1,skipna=False)
    out["gw_change2"]=out.gw_lag1-out.gw_lag3
    out["gw_trend_per_slot"]=out.gw_change2/2
    days=origins.normalize()-pd.Timedelta(days=2)
    out[city_weather.columns]=city_weather.reindex(days).to_numpy()
    out["weather_window_end"]=days
    timestamps=pd.Series(obs.observed_at.to_numpy(),index=periods)
    out["gw_lag1_observed_at"]=timestamps.reindex(origins-frequency).to_numpy()
    if network=="manual":
        # Use only metadata carried by the prior measurement at the same well.
        prev=obs.set_index(periods).reindex(origins-frequency)
        out["prior_well_aquifer"]=prev.aquifer.to_numpy()
        for col in ["mandal_rain_7d_mm","mandal_rain_30d_mm","mandal_tmin_7d_c","mandal_tmax_7d_c"]:
            out[col]=np.nan
        admin=prev.district.str.casefold().str.strip()+"|"+prev.mandal.str.casefold().str.strip()
        for key in admin.dropna().unique():
            weather=mandal_weather.get(key)
            if weather is not None:
                mask=admin.eq(key).fillna(False).to_numpy()
                out.loc[mask,weather.columns]=weather.reindex(days[mask]).to_numpy()
    return out


def split_roles(origin,target,station_role,network):
    valid,test=map(pd.Timestamp,CUTOFFS[network])
    development=station_role=="development"
    role=np.select([(origin<valid)&(target<valid)&development,
                    (origin>=valid)&(target<test)&(station_role!="spatial_test"),
                    (origin>=test)&(station_role!="spatial_validation")],
                   ["train","validation" if development else "spatial_validation","test" if development else "spatial_test"],
                   default="excluded")
    return role


def build_examples(db,stations,point,mandal,data,out):
    city_weather=weather_windows(point,True)
    mandal_weather={str(d).casefold().strip()+"|"+str(m).casefold().strip():weather_windows(v,False)
                    for (d,m),v in mandal.groupby(["district","mandal"])}
    dimensions=[]
    for network in HORIZONS:
        allowed=stations.loc[(stations.network==network)&stations.inside_2018&stations.district_agrees&
                             stations.identity_sites.eq(1),["station_key","station_role"]]
        db.register("allowed",allowed)
        col="depth_mbgl" if network=="manual" else "sensor_level_m"
        grid="" if network=="manual" else "and minute(observed_at)=0 and hour(observed_at)%6=0"
        steps=(out/f"{network}_step_review.parquet").as_posix()
        q=f"""select c.station_key,c.observed_at,c.{col} as value,c.aquifer,c.mandal,c.district,a.station_role
            from {network} c join allowed a using(station_key)
            where not exists(select 1 from read_parquet('{steps}') f where f.station_key=c.station_key
            and f.observed_at=c.observed_at) {grid} order by c.station_key,c.observed_at"""
        obs=db.sql(q).df()
        db.unregister("allowed")
        frames=[]
        for station,v in obs.groupby("station_key"):
            measured=pd.DatetimeIndex(v.observed_at)
            station_role=v.station_role.iloc[0]
            target=measured.to_period("M").to_timestamp() if network=="manual" else measured
            for horizon in HORIZONS[network]:
                offset=pd.DateOffset(months=horizon) if network=="manual" else pd.Timedelta(hours=horizon)
                origins=target-offset
                first_period=target.min()
                # Issuance begins after the site's first observed slot.
                role=split_roles(origins,measured,station_role,network)
                role[origins<=first_period]="excluded"
                frame=observations_at_origins(v,origins,network,city_weather,mandal_weather)
                frame["station_key"]=station
                frame["forecast_origin"]=origins
                frame["target_observed_at"]=measured
                frame["target_value"]=v.value.to_numpy()
                frame["horizon"]=horizon
                frame["split"]=role
                frame["month_sin"]=np.sin(2*np.pi*(origins.month-1)/12)
                frame["month_cos"]=np.cos(2*np.pi*(origins.month-1)/12)
                frame["southwest_monsoon"]=origins.month.isin([6,7,8,9])
                if network=="telemetry":
                    frame["hour_sin"]=np.sin(2*np.pi*origins.hour/24)
                    frame["hour_cos"]=np.cos(2*np.pi*origins.hour/24)
                frames.append(frame[frame.split!="excluded"])
        full=pd.concat(frames,ignore_index=True)
        keys=["station_key","forecast_origin","horizon"]
        safe=SAFE+(["hour_sin","hour_cos"] if network=="telemetry" else [])
        assert not full.duplicated(keys).any()
        for split,part in full.groupby("split"):
            path=data/"forecast"/network/split
            path.mkdir(parents=True,exist_ok=True)
            ordered=part.sort_values(["forecast_origin","station_key","horizon"])
            ordered[META+safe].to_parquet(path/"examples.parquet",index=False)
            cols=[k for k in ordered if k not in META+safe+["split"]]
            ordered[keys+cols].to_parquet(path/"historical_candidates.parquet",index=False)
            for h,g in ordered.groupby("horizon"):
                dimensions.append(dict(network=network,split=split,horizon=h,unit="months" if network=="manual" else "hours",
                    rows=len(g),example_columns=len(META+safe),safe_predictors=len(safe),candidate_columns=len(keys+cols),
                    stations=g.station_key.nunique(),first_origin=g.forecast_origin.min(),last_origin=g.forecast_origin.max(),
                    first_target=g.target_observed_at.min(),last_target=g.target_observed_at.max(),
                    complete_gw_history=int(g.gw_mean3.notna().sum()),point_weather_windows=int(g.point_rain_30d_mm.notna().sum()),
                    mandal_weather_windows=int(g.mandal_rain_30d_mm.notna().sum()) if network=="manual" else 0))
    pd.DataFrame(dimensions).sort_values(["network","horizon","first_origin","split"]).to_csv(out/"training_dimensions.csv",index=False)

