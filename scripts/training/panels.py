"""Issue-time joins for real validation outcomes. No Phase 4 label is loaded."""
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"reports/phase3"
ART=ROOT/"models/phase3"
END=pd.Timestamp("2026-01-01")
LEADS={"manual":[1,2,3],"telemetry":[6,24,168,360,720,1440,2160]}
DELAYS={"manual":[7*24,30*24],"telemetry":[6,48]}
CAL=["sin_month","cos_month"]
HIST=["last","prior","mean3","mean_history","age_days"]
WX=["rain7","rain30","temp7","et7"]
GEO=["lat","lon"]


def make_panels(network):
    manual=network=="manual"
    reg=pd.read_csv(ROOT/"reports/phase2/verified_station_register.csv")
    reg=reg[(reg.network==network)&reg.district_agrees&reg.identity_sites.eq(1)&reg.station_role.ne("spatial_test")]
    path=(ROOT/f"data/phase2/clean/{network}/*.parquet").as_posix()
    flags=(ROOT/f"reports/phase2/{network}_step_review.parquet").as_posix()
    col="depth_mbgl" if manual else "sensor_level_m"
    grid="" if manual else "and minute(observed_at)=0 and hour(observed_at)%6=0"
    db=duckdb.connect()
    db.register("reg",reg[["station_key"]])
    obs=db.sql(f"""select c.station_key,c.observed_at,c.{col} as y,c.aquifer from '{path}' c join reg using(station_key)
      where observed_at<'2026-01-01' {grid} and not exists (select 1 from '{flags}' f where
      f.station_key=c.station_key and f.observed_at=c.observed_at) order by station_key,observed_at""").df()
    db.close()
    weather=pd.read_parquet(ROOT/"data/phase2/clean/hyderabad_point_daily.parquet",filters=[("day","<",END)]).set_index("day")
    wx=pd.DataFrame(dict(rain7=weather.rain_mm.rolling(7).sum(),rain30=weather.rain_mm.rolling(30).sum(),
        temp7=((weather.tmin_c+weather.tmax_c)/2).rolling(7).mean(),et7=weather.et0_mm.rolling(7).sum()))
    parts=[]
    reg=reg.set_index("station_key")
    for key,g in obs.groupby("station_key",sort=False):
        meta=reg.loc[key]
        t=pd.DatetimeIndex(g.observed_at).as_unit("ns")
        y=g.y.to_numpy()
        periods=t.to_period("M").to_timestamp() if manual else t
        if not periods.is_unique: raise ValueError("Ambiguous label slot")
        origins=pd.date_range(periods.min().normalize(),periods.max().normalize(),freq="MS" if manual else "W-MON")
        if not len(origins): continue
        for j,delay in enumerate(DELAYS[network]):
            i=t.searchsorted(origins-pd.Timedelta(hours=delay),side="right")-1
            valid=(i>=0)
            o=origins[valid]; i=i[valid]
            if not len(o): continue
            lookup=pd.DataFrame(dict(station=key,origin=o,city=meta.inside_2018,role=meta.station_role,
                delay=delay,latest=t[i],last=y[i],age_days=(o-t[i]).total_seconds()/86400,
                mean_history=np.cumsum(y)[i]/(i+1),prior=np.where(i>=1,y[(i-1).clip(0)],np.nan),
                mean3=pd.Series(y).rolling(3).mean().to_numpy()[i],
                prior_days=np.where(i>=1,(t[i]-t[(i-1).clip(0)]).total_seconds()/86400,np.nan),
                lat=meta.lat,lon=meta.lon,sin_month=np.sin(2*np.pi*(o.month-1)/12),
                cos_month=np.cos(2*np.pi*(o.month-1)/12)))
            if manual: lookup["aquifer_confined"]=g.aquifer.to_numpy()[i]=="Semi-Confined/Confined"
            lookup["weather_end"]=o-pd.Timedelta(days=2 if j==0 else 7)
            lookup[WX]=wx.reindex(lookup.weather_end).to_numpy() if meta.inside_2018 else np.nan
            for lead in LEADS[network]:
                target=o+(pd.DateOffset(months=lead) if manual else pd.Timedelta(hours=lead))
                at=periods.get_indexer(target)
                ok=at>=0
                frame=lookup.loc[ok].copy()
                if frame.empty: continue
                frame["target"]=t[at[ok]]
                frame["y"]=y[at[ok]]
                frame["lead"]=lead
                prev=periods.get_indexer(target[ok]-pd.DateOffset(years=1))
                frame["seasonal"]=np.where((prev>=0)&(t[prev.clip(0)]<=frame.latest),y[prev.clip(0)],np.nan)
                # Forecast to the scheduled slot, independent of the future visit day.
                days=(target[ok]-pd.DatetimeIndex(frame.latest)).total_seconds()/86400
                frame["trend"]=frame["last"]+(frame["last"]-frame.prior)*days/frame.prior_days
                parts.append(frame)
    return pd.concat(parts,ignore_index=True)

