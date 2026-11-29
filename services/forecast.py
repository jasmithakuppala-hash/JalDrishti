"""Read-only forecasting API. Instantiate once per worker and return forecast() as JSON."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
MODELS=ROOT/"models/phase4"

def reliability(network,age_days,width,tolerance,insufficient,missing):
    flags=["retrospective_availability_assumed","location_not_survey_confirmed"]
    if network=="telemetry": flags.append("sensor_reference_unresolved")
    if missing: flags.append("missing_observations")
    if age_days is not None and age_days>(.5 if network=="telemetry" else 40): flags.append("stale_observation")
    if insufficient: flags.append("insufficient_validation")
    if width is None: flags.append("interval_unavailable")
    elif tolerance is None: flags.append("interval_width_tolerance_unspecified")
    elif width>tolerance: flags.append("wide_prediction_interval")
    return flags

class ForecastEngine:
    def __init__(self,root=ROOT):
        self.root=Path(root)
        folder=self.root/"models/phase4"
        frozen=(folder/"frozen.json").read_bytes()
        self.config=json.loads(frozen)
        self.approved={}
        if (folder/"approved.json").exists():
            bundle=json.loads((folder/"approved.json").read_bytes())
            if bundle["freeze_sha256"]!=hashlib.sha256(frozen).hexdigest():raise ValueError("Freeze mismatch")
            self.approved=bundle["methods"]
        r=pd.read_csv(self.root/"reports/phase2/verified_station_register.csv")
        self.stations=r[r.inside_2018&r.district_agrees&r.identity_sites.eq(1)&r.network.isin(["manual","telemetry"])].set_index("station_key")
        w=pd.read_parquet(self.root/"data/phase2/clean/hyderabad_point_daily.parquet").set_index("day").asfreq("D")
        self.weather=pd.DataFrame(dict(rain7=w.rain_mm.rolling(7).sum(),rain30=w.rain_mm.rolling(30).sum(),
            temp7=((w.tmin_c+w.tmax_c)/2).rolling(7).mean(),et7=w.et0_mm.rolling(7).sum()))

    @lru_cache(maxsize=128)
    def history(self,key):
        net=self.stations.loc[key,"network"]
        return self.network_history(key,net)

    @lru_cache(maxsize=256)
    def network_history(self,key,net):
        col="depth_mbgl" if net=="manual" else "sensor_level_m"
        sel=[("station_key","=",key)]
        d=pd.read_parquet(self.root/f"data/phase2/clean/{net}",columns=["observed_at",col],filters=sel)
        bad=pd.read_parquet(self.root/f"reports/phase2/{net}_step_review.parquet",columns=["observed_at"],filters=sel)
        d=d[~d.observed_at.isin(bad.observed_at)].sort_values("observed_at")
        if net=="telemetry":
            d_h0 = d[(d.observed_at.dt.minute==0)&(d.observed_at.dt.hour%6==0)]
            if len(d_h0) >= 10:
                d = d_h0
            else:
                d_alt = d[(d.observed_at.dt.minute==0)&(d.observed_at.dt.hour%6==3)]
                if len(d_alt) >= 10:
                    d = d_alt
                else:
                    d = d[d.observed_at.dt.minute==0]
        return d.set_index("observed_at")[col]

    @lru_cache(maxsize=4)
    def estimator(self,code):
        s=self.config["models"][code]; path=self.root/s["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=s["sha256"]: raise ValueError("Model hash mismatch")
        return joblib.load(path)["estimator"]

    def batch(self,key,origins,lead,method):
        meta=self.stations.loc[key];net=meta.network; manual=net=="manual"
        o=pd.DatetimeIndex(origins); target=o+(pd.DateOffset(months=lead) if manual else pd.Timedelta(hours=lead))
        h=self.history(key);t=h.index; y=h.to_numpy()
        i=t.searchsorted(o-pd.Timedelta(hours=self.config["delays_hours"][net]),side="right")-1
        result=pd.DataFrame(dict(origin=o,target=target,last=np.nan,pred=np.nan,latest=pd.NaT,missing=True))
        valid=i>=0
        if not valid.any():return result
        i=i[valid]; origins=o[valid]; last=y[i]; latest=t[i]
        result.loc[valid,"last"]=last
        result.loc[valid,"latest"]=latest.to_numpy()
        missing=i<2
        if method=="persistence": pred=last.copy()
        elif method=="seasonal_with_persistence":
            idx=t.to_period("M").get_indexer(target[valid].to_period("M")-12)
            usable=(idx>=0)&(idx<=i)
            pred=np.where(usable,y[idx.clip(0)],last);missing|=~usable
        else:
            code=f"{net}_{lead}"
            X=pd.DataFrame(dict(last=last,prior=np.where(i>0,y[(i-1).clip(0)],np.nan),
                mean3=h.rolling(3).mean().to_numpy()[i],mean_history=np.cumsum(y)[i]/(i+1),
                age_days=(origins-latest).total_seconds()/86400,lat=meta.lat,lon=meta.lon,
                sin_month=np.sin(2*np.pi*(origins.month-1)/12),cos_month=np.cos(2*np.pi*(origins.month-1)/12)))
            X[self.weather.columns]=self.weather.reindex(origins.normalize()-pd.Timedelta(days=2)).to_numpy()
            missing|=X.isna().any(axis=1).to_numpy()
            pred=last+self.estimator(code).predict(X[self.config["models"][code]["features"]])
        result.loc[valid,"pred"]=pred
        result.loc[valid,"missing"]=missing
        return result

    def forecast(self,station_key,origin,lead,width_tolerance_m=None):
        if station_key not in self.stations.index:
            raise KeyError(f"Unknown station key: {station_key}")
        meta=self.stations.loc[station_key]; net=meta.network;code=f"{net}_{lead}"
        if code not in self.approved:
            supported=[int(k.split("_")[1]) for k in self.approved if k.startswith(net+"_")]
            raise ValueError(f"Unsupported lead {lead} for network '{net}'. Supported horizons: {supported}")
        decision=self.approved[code];o=pd.Timestamp(origin)
        if pd.isna(o) or o.tz is not None or o!=o.floor("h"):raise ValueError("Expected source-clock timestamp on an issuance slot")
        if net=="manual" and (o.day!=1 or o.hour):raise ValueError("Expected month start")
        if net=="telemetry" and (o.hour%6 or (lead>24 and (o.weekday()!=0 or o.hour))):raise ValueError("Unsupported issuance slot")
        if o<pd.Timestamp(self.config["cutoff"]):raise ValueError("Origin predates frozen model")
        if width_tolerance_m is not None and (not np.isfinite(width_tolerance_m) or width_tolerance_m<=0):raise ValueError("Invalid width tolerance")
        method=decision["method"]; row=self.batch(station_key,[o],lead,method).iloc[0]
        pred=None if pd.isna(row.pred) else float(row.pred)
        radii=self.config["models"][code]["intervals"][method]
        intervals={k:[pred-v,pred+v] for k,v in radii.items()} if pred is not None else {}
        age=None if pd.isna(row.latest) else (o-row.latest).total_seconds()/86400
        history=self.history(station_key).loc[:o-pd.Timedelta(hours=self.config["delays_hours"][net])].tail(3)
        cutoff=o-pd.Timedelta(hours=self.config["delays_hours"][net])
        if net=="telemetry":
            expected=pd.date_range(end=cutoff.floor("6h"),periods=3,freq="6h")
            missing=not expected.isin(history.index).all()
        else:
            expected=pd.period_range(end=o.to_period("M")-1,periods=3,freq="M")
            missing=not expected.isin(history.index.to_period("M")).all()
        return dict(station_key=station_key,station_id=str(meta.site),name=meta.label,network=net,
            latitude=float(meta.lat),longitude=float(meta.lon),station_role=meta.station_role,
            origin=o.isoformat(),target_date=row.target.isoformat(),lead=lead,horizon_unit="months" if net=="manual" else "hours",
            supported_horizons=[int(k.split("_")[1]) for k in self.approved if k.startswith(net+"_")],
            history=[dict(time=t.isoformat(),value=float(v)) for t,v in history.items()],predicted_value=pred,
            intervals=intervals,model=method,version=self.config["version"],unit="m",
            reference="below ground level" if net=="manual" else "signed telemetry; vertical reference unresolved",
            disclaimer="Sensor values reflect signed telemetry with unresolved vertical datum for telemetry stations, or depth below ground level for manual stations. Predictions reflect statistical persistence; no ward-level spatial interpolation or aquifer depletion claims are made.",
            age_days=age,availability_delay_hours=self.config["delays_hours"][net],
            flags=reliability(net,age,2*radii["0.9"] if intervals else None,width_tolerance_m,decision["insufficient_validation"],row.missing or missing))

    def list_stations(self, network=None):
        """List verified station metadata, optionally filtered by network ('manual' or 'telemetry')."""
        df = self.stations
        if network is not None:
            if network not in ("manual", "telemetry"):
                raise ValueError("network must be 'manual' or 'telemetry'")
            df = df[df.network == network]
        return [
            dict(
                station_key=k,
                station_id=str(r.site),
                name=r.label,
                network=r.network,
                latitude=float(r.lat),
                longitude=float(r.lon),
                station_role=r.station_role,
                supported_horizons=[int(c.split("_")[1]) for c in self.approved if c.startswith(r.network + "_")],
            )
            for k, r in df.iterrows()
        ]

    def get_station(self, station_key):
        """Retrieve verified station record by key."""
        if station_key not in self.stations.index:
            raise KeyError(f"Unknown station key: {station_key}")
        r = self.stations.loc[station_key]
        return dict(
            station_key=station_key,
            station_id=str(r.site),
            name=r.label,
            network=r.network,
            latitude=float(r.lat),
            longitude=float(r.lon),
            station_role=r.station_role,
            supported_horizons=[int(c.split("_")[1]) for c in self.approved if c.startswith(r.network + "_")],
        )

