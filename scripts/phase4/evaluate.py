"""One locked evaluation. No fitting or recalibration."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from services.forecast import ForecastEngine,ROOT,MODELS
import numpy as np
import pandas as pd

def main():
    engine=ForecastEngine()
    metrics=[]; selections={}
    for code,spec in engine.config["models"].items():
        net,raw=code.split("_");lead=int(raw);method=spec["method"];frames=[]
        for split,role in [("test","development"),("spatial_test","spatial_test")]:
            if net=="manual" or lead in (6,24):
                v=pd.read_parquet(ROOT/f"data/phase2/forecast/{net}/{split}/examples.parquet",filters=[("horizon","=",lead)])
                sites=v.groupby("station_key")
            else:
                groups=[]
                for key in engine.stations.query("network==@net and station_role==@role").index:
                    h=engine.history(key)
                    origin=h.index-pd.Timedelta(hours=lead)
                    ok=(origin>=pd.Timestamp("2026-01-01"))&(origin.weekday==0)&(origin.hour==0)
                    if ok.any():groups.append((key,pd.DataFrame(dict(forecast_origin=origin[ok],target_value=h.to_numpy()[ok]))))
                sites=groups
            scored=[]
            for key,v in sites:
                assert engine.stations.loc[key,"station_role"]==role
                out=engine.batch(key,v.forecast_origin,lead,method)
                scored.append(out.assign(actual=v.target_value.to_numpy(),station=key))
            d=pd.concat(scored);n_requested=len(d);d=d.dropna(subset=["pred","last"])
            for m in dict.fromkeys([method,"persistence"]):
                err=d.actual-(d.pred if m==method else d["last"])
                ref=d.actual-d["last"];mae=abs(err).mean();rmse=np.sqrt((err**2).mean())
                row=dict(network=net,lead=lead,split=split,method=m,n=len(d),requested=n_requested,stations=d.station.nunique(),
                    mae=mae,rmse=rmse,gain_pct=100*(1-mae/abs(ref).mean()) if abs(ref).mean()>0 else np.nan)
                for level,q in spec["intervals"][m].items():
                    row["coverage_"+level]=(abs(err)<=q).mean();row["width_"+level]=2*q
                metrics.append(row)
                if m==method:frames.append((row,rmse<=np.sqrt((ref**2).mean())))
        insufficient=any(r["n"]<engine.config["min_cases"] or r["stations"]<engine.config["min_stations"] for r,_ in frames)
        passed=not insufficient and all(ok and r["gain_pct"]>=engine.config["min_gain_percent"] for r,ok in frames)
        selections[code]=dict(method=method if passed else "persistence",insufficient_validation=insufficient)
    out=ROOT/"reports/phase4";out.mkdir(exist_ok=True)
    pd.DataFrame(metrics).to_csv(out/"final_metrics.csv",index=False)
    (MODELS/"approved.json").write_text(json.dumps(dict(freeze_sha256=hashlib.sha256((MODELS/"frozen.json").read_bytes()).hexdigest(),methods=selections),indent=2))
if __name__=="__main__":main()

