"""Freeze once using validation products only."""
import hashlib,json
from pathlib import Path
import pandas as pd
import joblib
ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/"models/phase4"
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    DEST.mkdir(exist_ok=True)
    widths=pd.read_csv(ROOT/"reports/phase3/uncertainty_metrics.csv")
    config=dict(version="phase4-v1",cutoff="2026-01-01",min_gain_percent=5,min_cases=20,min_stations=3,
        acceptance="Both temporal and spatial splits must meet all minima and RMSE must not exceed persistence. Otherwise use persistence. No threshold updates.",
        schedule="Manual month start and Phase 2 six-hour grid for 6/24h; Monday midnight for extended leads per Phase 3.",
        delays_hours={"manual":168,"telemetry":6},weather_delay_days=2,models={})
    for network,lead,model in [("manual",1,"seasonal_with_persistence")]+[("telemetry",h,m) for h,m in [(6,"persistence"),(24,"persistence"),(168,"persistence"),(360,"persistence"),(720,"persistence"),(1440,"HGB"),(2160,"CatBoost")]]:
        path=ROOT/f"models/phase3/{network}_{lead}_B.joblib"
        spec=dict(method=model,features=[],intervals={})
        if model!="persistence":
            art=joblib.load(path)
            assert art["model"]==model
            spec.update(path=str(path.relative_to(ROOT).as_posix()),sha256=sha(path),features=art["features"])
        for method in {model,"persistence"}:
            w=widths[(widths.network==network)&(widths.lead==lead)&(widths.model==method)]
            spec["intervals"][method]={str(r.nominal):r.mean_width_m/2 for r in w.itertuples()}
        config["models"][f"{network}_{lead}"]=spec
    with (DEST/"frozen.json").open("x",encoding="utf8") as f:json.dump(config,f,indent=2)
if __name__=="__main__":main()

