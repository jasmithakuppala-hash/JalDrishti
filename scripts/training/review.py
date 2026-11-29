"""Summarize saved validation results and cross-check independently mapped wells."""
import json,re
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import Pool
from panels import ROOT,OUT,ART,make_panels
from train import training,fit

def identities():
    source=json.loads((ROOT/"data/reference/phase3_gwd_city.json").read_bytes())
    reg=pd.read_csv(ROOT/"reports/phase2/verified_station_register.csv")
    man=reg[reg.network=="manual"]
    def norm(x): return re.sub("[^a-z0-9]","",str(x).lower())
    pairs=[]
    for f in source["features"]:
        a=f["attributes"]; g=f["geometry"]
        lat=np.deg2rad(man.lat); lat0=np.deg2rad(g["y"])
        dist=12742*np.arcsin(np.sqrt(np.sin((lat-lat0)/2)**2+np.cos(lat)*np.cos(lat0)*np.sin(np.deg2rad(man.lon-g["x"])/2)**2))
        name=man.label.map(norm).isin([norm(a["Village"]),norm(a["Location"])])
        for i in man.index[name|(dist<.1)]:
            r=man.loc[i]
            pairs.append(dict(manual_key=r.station_key,manual_id=r.site,survey_id=a["Well_ID"],label=r.label,survey_village=a["Village"],
              km=dist[i],name_match=name[i],first_seen=r.first_seen,district_agrees=r.district_agrees,inside=r.inside_2018))
    pd.DataFrame(pairs).to_csv(OUT/"independent_station_check.csv",index=False)

def main():
    identities()
    b=pd.read_csv(OUT/"model_benchmark.csv")
    s=pd.read_csv(OUT/"horizon_comparison.csv")
    rows=[]; cards=[]
    for net in ["manual","telemetry"]:
        p=pd.read_parquet(OUT/f"{net}_validation_predictions.parquet")
        for r in s[s.network.eq(net)].itertuples():
            g=p[(p.lead==r.lead)&(p.track==r.track)&(p.scope==r.scope)&(p.model==r.model)]
            base=b[(b.network==net)&(b.lead==r.lead)&(b.area=="Hyderabad")&(b.delay_hours==(168 if net=="manual" else 6))]
            ref=base[base.model=="persistence"].sort_values("fold")
            win=base[(base.model==r.model)&(base.scope==r.scope)&(base.track==r.track)].sort_values("fold")
            rows.append(dict(network=net,lead=r.lead,track=r.track,model=r.model,scope=r.scope,n=len(g),stations=g.station.nunique(),
                 persistence_mae=ref.mae.mean(),selected_mae=r.mean_fold_mae,folds_beating_persistence=int((win.mae.to_numpy()<ref.mae.to_numpy()).sum())))
            cards.append(f"### {net} · {r.lead} {'months' if net=='manual' else 'hours'} · Track {r.track}\n\n{r.scope} {r.model}. Validation used {len(g):,} outcomes from {g.station.nunique()} development stations. Equal-fold MAE {r.mean_fold_mae:.3f} m. Artifact: {net}_{r.lead}_{r.track}.joblib.")
        g=p.merge(s[s.track.eq("B")][["lead","model","scope","network","track"]])
        fig,axes=plt.subplots(1,3,figsize=(14,4),layout="constrained")
        sample=g.sample(min(3500,len(g)),random_state=17)
        axes[0].scatter(sample.y,sample.pred,s=3,alpha=.35); lim=[min(sample.y.min(),sample.pred.min()),max(sample.y.max(),sample.pred.max())]
        axes[0].plot(lim,lim,color="gray");axes[0].set(xlabel="Observed (m)",ylabel="Forecast (m)",title="Paired validation outcomes")
        axes[1].scatter(sample.pred,sample.y-sample.pred,s=3,alpha=.35);axes[1].axhline(0,color="gray");axes[1].set(xlabel="Forecast (m)",ylabel="Observed minus forecast (m)",title="Residuals")
        v=pd.DataFrame(rows).query("network==@net and track=='B'").set_index("lead")
        v[["persistence_mae","selected_mae"]].plot.bar(ax=axes[2]);axes[2].set(ylabel="Equal-fold MAE (m)",xlabel="Horizon (hours)" if net=="telemetry" else "Horizon (months)",title="Persistence and selected method")
        fig.suptitle(f"{net.title()} • retrospective Hyderabad validation");fig.savefig(OUT/f"{net}_diagnostics.png",dpi=140);plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT/"selected_validation.csv",index=False)
    (ART/"MODEL_CARDS.md").write_text("# Provisional research models\n\nManual outputs are mbgl. Telemetry outputs retain the signed sensor reference. Strict predictors are calendar-only. Retrospective regressors predict a correction added to the last available reading. Baseline artifacts specify a deterministic rule. All artifacts are refitted through the pre-2026 cutoff and have no Phase 4 score. Eligible stations must pass the frozen Phase 2 screen. Reporting delays are assumed. Use the feature order stored in the artifact.\n\n"+"\n\n".join(cards),encoding="utf8")
    panel=make_panels("telemetry")
    interval_scores=[]
    for r in s[(s.network=="telemetry")&(s.track=="B")&(s.scope!="baseline")].itertuples():
        data=panel[(panel.lead==r.lead)&(panel.delay==6)]
        jan,july=map(pd.Timestamp,["2025-01-01","2025-07-01"])
        tr=training(data,jan,r.scope,6)
        cols=joblib.load(ART/f"telemetry_{r.lead}_B.joblib")["features"]
        frozen=fit(r.model,cols,tr,"B")
        city=data[data.city&data.role.eq("development")]
        cal=city[(city.origin>=jan)&(city.target+pd.Timedelta(hours=6)<july)]
        evaluation=city[city.origin>=july]
        assert tr.target.max()+pd.Timedelta(hours=6)<cal.origin.min() and cal.target.max()<evaluation.origin.min()
        residual=np.sort(abs(cal.y-cal["last"]-frozen.predict(cal[cols])))
        center=evaluation["last"]+frozen.predict(evaluation[cols])
        for level in (.8,.9):
            q=residual[int(np.ceil((len(cal)+1)*level))-1]
            interval_scores.append(dict(network="telemetry",lead=r.lead,model=r.model,nominal=level,calibration_n=len(cal),
                calibration_stations=cal.station.nunique(),n=len(evaluation),stations=evaluation.station.nunique(),
                coverage=(abs(evaluation.y-center)<=q).mean(),mean_width_m=2*q))
            evaluation[["station","origin","target"]].assign(lower=center-q,upper=center+q).to_parquet(
                OUT/f"intervals_telemetry_{r.lead}_{r.model}_{level}.parquet",index=False)
    scores=pd.read_csv(OUT/"uncertainty_metrics.csv")
    pd.concat([scores[scores.model=="persistence"],pd.DataFrame(interval_scores)]).to_csv(OUT/"uncertainty_metrics.csv",index=False)
    for path in ART.glob("*.joblib"):
        a=joblib.load(path)
        if a["model"]!="CatBoost":continue
        g=panel[(panel.lead==a["lead"])&(panel.delay==6)&panel.city&(panel.role=="development")].sample(100,random_state=17)
        model=a["estimator"]; z=model[:-1].transform(g[a["features"]])
        values=model[-1].get_feature_importance(Pool(z),type="ShapValues")
        assert np.allclose(values.sum(axis=1),model[-1].predict(z))
        pd.DataFrame({"feature":a["features"],"mean_abs_shap_m":np.abs(values[:,:-1]).mean(axis=0)}).to_csv(OUT/f"{path.stem}_shap.csv",index=False)

if __name__=="__main__": main()

