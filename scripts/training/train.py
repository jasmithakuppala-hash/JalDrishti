"""Rolling-origin direct forecasts. All configurations are fixed before validation."""
import os
for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[var]="2"
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from panels import ROOT,OUT,ART,make_panels,CAL,HIST,WX,GEO,END,LEADS,DELAYS

def estimator(name):
    models={"ridge":lambda:Ridge(alpha=10),"RF":lambda:RandomForestRegressor(n_estimators=24,max_depth=6,min_samples_leaf=12,n_jobs=2,random_state=17),
      "HGB":lambda:HistGradientBoostingRegressor(max_iter=35,max_leaf_nodes=9,early_stopping=False,random_state=17),
      "XGB":lambda:XGBRegressor(n_estimators=35,max_depth=3,n_jobs=2,random_state=17),
      "LGBM":lambda:LGBMRegressor(n_estimators=35,num_leaves=9,verbosity=-1,n_jobs=2,random_state=17),
      "CatBoost":lambda:CatBoostRegressor(iterations=35,depth=4,verbose=False,allow_writing_files=False,thread_count=2,random_seed=17)}
    return make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler(),models[name]())

def scores(g,p):
    ok=np.isfinite(p)
    g=g.loc[ok]; p=np.asarray(p)[ok]
    if not len(g): return {}
    y=g.y.to_numpy(); last=g["last"].to_numpy(); err=np.abs(y-p); ref=np.abs(y-last).mean()
    moves=(y!=last)&(p!=last)
    return dict(n=len(g),stations=g.station.nunique(),origins=g.origin.nunique(),mae=err.mean(),rmse=np.sqrt(np.mean(err**2)),
       median_ae=np.median(err),r2=1-np.sum(err**2)/np.sum((y-y.mean())**2) if len(y)>=20 and np.std(y)>1e-8 else np.nan,
       improvement_pct=100*(1-err.mean()/ref) if ref>0 else np.nan,
       direction_n=int(moves.sum()),direction_accuracy=np.mean(np.sign((y-last)[moves])==np.sign((p-last)[moves])) if moves.sum()>=20 else np.nan)

def configs(network,delay):
    aq=["aquifer_confined"] if network=="manual" else []
    full=CAL+HIST+WX+GEO+aq
    yield ("B","baseline",None,[])
    names=["ridge"] if network=="manual" else ["ridge","RF","HGB","XGB","LGBM","CatBoost"]
    for scope in ["city","regional"]:
        for track,cols in [("A",CAL),("B",full)]:
            for name in names:
                if delay!=DELAYS[network][0] and (track=="A" or name!="ridge"): continue
                yield track,scope,name,cols
    if delay==DELAYS[network][0]:
        for removed in [WX[:2],WX[2:],GEO]+([aq] if aq else []):
            yield "B","city","ridge_minus_"+removed[0], [c for c in full if c not in removed]

def training(frame,start,scope,delay):
    pool=frame[frame.role.eq("development")&(frame.target+pd.Timedelta(hours=delay)<start)]
    if scope=="city": pool=pool[pool.city]
    return pool.sample(min(10000,len(pool)),random_state=17) if len(pool)>10000 else pool

def fit(name,cols,tr,track):
    model=estimator(name.split("_minus")[0])
    model.fit(tr[cols],tr.y-(tr["last"] if track=="B" else 0))
    return model

def run(network):
    panel=make_panels(network)
    rows=[]; stations=[]; preds=[]; fits=[]; feasible=[]; saved=[]; intervals=[]; explanations=[]
    starts=list(map(pd.Timestamp,["2025-07-01","2025-10-01"] if network=="manual" else ["2025-01-01","2025-07-01"]))
    for (lead,delay),frame in panel.groupby(["lead","delay"]):
        print(network,lead,delay,flush=True)
        folds=[]
        for start,stop in zip(starts,starts[1:]+[END]):
            ev=frame[(frame.origin>=start)&(frame.origin<stop)]
            city=ev[ev.city & ev.role.eq("development")]
            tr=training(frame,start,"city",delay)
            folds.append((start,ev))
            feasible.append(dict(network=network,lead=lead,delay_hours=delay,fold=str(start.date()),train=len(tr),n=len(city),stations=city.station.nunique(),origins=city.origin.nunique()))
        if any(r["n"]<15 or r["stations"]<3 or r["train"]<40 or r["origins"]<2 for r in feasible[-2:]): continue
        for start,ev in folds:
            for track,scope,name,cols in configs(network,delay):
                tr=training(frame,start,scope,delay)
                if name:
                    model=fit(name,cols,tr,track)
                    prediction=model.predict(ev[cols])+(ev["last"].to_numpy() if track=="B" else 0)
                    methods={name:prediction}
                    fits.append(dict(network=network,lead=lead,delay=delay,fold=start,model=name,scope=scope,track=track,
                       max_train_target=tr.target.max(),max_train_available=tr.target.max()+pd.Timedelta(hours=delay),n=len(tr),stations=tr.station.nunique(),train_roles="|".join(tr.role.unique())))
                else:
                    methods={k:ev[v].to_numpy() for k,v in [("persistence","last"),("historical_mean","mean_history"),("seasonal_naive","seasonal"),("linear_trend","trend")]}
                    methods["seasonal_with_persistence"]=ev.seasonal.fillna(ev["last"]).to_numpy()
                for method,p in methods.items():
                    info=dict(network=network,lead=lead,delay_hours=delay,fold=start,track=track,scope=scope,model=method)
                    for area,mask in [("Hyderabad",ev.city&ev.role.eq("development")),("Hyderabad_spatial",ev.city&ev.role.eq("spatial_validation")),("Telangana",ev.role.eq("development"))]:
                        part=ev[mask]; pv=p[mask.to_numpy()]
                        score=scores(part,pv)
                        if score: rows.append(dict(**info,area=area,**score))
                        if area.startswith("Hyderabad"):
                            part=part.assign(pred=pv)
                            for key,g in part.groupby("station"):
                                score=scores(g,g.pred)
                                if score: stations.append(dict(**info,area=area,station=key,**score))
                            if area=="Hyderabad" and delay==DELAYS[network][0] and "_minus" not in method:
                                preds.append(part[["origin","target","station","y","last","pred"]].assign(**info))
        # Forward empirical intervals around persistence. Earlier residual labels must have arrived.
        if delay==DELAYS[network][0]:
            first=folds[0][1]; second=folds[1][1]
            cal=first[first.city&first.role.eq("development")&(first.target+pd.Timedelta(hours=delay)<starts[1])]
            test=second[second.city&second.role.eq("development")]
            for level in (.8,.9):
                if len(cal)<50 or cal.origin.nunique()<6: continue
                errors=np.sort(abs(cal.y-cal["last"])); q=errors[min(len(cal)-1,int(np.ceil((len(cal)+1)*level))-1)]
                intervals.append(dict(network=network,lead=lead,model="persistence",nominal=level,calibration_n=len(cal),calibration_stations=cal.station.nunique(),
                    n=len(test),stations=test.station.nunique(),coverage=(abs(test.y-test["last"])<=q).mean(),mean_width_m=2*q))
                band=test[["station","origin","target"]].assign(lower=test["last"]-q,upper=test["last"]+q)
                band.to_parquet(OUT/f"intervals_{network}_{lead}_{level}.parquet",index=False)
        if delay!=DELAYS[network][0]: continue
        recent=pd.DataFrame(rows)
        recent=recent[(recent.lead==lead)&(recent.delay_hours==delay)&recent.area.eq("Hyderabad")&~recent.model.str.contains("_minus")]
        for track in ["A","B"]:
            comp=recent[recent.track.eq(track)&~recent.model.isin(["seasonal_naive","linear_trend"])]
            best=comp.groupby(["scope","model"]).mae.mean().idxmin()
            scope,name=best
            cols=next((fs for t,s,n,fs in configs(network,delay) if (t,s,n)==(track,scope,name)),[])
            tr=training(frame,END,scope,delay)
            model=fit(name,cols,tr,track) if cols else None
            artifact=dict(network=network,lead=int(lead),delay_hours=int(delay),track=track,model=name,features=cols,
                estimator=model,residual_target=track=="B" and bool(cols),baseline_input={"persistence":"last","historical_mean":"mean_history","seasonal_with_persistence":"seasonal if observed else last"}.get(name))
            joblib.dump(artifact,ART/f"{network}_{lead}_{track}.joblib")
            saved.append(dict(network=network,lead=lead,track=track,scope=scope,model=name,mean_fold_mae=comp.groupby(["scope","model"]).mae.mean().min()))
            if name=="ridge":
                # Exact interventional linear SHAP on scaled features against the refit training mean (zero).
                v=tr.sample(min(50,len(tr)),random_state=17)
                z=model[:-1].transform(v[cols]); contrib=z*model[-1].coef_
                for k,c in enumerate(cols):
                    explanations.append(dict(network=network,lead=lead,track=track,model=name,feature=c,mean_abs_shap_m=np.abs(contrib[:,k]).mean(),n=len(v)))
            elif name in ("CatBoost","XGB","RF","LGBM"):
                for c,value in zip(cols,model[-1].feature_importances_):
                    explanations.append(dict(network=network,lead=lead,track=track,model=name,feature=c,native_importance=value))
    for file,items in [("model_benchmark",rows),("station_level_metrics",stations),("feasibility",feasible),("fit_audit",fits),("horizon_comparison",saved),("uncertainty_metrics",intervals),("feature_importance",explanations)]:
        pd.DataFrame(items).to_pickle(OUT/f"{network}_{file}.pkl")
    pd.concat(preds).to_parquet(OUT/f"{network}_validation_predictions.parquet",index=False)

if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True);ART.mkdir(parents=True,exist_ok=True)
    for network in LEADS: run(network)
    for key in ["model_benchmark","station_level_metrics","feasibility","fit_audit","horizon_comparison","uncertainty_metrics","feature_importance"]:
        frame=pd.concat([pd.read_pickle(OUT/f"{n}_{key}.pkl") for n in LEADS],ignore_index=True)
        frame.to_csv(OUT/f"{key}.csv",index=False)
    b=pd.read_csv(OUT/"model_benchmark.csv")
    b[b.model.str.startswith("ridge")&b.scope.eq("city")&b.track.eq("B")].to_csv(OUT/"feature_ablation.csv",index=False)

