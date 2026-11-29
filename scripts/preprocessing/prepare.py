"""Build Phase 2 artifacts from the fingerprinted local snapshot. No model fitting."""
import hashlib
import json
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as ac

from geography import register
from features import build_examples
from dictionary import write_dictionary

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"data"/"phase2"
OUT=ROOT/"reports"/"phase2"
AUDIT=ROOT/"reports"/"audit"/"dataset_summary.csv"


def hashes():
    summary=pd.read_csv(AUDIT,keep_default_na=False)
    assert len(summary)==15
    result=[]
    for r in summary.itertuples():
        with (ROOT/r.file).open("rb") as f:
            value=hashlib.file_digest(f,"sha256").hexdigest()
        if value!=r.sha256:
            raise ValueError(f"Phase 1 checksum mismatch: {r.file}")
        result.append(dict(file=r.file,phase1_sha256=r.sha256,verified_sha256=value))
    return result


def export(db,query,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    literal=path.as_posix().replace("'","''")
    db.execute(f"COPY ({query}) TO '{literal}' (FORMAT PARQUET, COMPRESSION ZSTD)").fetchall()


def clean(db,stations):
    lookup=stations[["network","district","site","lat","lon","station_key"]]
    db.register("registry",lookup)
    summary=pd.read_csv(AUDIT,keep_default_na=False)
    families={"manual":"manual","gw telemetry":"telemetry","rain telemetry":"gauge"}
    totals=[]
    for r in summary[summary.kind.isin(families)].itertuples():
        network=families[r.kind]
        manual=network=="manual"
        n=int(r.columns)
        names=[f"c{i}" for i in range(n)]
        table=ac.open_csv(ROOT/r.file,read_options=ac.ReadOptions(column_names=names,skip_rows=1,encoding=r.encoding),
            convert_options=ac.ConvertOptions(column_types={k:pa.string() for k in names},strings_can_be_null=False))
        db.register("src",table)
        db.execute("create or replace temp table raw as select row_number() over() as source_row,* from src").fetchall()
        db.unregister("src")
        district,site,lat,lon=(2,0,6,7) if manual else (6,1,16,17)
        fmt="%d-%m-%Y" if manual else "%d-%m-%Y %H:%M"
        timecol=n-2
        measurement={"manual":"depth_mbgl","telemetry":"sensor_level_m","gauge":"rain_mm"}[network]
        natural="c0" if manual else "c6,c1"
        payload=", ".join(names if manual else names[1:])
        # Compare full original payload only among repeated natural keys.
        db.execute(f"""create or replace temp table repeated as select {natural},c{timecol} from raw
            group by all having count(*)>1""").fetchall()
        db.execute(f"""create or replace temp table adjudicated as
            select source_row,row_number() over(partition by {payload} order by source_row) repeat_index,
            count(distinct row({payload})) over(partition by {natural},c{timecol}) alternatives
            from raw join repeated using({natural},c{timecol})""").fetchall()
        extra=("c3 as mandal, c10 as aquifer, try_cast(c9 as double) as well_depth_m" if manual else
               "c8 as mandal, NULL::varchar as aquifer,NULL::double as well_depth_m")
        rule=("when value<0 then 'negative_depth_review' when value>well_depth_m then 'deeper_than_well'" if manual else
              "when abs(value)>500 then 'magnitude_review_500m'" if network=="telemetry" else
              "when value<0 then 'negative_rain' when value>300 then 'hourly_rain_review_300mm'")
        serial="NULL::varchar" if manual else "c0"
        db.execute(f"""create or replace temp table classified as with base as (
          select '{r.file}' source_file,source_row,{serial} source_serial,station_key,c{district} as district,
            c{site} as reported_id,c{lat}::double latitude,c{lon}::double longitude,
            try_strptime(c{timecol},'{fmt}') observed_at,c{n-1} raw_reading,try_cast(c{n-1} as double) as value,
            {extra},coalesce(repeat_index,1) repeat_index,coalesce(alternatives,1) alternatives
          from raw left join adjudicated using(source_row)
          left join registry on network='{network}' and district=c{district} and site=c{site}
            and lat=c{lat}::double and lon=c{lon}::double)
          select *,case when repeat_index>1 then 'duplicate_payload'
            when alternatives>1 then 'conflicting_key_or_metadata' when station_key is null then 'unmapped_identity'
            when observed_at is null then 'invalid_time' when lower(trim(raw_reading))='dry' then 'dry_well'
            when value is null or not isfinite(value) then 'missing_or_nonnumeric'
            {rule} else 'retained' end disposition from base""").fetchall()
        target=DATA/"clean"/network/(Path(r.file).stem+".parquet")
        export(db,f"""select source_file,source_row,source_serial,station_key,district,reported_id,latitude,longitude,
            observed_at,value as {measurement},mandal,aquifer,well_depth_m
            from classified where disposition='retained' order by station_key,observed_at""",target)
        export(db,"select * from classified where disposition<>'retained' order by source_row",
               DATA/"quarantine"/network/target.name)
        counts=db.sql("select disposition,count(*) from classified group by 1").fetchall()
        assert sum(k for _,k in counts)==int(r.rows)
        totals.extend(dict(source=r.file,network=network,disposition=d,rows=k) for d,k in counts)
        print(r.file,counts,flush=True)
    db.unregister("registry")
    return totals


def weather():
    clean_dir=DATA/"clean"
    clean_dir.mkdir(parents=True,exist_ok=True)
    p=next(ROOT.glob("open-meteo*.csv"))
    point=pd.read_csv(p,skiprows=3,parse_dates=[0])
    point.columns=["day","rain_mm","tmax_c","tmin_c","et0_mm"]
    point.to_parquet(clean_dir/"hyderabad_point_daily.parquet",index=False)
    p=ROOT/"Telangana_combined_weather_data.csv"
    mandal=pd.read_csv(p,keep_default_na=False)
    mandal.columns=["district","mandal","day","rain_mm","tmin_c","tmax_c","rhmin_pct","rhmax_pct","windmin_kmh","windmax_kmh"]
    mandal.day=pd.to_datetime(mandal.day,format="%d-%b-%y")
    flags={"temperature":mandal.tmin_c.gt(mandal.tmax_c)|(mandal.tmax_c<0),
           "humidity":(mandal.rhmin_pct<0)|(mandal.rhmax_pct>100)|(mandal.rhmin_pct>mandal.rhmax_pct),
           "wind":(mandal.windmin_kmh<0)|(mandal.windmin_kmh>mandal.windmax_kmh),
           "rain":mandal.rain_mm.lt(0)}
    cols={"temperature":["tmin_c","tmax_c"],"humidity":["rhmin_pct","rhmax_pct"],"wind":["windmin_kmh","windmax_kmh"],"rain":["rain_mm"]}
    issue=pd.Series("",index=mandal.index)
    for label,mask in flags.items():
        issue.loc[mask]+=label+"|"
    bad=mandal.loc[issue.ne("")].assign(reason=issue[issue.ne("")].str.rstrip("|"))
    bad.to_parquet(DATA/"quarantine"/"mandal_weather.parquet",index=False)
    for label,mask in flags.items():
        mandal.loc[mask,cols[label]]=np.nan
    mandal.to_parquet(clean_dir/"mandal_daily.parquet",index=False)
    imd=pd.read_csv(ROOT/"rainfall_districtwise_daily_imd.csv",usecols=["State","District","Date","Daily Actual","Daily Category"],keep_default_na=False)
    imd.columns=["state","district","day","rain_source_units","category"]
    imd.day=pd.to_datetime(imd.day)
    imd.loc[imd.category.eq("ND"),"rain_source_units"]=np.nan
    imd.to_parquet(clean_dir/"imd_district_daily.parquet",index=False)
    return point,mandal,{"mandal_rows":len(mandal),"mandal_flagged_rows":len(bad),"imd_rows":len(imd),"imd_nd":int(imd.category.eq("ND").sum()),"point_days":len(point)}


def diagnostics(db,st,near):
    gaps=[]
    for network in ("manual","telemetry","gauge"):
        glob=(DATA/"clean"/network/"*.parquet").as_posix()
        db.execute(f"create or replace temp view {network} as select * from read_parquet('{glob}')").fetchall()
        unit={"manual":"month","telemetry":"hour","gauge":"hour"}[network]
        h=6 if network=="telemetry" else 1
        grid={"manual":"true","telemetry":"minute(observed_at)=0 and hour(observed_at)%6=0","gauge":"minute(observed_at)=0"}[network]
        # Generate compact gap intervals including wholly rejected or empty edge slots.
        bounds=st.loc[st.network.eq(network),["station_key","first_seen","last_seen"]]
        db.register("source_bounds",bounds)
        if network=="manual":
            lo="date_trunc('month',first_seen::timestamp)"
            hi="date_trunc('month',last_seen::timestamp)"
        else:
            lo=f"epoch_ms((ceil(epoch(first_seen::timestamp)/{h*3600})*{h*3600000})::bigint)"
            hi=f"epoch_ms((floor(epoch(last_seen::timestamp)/{h*3600})*{h*3600000})::bigint)"
        step=f"interval '{h} {unit}'"
        result=db.sql(f"""with bounds as (select station_key,{lo} lo,{hi} hi from source_bounds),
            slots as (select distinct station_key,date_trunc('{unit}',observed_at) t from {network} where {grid}
            union all select station_key,lo-{step} from bounds where lo<=hi
            union all select station_key,hi+{step} from bounds where lo<=hi),
            ordered as (select *,lag(t) over(partition by station_key order by t) prev from slots)
            select '{network}' network,station_key,prev+{step} first_missing,t-{step} last_missing,
            (date_diff('{unit}',prev,t)//{h}-1) missing_slots from ordered where t>prev+{step}""").df()
        gaps.append(result)
        db.unregister("source_bounds")
    pd.concat(gaps).to_parquet(OUT/"missing_periods.parquet",index=False)
    db.register("near",near)
    overlap=db.sql("""with gw as (select distinct station_key,observed_at::date d from manual union all
            select distinct station_key,observed_at::date d from telemetry),
        rain as (select distinct station_key,observed_at::date d from gauge),
        shared as (select n.station_key,n.gauge_key,count(*) shared_observation_days from near n
            join gw on gw.station_key=n.station_key join rain on rain.station_key=n.gauge_key and rain.d=gw.d
            group by 1,2)
        select n.*,coalesce(shared_observation_days,0) shared_observation_days from near n
        left join shared using(station_key,gauge_key) order by station_key,distance_rank""").df()
    overlap.to_csv(OUT/"nearby_rain_gauges.csv",index=False)
    # Review sudden changes relative to the immediately previous retained observation.
    for network,col,limit in [("telemetry","sensor_level_m","interval '6 hours'"),("manual","depth_mbgl","interval '40 days'")]:
        export(db,f"""with x as (select station_key,observed_at,source_file,source_row,{col} as value,
            lag({col}) over w prior_value,lag(observed_at) over w prior_time from {network}
            window w as (partition by station_key order by observed_at))
            select *,value-prior_value change_m from x where abs(value-prior_value)>20 and observed_at-prior_time<={limit}""",
            OUT/f"{network}_step_review.parquet")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    before=hashes()
    stations,nearest=register(ROOT,OUT)
    with tempfile.TemporaryDirectory() as temp:
        db=duckdb.connect(str(Path(temp)/"build.db"),config={"threads":1,"memory_limit":"1500MB"})
        counts=clean(db,stations)
        point,mandal,wstats=weather()
        pd.DataFrame(counts).to_csv(OUT/"quality_dispositions.csv",index=False)
        pivot=pd.DataFrame(counts).pivot_table(index=["network","source"],columns="disposition",values="rows",aggfunc="sum",fill_value=0)
        pivot["before_rows"]=pivot.sum(axis=1)
        pivot["after_rows"]=pivot.retained
        pivot.to_csv(OUT/"quality_before_after.csv")
        diagnostics(db,stations,nearest)
        build_examples(db,stations,point,mandal,DATA,OUT)
        write_dictionary(OUT)
        db.close()
    assert before==hashes()
    pd.DataFrame(before).to_csv(OUT/"original_hashes.csv",index=False)
    (OUT/"weather_quality.json").write_text(json.dumps(wstats,indent=2))
    print("Completed preprocessing and source integrity check.",flush=True)


if __name__=="__main__":
    main()

