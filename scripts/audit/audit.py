"""Profile immutable root inputs. Run with Python from any working directory."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pyarrow as pa
import pyarrow.csv as arrow_csv
import pymupdf
from shapely import Point, make_valid, union_all
from shapely.geometry import shape
from shapely.validation import explain_validity

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "audit"
NULLS = "('', '-', '?', 'na', 'n/a', 'null', 'nan')"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict, tuple)) else v
                             for k, v in row.items()})


def results(db, query):
    cur = db.execute(query)
    names = [c[0] for c in cur.description]
    return [dict(zip(names, row)) for row in cur.fetchall()]


def inspect_geo(path):
    data = json.loads(path.read_bytes())
    assert data["type"] == "FeatureCollection"
    features = data["features"]
    props = list(dict.fromkeys(k for f in features for k in f["properties"]))
    catalog, geometries = [], []
    for f in features:
        geom = shape(f["geometry"])
        props_f = f["properties"]
        catalog.append(dict(file=path.name, id=f.get("id"), name=props_f.get("name"),
                            geometry_type=geom.geom_type, bounds=geom.bounds, valid=geom.is_valid,
                            validity=explain_validity(geom), properties=props_f))
        geometries.append((props_f.get("name", f.get("id")), geom if geom.is_valid else make_valid(geom)))
    merged = union_all([g for _, g in geometries])
    ids = [f.get("id") for f in features]
    times = sorted(f["properties"]["@timestamp"] for f in features if "@timestamp" in f["properties"])
    info = dict(format="GeoJSON FeatureCollection", rows=len(features), columns=len(props),
                column_names=props, missing={k:sum(f["properties"].get(k) in (None,"") for f in features)
                                            for k in props}, duplicate_rows=len(features)-len({json.dumps(f,sort_keys=True) for f in features}),
                duplicate_keys=len(ids)-len(set(ids)), key="feature.id", bounds=merged.bounds,
                units="longitude, latitude in degrees (GeoJSON order)", start=min(times,default=None),
                end=max(times,default=None), date_basis="OSM feature edit timestamp", snapshot=data.get("timestamp"),
                invalid_features=sum(not f["valid"] for f in catalog),
                geometry_types=dict(Counter(f["geometry_type"] for f in catalog)),
                overlapping_area_pct=100*(sum(g.area for _,g in geometries)-merged.area)/merged.area)
    return info, catalog, geometries, merged


def inspect_table(db, path, layers):
    # Header syntax identifies the schema. Column indices below refer to the supplied source layouts.
    with path.open("rb") as stream:
        first = stream.readline()
    enc = "cp1252" if first.startswith(b"Well ID,") else "utf-8-sig"
    meta = {}
    with path.open(encoding=enc, newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader)
        if header[0] == "latitude":
            meta = dict(zip(header, next(reader), strict=True))
            assert next(reader) == []
            header = next(reader)
    n = len(header)
    names = [f"c{i}" for i in range(n)]
    fields = ", ".join(names)
    if header[0] == "Well ID":
        kind, keys, fmt, timecol, val = "manual", [0], "%d-%m-%Y", 12, 13
        dims = [1,2,3,0,5,6,7]
        numbers = [9,13]
        units = "well depth m; water level metres below ground level (mbgl); coordinates degrees"
    elif header[0] == "SlNo":
        kind = "gw telemetry" if "Groundwater" in header[-1] else "rain telemetry"
        keys, fmt, timecol, val = [6,1], "%d-%m-%Y %H:%M", n-2, n-1
        dims = [4,6,None,1,1,16,17]
        numbers = [val]
        units = ("level metres, sign and vertical reference unspecified; RL_MSL unit unspecified"
                 if kind=="gw telemetry" else "hourly rainfall mm") + "; coordinates degrees"
    elif header[0] == "District":
        kind, keys, fmt, timecol, val = "mandal weather", [0,1], "%d-%b-%y", 2, 3
        dims = [None,0,1,None,None,None,None]
        numbers = list(range(3,10))
        units = "rain mm; air temperature °C; humidity %; wind km/h"
    elif header[0] == "State":
        kind, keys, fmt, timecol, val = "IMD daily", [0,1], "%Y-%m-%d", 2, 3
        dims = [0,1,None,None,None,None,None]
        numbers = [3,4,8,9,13,14,18,19]
        units = "rainfall amount/normal unit unstated (likely mm, verify); departures %"
    elif header[0] == "time" and meta:
        kind, keys, fmt, timecol, val = "point weather", [], "%Y-%m-%d", 0, 1
        dims = [None]*7
        numbers = list(range(1,n))
        units = "daily precipitation and FAO ET0 mm; 2 m air temperature °C; offset seconds; elevation m per filename"
    else:
        raise ValueError(f"Unknown table header {header}")

    if kind == "IMD daily":
        # Preserve CR/LF within quoted labels and monthly-period strings.
        with path.open(encoding=enc, newline="") as stream:
            reader = csv.reader(stream, strict=True)
            next(reader)
            cols = list(zip(*reader, strict=True))
            batch = pa.table(dict(zip(names, cols, strict=True)))
    else:
        batch = arrow_csv.open_csv(path, read_options=arrow_csv.ReadOptions(
            column_names=names, skip_rows=4 if meta else 1, encoding=enc),
            parse_options=arrow_csv.ParseOptions(newlines_in_values=True),
            convert_options=arrow_csv.ConvertOptions(column_types={k:pa.string() for k in names},
                                                      strings_can_be_null=False))
    db.register("incoming", batch)
    db.execute("create or replace temp table raw as select * from incoming")
    db.unregister("incoming")
    dims_sql = ["NULL::VARCHAR" if i is None else names[i] for i in dims]
    if kind == "mandal weather":
        dims_sql[0] = "'Telangana'"
    if meta:
        dims_sql[-2:] = [str(float(meta[k])) for k in ("latitude","longitude")]
    def finite(i):
        cast=f"try_cast(c{i} as double)"
        return f"case when isfinite({cast}) then {cast} end"

    db.execute(f"""create or replace temp view obs as select *,
        try_strptime(trim(c{timecol}), '{fmt}') ts, {finite(val)} reading,
        {', '.join(f'{x} as {a}' for x,a in zip(dims_sql,['state','district','mandal','site','label','lat','lon']))}
        from raw""")
    s = results(db, """select count(*) as rows, min(ts) as start, max(ts) as "end",
        count(*) filter(where ts is null) invalid_dates, count(distinct ts::date) observed_days,
        count(reading) numeric_readings, count(*) filter(where reading<0) negative_readings,
        count(*) filter(where reading=0) zero_readings from obs""")[0]
    missing_expr = [f"count(*) filter(where lower(trim({k})) in {NULLS})" for k in names]
    missing = dict(zip(header, db.execute("select "+",".join(missing_expr)+" from raw").fetchall()[0]))
    keycols = [names[i] for i in keys]+["ts"]
    key = ", ".join(keycols)
    duplicates = results(db,f"""select coalesce(sum(n-1),0)::bigint as duplicate_keys,
        count(*) filter(where v>1) as conflicting_keys from
        (select count(*) n,count(distinct reading) v from obs group by {key} having count(*)>1)""")[0]
    def duplicates_over(cols):
        return db.execute(f"select coalesce(sum(n-1),0)::bigint from (select count(*) n from raw group by {cols} having count(*)>1)").fetchone()[0]
    # A unique serial or natural key proves full-row uniqueness without hashing wide records.
    serial_unique = header[0]=="SlNo" and db.execute("select count(distinct c0)=count(*) from raw").fetchone()[0]
    exact = 0 if serial_unique or not duplicates["duplicate_keys"] else duplicates_over(fields)
    repeated = duplicates_over(", ".join(names[1:])) if header[0]=="SlNo" and duplicates["duplicate_keys"] else exact
    s.update(format="CSV (comma-delimited)", encoding=enc, kind=kind, columns=n, column_names=header,
             missing=missing, duplicate_rows=exact, duplicate_excluding_serial=repeated, **duplicates,
             key=[header[i] for i in keys+[timecol]], units=units, date_basis=header[timecol], metadata=meta)
    vals = []
    for i in numbers:
        x=finite(i)
        v=results(db,f"""select count({x}) numeric, min({x}) minimum,max({x}) maximum,
            count(*) filter(where {x}<0) negative,count(*) filter(where {x}=0) zeros from raw""")[0]
        v["unparsed_tokens"]=dict(db.execute(f"select c{i},count(*) from raw where {x} is null group by 1 order by 1").fetchall())
        vals.append(dict(file=path.name,field=header[i],**v))
    if kind in ("mandal weather","point weather"):
        tests = {"min_temp_above_max":"c4::double>c5::double","humidity_outside_0_100":"least(c6::double,c7::double)<0 or greatest(c6::double,c7::double)>100",
                 "min_humidity_above_max":"c6::double>c7::double","min_wind_above_max":"c8::double>c9::double"} if kind=="mandal weather" else {"min_temp_above_max":"c3::double>c2::double"}
        s["quality_flags"]={label:db.execute(f"select count(*) from raw where {expr}").fetchone()[0] for label,expr in tests.items()}
    interval = {"manual":"month","gw telemetry":"hour","rain telemetry":"hour"}.get(kind,"day")
    step = 6 if kind=="gw telemetry" else 1
    on_grid = {"gw telemetry":"minute(ts)=0 and hour(ts)%6=0",
               "rain telemetry":"minute(ts)=0"}.get(kind,"true")
    if header[0]=="SlNo":
        s["coordinate_key_check"]=results(db,f"""select coalesce(sum(n-1),0)::bigint repeat_rows,
            count(*) filter(where v>1) conflicting_keys from (select count(*) n,count(distinct reading) v
            from obs group by district,site,try_cast(lat as double),try_cast(lon as double),ts having count(*)>1)""")[0]
    if kind=="manual":
        s["day_of_month_counts"]=dict(db.execute("select day(ts),count(*) from obs group by 1 order by 1").fetchall())
        s["deeper_than_well"]=db.execute("select count(*) from obs where reading>c9::double").fetchall()[0][0]
    if kind=="IMD daily":
        s["absent_calendar_dates"]=[str(r[0].date()) for r in db.execute("""select t from
            generate_series((select min(ts) from obs),(select max(ts) from obs),interval 1 day) d(t)
            where t not in (select ts from obs) order by 1""").fetchall()]
    # Count actual nominal grid instants within each site's first/last bounds.
    span = (f"greatest(0, floor(epoch(max(ts))/{step*3600})-ceil(epoch(min(ts))/{step*3600})+1)"
            if interval=="hour" else f"date_diff('{interval}', min(ts), max(ts))+1")
    dim_fields = "state,district,mandal,site,label,lat,lon"
    sites = results(db,f"""select {dim_fields},count(*) as rows,count(reading) as numeric_readings,
        min(ts) as start,max(ts) as "end",count(distinct ts) as distinct_times,
        count(distinct date_trunc('{interval}',ts)) filter(where reading is not null and {on_grid}) as numeric_slots,
        count(*) filter(where not ({on_grid})) as off_grid_rows,
        ({span})::int as span_slots
        from obs group by {dim_fields} order by {dim_fields}""")
    for item in sites:
        item.update(file=path.name,kind=kind)
        item["ghmc"] = None
        if item["lat"] is not None and item["lon"] is not None:
            try:
                lon, lat=float(item["lon"]),float(item["lat"])
                if not (-180<=lon<=180 and -90<=lat<=90):
                    raise ValueError
            except (TypeError,ValueError):
                item["coordinate_status"]="invalid"
                continue
            pt=Point(lon,lat)
            item["coordinate_status"]="in geographic range"
            item["ghmc"]=layers["area"][0][1].covers(pt)
            for layer in ("wards","zones"):
                item[layer]=[label for label,g in layers[layer] if g.covers(pt)]
    district = results(db,"""select state,district,count(*) as rows,count(reading) numeric_readings,
        count(distinct site) station_ids,min(ts) as start,max(ts) as "end",count(distinct ts::date) as days
        from obs group by state,district order by state,district""")
    monthly = results(db,"""select state,district,strftime(ts,'%Y-%m') as month,count(*) as rows,
        count(reading) as numeric_readings,count(distinct site) station_ids,count(distinct ts::date) as days
        from obs group by all order by state,district,month""")
    for item in district+monthly:
        item.update(file=path.name)
    s["district_count"]=sum(bool(r["district"]) for r in district)
    s["station_ids"]=db.execute("select count(distinct site) from obs").fetchall()[0][0] if dims[3] is not None else None
    s["inside_ghmc_rows"]=sum(r["rows"] for r in sites if r["ghmc"]) if dims[5] is not None or meta else None
    s["inside_ghmc_station_keys"]=len({(r["district"],r["site"]) for r in sites if r["ghmc"] and r["site"]}) if dims[3] is not None else None
    return s,sites,district,monthly,vals


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    paths=sorted(p for p in ROOT.iterdir() if p.is_file() and p.suffix.lower() in {".csv",".pdf",".geojson"})
    before={p:digest(p) for p in paths}
    summary, sites, districts, months, numeric, features = [], [], [], [], [], []
    layers, unions = {}, {}
    with TemporaryDirectory() as temp:
        db=duckdb.connect(str(Path(temp)/"audit.db"),config={"threads":2,"memory_limit":"1GB"})
        for p in paths:
            if p.suffix==".geojson":
                layer=p.stem.split("-")[-1]
                s, rows, layers[layer], unions[layer]=inspect_geo(p)
                features.extend(rows)
                summary.append(dict(file=p.name,**s))
        for s in summary:
            u=unions[Path(s["file"]).stem.split("-")[-1]]
            outline=unions["area"]
            s["outline_uncovered_pct"]=100*outline.difference(u).area/outline.area
            s["outside_outline_pct"]=100*u.difference(outline).area/outline.area
        for p in paths:
            with p.open("rb") as stream:
                sig=stream.read(100).lstrip()
            if sig.startswith(b"%PDF-"):
                with pymupdf.open(p) as doc:
                    s=dict(format=sig.splitlines()[0].decode("ascii"),pages=len(doc),pdf_repaired=doc.is_repaired,
                           textless_pages=[i+1 for i,page in enumerate(doc) if not page.get_text().strip()])
                    publications={"17001330861309419758file":("Hyderabad","2022-06"),
                                  "1700134996769730988file":("Medchal–Malkajgiri","2022-03"),
                                  "1772444931125638582file":("Parts of Vikarabad and Rangareddy","2025"),
                                  "rangareddy_naquim_final":("Rangareddy","2022-03")}
                    s["report_scope"], s["publication"]=publications[p.stem]
            elif sig.startswith(b"{"):
                continue
            else:
                print(f"Profiling {p.name}",flush=True)
                s,st,ds,mo,nu=inspect_table(db,p,layers)
                sites.extend(st)
                districts.extend(ds)
                months.extend(mo)
                numeric.extend(nu)
            summary.append(dict(file=p.name,**s))
        db.close()
    for s in summary:
        p=ROOT/s["file"]
        assert before[p]==digest(p), f"Source changed during audit: {p}"
        s.update(bytes=p.stat().st_size,sha256=before[p])
    for name,rows in [("dataset_summary",sorted(summary,key=lambda s:s["file"])),("locations",sites),
                      ("district_coverage",districts),("monthly_coverage",months),("numeric_profile",numeric),
                      ("boundary_features",features)]:
        write_csv(name+".csv",rows)


if __name__=="__main__":
    run()
