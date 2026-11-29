"""Spatial provenance, station identities, conservative blocking and coverage maps."""
import hashlib
import json
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely import Point, Polygon, make_valid, prepare, union_all
from shapely.geometry import shape, mapping
from shapely.plotting import plot_polygon

RADIUS = 6371.0088
KINDS = {"manual":"manual","gw telemetry":"telemetry","rain telemetry":"gauge"}
ALIASES = {"bhadradri":"bhadradrikothagudem","jagityal":"jagtial","jangoan":"jangaon",
           "bhupalpally":"jayashankarbhupalpally","sircilla":"rajannasircilla",
           "kumurambheem":"kumurambheemasifabad","yadadri":"yadadribhuvanagiri",
           "medchal":"medchalmalkajgiri","mahbubnagar":"mahabubnagar"}


def norm(s):
    return re.sub(r"[^a-z0-9]+","",str(s).casefold())


def district_key(s):
    k = norm(s)
    return ALIASES.get(k,k)


def coords(frame):
    lat,lon = np.radians(frame[["lat","lon"]].to_numpy(dtype=float)).T
    return np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])


def km(chord):
    return 2*RADIUS*np.arcsin(np.clip(chord/2,0,1))


def read_geo(root):
    layers={}
    for name in ("area","zones","wards"):
        rows=json.loads((root/f"ghmc-{name}.geojson").read_bytes())["features"]
        layers[name]=[(f["id"],shape(f["geometry"])) for f in rows]
        assert all(g.is_valid and not g.is_empty for _,g in layers[name])
    reference=root/"data/reference"
    payload=(reference/"tgrac_districts.esri.json").read_bytes()
    manifest=json.loads((reference/"tgrac_districts.provenance.json").read_bytes())
    if hashlib.sha256(payload).hexdigest()!=manifest["sha256"]:
        raise ValueError("TGRAC reference checksum mismatch")
    ref=json.loads(payload)
    assert len(ref["features"])==33 and ref["spatialReference"]["wkid"]==4326
    districts=[]
    for f in ref["features"]:
        # ESRI rings encode shells and holes. Apply even/odd containment per feature.
        rings=[make_valid(Polygon(r)) for r in f["geometry"]["rings"]]
        geom=rings[0]
        for ring in rings[1:]:
            geom=geom.symmetric_difference(ring)
        assert geom.is_valid
        districts.append((f["attributes"]["Dist_Name"],geom))
    return layers,districts


def register(root,out):
    loc=pd.read_csv(root/"reports/audit/locations.csv",dtype=str,keep_default_na=False)
    loc=loc[loc.kind.isin(KINDS)].copy()
    loc["network"]=loc.kind.map(KINDS)
    loc[["lat","lon"]]=loc[["lat","lon"]].astype(float)
    group=["network","district","site","lat","lon"]
    stations=loc.groupby(group,as_index=False).agg(label=("label","first"),mandal=("mandal","first"),
             first_seen=("start","min"),last_seen=("end","max"),source_files=("file",lambda v:"|".join(sorted(set(v)))))
    stations["station_key"]=[f"{n}-{hashlib.sha256(json.dumps([d,s,x,y],ensure_ascii=False).encode()).hexdigest()[:16]}"
                             for n,d,s,x,y in stations[group].itertuples(index=False,name=None)]
    assert stations.station_key.is_unique
    layers,districts=read_geo(root)
    for _,g in districts+sum(layers.values(),[]):
        prepare(g)
    stations["identity_sites"]=stations.groupby(["network","district","site"]).site.transform("size")
    stations["name_other_districts"]=stations.groupby(["network","label"]).district.transform("nunique")
    nearest,links=[],[]
    ground=stations[stations.network!="gauge"]
    gauge=stations[stations.network=="gauge"].reset_index(drop=True)
    distances,ids=cKDTree(coords(gauge)).query(coords(ground),k=3)
    for i,r in enumerate(ground.itertuples()):
        for rank,(dist,j) in enumerate(zip(distances[i],ids[i]),1):
            nearest.append((r.station_key,gauge.iloc[j].station_key,rank,float(km(dist))))
    nearest=pd.DataFrame(nearest,columns=["station_key","gauge_key","distance_rank","great_circle_km"])
    # Construct identity components for validation only. No measurements are merged.
    parent={k:k for k in stations.station_key}
    def find(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    def connect(a,b):
        a,b=find(a),find(b)
        parent[max(a,b)]=min(a,b)
    xyz=coords(ground)
    for i,j in cKDTree(xyz).query_pairs(2*np.sin(0.1/(2*RADIUS))):
        connect(ground.iloc[i].station_key,ground.iloc[j].station_key)
    byname=defaultdict(list)
    byid=defaultdict(list)
    manual=ground[ground.network=="manual"]
    manual_xyz=coords(manual)
    for r in ground.itertuples():
        byname[(district_key(r.district),norm(re.sub(r"_\d+$","",r.label)))].append(r.station_key)
        byid[(r.network,r.site)].append(r.station_key)
    for keys in list(byname.values())+list(byid.values()):
        for key in keys[1:]:
            connect(keys[0],key)
    for r in ground[ground.network=="telemetry"].itertuples():
        encoded=re.fullmatch(r"TSGWD_(\d+)",r.site,re.I)
        names=manual.label.map(norm).eq(norm(re.sub(r"_\d+$","",r.label))) & manual.district.map(district_key).eq(district_key(r.district))
        idmatch=manual.site.eq(encoded[1] if encoded else "")
        distance=km(np.linalg.norm(manual_xyz-coords(stations.loc[[r.Index]])[0],axis=1))
        for idx in np.flatnonzero(names|idmatch|(distance<=0.1)):
            other=manual.iloc[idx]
            reasons=[tag for tag,truth in [("encoded_id",idmatch.iloc[idx]),("district_name",names.iloc[idx]),("within_100m",distance[idx]<=0.1)] if truth]
            links.append((r.station_key,other.station_key,"|".join(reasons),float(distance[idx])))
            connect(r.station_key,other.station_key)
    pd.DataFrame(links,columns=["telemetry_key","manual_key","evidence","km"]).to_csv(out/"identity_candidates.csv",index=False)
    entries=[]
    for r in stations.itertuples():
        p=Point(r.lon,r.lat)
        match=[d for d,g in districts if g.covers(p)]
        inside=layers["area"][0][1].covers(p)
        flags=[]
        agreement=len(match)==1 and district_key(match[0])==district_key(r.district)
        if not match: flags.append("outside_district_layer")
        elif not agreement: flags.append("district_disagreement_or_vintage")
        if r.identity_sites>1: flags.append("multiple_coordinates")
        if r.name_other_districts>1: flags.append("reused_label")
        ward=[k for k,g in layers["wards"] if g.covers(p)]
        zone=[k for k,g in layers["zones"] if g.covers(p)]
        if inside and len(ward)!=1: flags.append("ward_gap_or_boundary")
        if inside and len(zone)!=1: flags.append("zone_gap_or_boundary")
        component=find(r.station_key)
        bucket=int(hashlib.sha256(("JalDrishti-v1/"+component).encode()).hexdigest(),16)%10
        entries.append(dict(mapped_district="|".join(match),district_agrees=agreement,inside_2018=inside,
            ward_ids_2018="|".join(ward),zone_ids_2018="|".join(zone),flags="|".join(flags),
            verification="district corroborated" if agreement else "location review",
            survey_confirmed=False,spatial_group=component,held_station=bucket in (0,5),
            station_role={0:"spatial_validation",5:"spatial_test"}.get(bucket,"development")))
    stations=pd.concat([stations,pd.DataFrame(entries)],axis=1)
    stations.to_csv(out/"verified_station_register.csv",index=False)
    area=layers["area"][0][1]
    gaps=[]
    for name in ("wards","zones"):
        merged=union_all([g for _,g in layers[name]])
        for label,geom in [("uncovered",area.difference(merged)),("outside",merged.difference(area))]:
            if not geom.is_empty:
                gaps.append(dict(type="Feature",geometry=mapping(geom),properties=dict(layer=name,issue=label,
                    pct_of_outline=100*geom.area/area.area)))
    (out/"boundary_discrepancies.geojson").write_text(json.dumps(dict(type="FeatureCollection",features=gaps)),encoding="utf8")
    maps(out,stations,layers,districts,gaps)
    return stations,nearest


def maps(out,s,layers,districts,gaps):
    for local,title in [(False,"Monitoring networks in Telangana"),(True,"Groundwater coverage inside the 2018 GHMC outline")]:
        fig,ax=plt.subplots(figsize=(10,7),layout="constrained")
        if local:
            for _,g in layers["wards"]:
                plot_polygon(g,ax=ax,add_points=False,facecolor="#f3f5f5",edgecolor="#b2c1c3",linewidth=.45)
            for f in gaps:
                if f["properties"]["layer"]=="wards":
                    plot_polygon(shape(f["geometry"]),ax=ax,add_points=False,facecolor="#edccb3",edgecolor="none")
            plot_polygon(layers["area"][0][1],ax=ax,add_points=False,facecolor="none",edgecolor="#465053",linewidth=.8)
            display=s[s.inside_2018]
        else:
            for _,g in districts:
                plot_polygon(g,ax=ax,add_points=False,facecolor="#f1f4f3",edgecolor="#99a7a7",linewidth=.5)
            display=s[s.mapped_district.ne("")]
        for network,marker,color in [("manual","o","#187a70"),("telemetry","+","#3f54a3"),("gauge","^","#ac670b")]:
            v=display[display.network.eq(network)]
            ax.scatter(v.lon,v.lat,s=18 if local or network=="gauge" else 5,c=color,marker=marker,label=f"{network.title()} ({len(v)})",alpha=.8)
        bad=display[~display.district_agrees]
        ax.scatter(bad.lon,bad.lat,s=35 if local else 10,facecolors="none",edgecolors="#b33434",lw=.65,label="District disagreement")
        handles,labels=ax.get_legend_handles_labels()
        if local:
            handles.append(Patch(color="#edccb3"));labels.append("Ward polygon missing")
        ax.legend(handles,labels,loc="best",fontsize=8)
        ax.set(title=title,xlabel="Longitude (°E)",ylabel="Latitude (°N)",aspect=1/np.cos(np.radians(17.4)))
        fig.text(.01,.002,"Source coordinates • TGRAC district reference • OSM / ODbL GHMC 2018 • "+(
            "No supplied rain gauges inside outline" if local else f"{s.mapped_district.eq('').sum()} locations outside district layer omitted"),fontsize=8)
        fig.savefig(out/("ghmc_coverage.png" if local else "telangana_coverage.png"),dpi=160)
        plt.close(fig)

