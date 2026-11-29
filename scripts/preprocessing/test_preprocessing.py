"""Integration and temporal invariants against the delivered, real data snapshot."""
import hashlib
import json
import unittest
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from prepare import ROOT, DATA, OUT, hashes
from features import CUTOFFS, META, SAFE, observations_at_origins, weather_windows


class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg=pd.read_csv(OUT/"verified_station_register.csv",keep_default_na=False)
        cls.dims=pd.read_csv(OUT/"training_dimensions.csv")
        cls.dictionary=pd.read_csv(OUT/"feature_dictionary.csv").set_index("field")
        cls.db=duckdb.connect(config={"threads":2})
        cls.evidence=ROOT/"reports/audit"

    @classmethod
    def tearDownClass(cls):
        cls.db.close()

    def test_source_integrity(self):
        self.assertEqual(hashes(),pd.read_csv(OUT/"original_hashes.csv").to_dict("records"))
        p=ROOT/"data/reference/tgrac_districts.esri.json"
        meta=json.loads(p.with_name("tgrac_districts.provenance.json").read_bytes())
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),meta["sha256"])

    def test_register_preserves_source_coordinates(self):
        a=pd.read_csv(self.evidence/"locations.csv",dtype=str,keep_default_na=False)
        networks={"manual":"manual","gw telemetry":"telemetry","rain telemetry":"gauge"}
        a=a[a.kind.isin(networks)].copy()
        a["network"]=a.kind.map(networks)
        cols=["network","district","site","lat","lon"]
        a[["lat","lon"]]=a[["lat","lon"]].astype(float)
        self.assertEqual(set(a[cols].itertuples(index=False,name=None)),set(self.reg[cols].itertuples(index=False,name=None)))
        self.assertTrue(self.reg.station_key.is_unique)
        self.assertFalse(self.reg.survey_confirmed.any())

    def test_all_raw_rows_accounted_for_and_unique(self):
        audit=pd.read_csv(self.evidence/"dataset_summary.csv").set_index("file")
        for network in ("manual","telemetry","gauge"):
            clean=(DATA/"clean"/network/"*.parquet").as_posix()
            q=(DATA/"quarantine"/network/"*.parquet").as_posix()
            result=self.db.sql(f"""with combined as (select source_file,source_row from '{clean}' union all
                select source_file,source_row from '{q}') select source_file,count(*),count(distinct source_row),
                min(source_row),max(source_row) from combined group by 1""").fetchall()
            for f,n,distinct,lo,hi in result:
                self.assertEqual((n,distinct,lo,hi),(int(audit.loc[f,"rows"]),n,1,n))
            natural="reported_id,observed_at" if network=="manual" else "district,reported_id,observed_at"
            self.assertEqual(self.db.sql(f"select count(*)-count(distinct row({natural})) from '{clean}'").fetchall()[0][0],0)
            self.assertEqual(self.db.sql(f"""select count(*) from '{clean}' c join '{q}' q using({natural})
                where q.alternatives>1""").fetchall()[0][0],0)
            rule={"manual":"depth_mbgl<0 or depth_mbgl>well_depth_m or not isfinite(depth_mbgl)",
                  "telemetry":"abs(sensor_level_m)>500 or not isfinite(sensor_level_m)",
                  "gauge":"rain_mm<0 or rain_mm>300 or not isfinite(rain_mm)"}[network]
            self.assertEqual(self.db.sql(f"select count(*) from '{clean}' where {rule} or station_key is null").fetchall()[0][0],0)

    def test_nearest_gauges_and_no_filled_gaps(self):
        n=pd.read_csv(OUT/"nearby_rain_gauges.csv")
        self.assertTrue(n.groupby("station_key").size().eq(3).all())
        gauges=self.reg[self.reg.network.eq("gauge")].set_index("station_key")
        locations=self.reg.set_index("station_key")
        for key,g in n.groupby("station_key"):
            station=locations.loc[key]
            phi=np.radians(gauges.lat.to_numpy())
            lat=np.radians(station.lat)
            a=np.sin((phi-lat)/2)**2+np.cos(phi)*np.cos(lat)*np.sin(np.radians(gauges.lon.to_numpy()-station.lon)/2)**2
            distances=np.sort(2*6371.0088*np.arcsin(np.sqrt(a)))[:3]
            np.testing.assert_allclose(distances,g.sort_values("distance_rank").great_circle_km,atol=1e-7)
        gap=pd.read_parquet(OUT/"missing_periods.parquet")
        self.assertTrue((gap.missing_slots>0).all())
        for network in ("manual","telemetry","gauge"):
            g=gap[gap.network.eq(network)].nlargest(15,"missing_slots")
            self.db.register("gaps",g)
            path=(DATA/"clean"/network/"*.parquet").as_posix()
            where={"manual":"true","telemetry":"minute(observed_at)=0 and hour(observed_at)%6=0",
                   "gauge":"minute(observed_at)=0"}[network]
            self.assertEqual(self.db.sql(f"""select count(*) from '{path}' join gaps using(station_key)
                where observed_at between first_missing and last_missing and {where}""").fetchall()[0][0],0)
            self.db.unregister("gaps")

    def test_splits_allowlist_targets_and_historical_features(self):
        reg=self.reg.set_index("station_key")
        for network in ("manual","telemetry"):
            safe=SAFE+(["hour_sin","hour_cos"] if network=="telemetry" else [])
            valid,test=map(pd.Timestamp,CUTOFFS[network])
            clean=(DATA/"clean"/network/"*.parquet").as_posix()
            flagged=(OUT/f"{network}_step_review.parquet").as_posix()
            col="depth_mbgl" if network=="manual" else "sensor_level_m"
            ids=self.reg.query("network==@network and inside_2018 and district_agrees and identity_sites==1")[["station_key"]]
            self.db.register("sites",ids)
            history=self.db.sql(f"""select b.station_key,observed_at,{col} val from '{clean}' b join sites using(station_key)
                where not exists(select 1 from '{flagged}' f where f.station_key=b.station_key and f.observed_at=b.observed_at)""").df()
            self.db.unregister("sites")
            grid=history.observed_at.dt.to_period("M").dt.start_time if network=="manual" else history.observed_at
            levels=history.set_index(["station_key",grid]).val
            observed=history.set_index(["station_key","observed_at"]).val
            for split in ("train","validation","test","spatial_validation","spatial_test"):
                path=DATA/"forecast"/network/split
                x=pd.read_parquet(path/"examples.parquet")
                c=pd.read_parquet(path/"historical_candidates.parquet")
                self.assertEqual(x.columns.tolist(),META+safe)
                self.assertTrue(self.dictionary.loc[safe].role.eq("origin_known").all())
                self.assertTrue(set(c.columns)<=set(self.dictionary.index))
                keys=["station_key","forecast_origin","horizon"]
                pd.testing.assert_frame_equal(x[keys],c[keys])
                self.assertFalse(x.duplicated(keys).any())
                self.assertTrue(x.forecast_origin.lt(x.target_observed_at).all())
                self.assertTrue(x.station_key.map(reg.station_role).eq(split if split.startswith("spatial") else "development").all())
                if split=="train":
                    self.assertTrue(x.target_observed_at.lt(valid).all())
                elif "validation" in split:
                    self.assertTrue((x.forecast_origin.ge(valid)&x.target_observed_at.lt(test)).all())
                else:
                    self.assertTrue(x.forecast_origin.ge(test).all())
                np.testing.assert_array_equal(x.target_value,observed.reindex(pd.MultiIndex.from_frame(x[["station_key","target_observed_at"]])))
                if network=="telemetry":
                    np.testing.assert_array_equal((x.target_observed_at-x.forecast_origin).dt.total_seconds()/3600,x.horizon)
                else:
                    np.testing.assert_array_equal((x.target_observed_at.dt.year-x.forecast_origin.dt.year)*12+
                                                  x.target_observed_at.dt.month-x.forecast_origin.dt.month,x.horizon)
                for i in (1,2,3):
                    offset=pd.DateOffset(months=i) if network=="manual" else pd.Timedelta(hours=6*i)
                    key=pd.MultiIndex.from_arrays([x.station_key,x.forecast_origin-offset])
                    np.testing.assert_allclose(c[f"gw_lag{i}"],levels.reindex(key),equal_nan=True)
                np.testing.assert_allclose(c.gw_mean3,(c.gw_lag1+c.gw_lag2+c.gw_lag3)/3,equal_nan=True)
                self.assertTrue((c.weather_window_end==x.forecast_origin.dt.normalize()-pd.Timedelta(days=2)).all())
                for h,g in x.groupby("horizon"):
                    dim=self.dims.query("network==@network and split==@split and horizon==@h").iloc[0]
                    self.assertEqual((len(g),len(x.columns)),(dim.rows,dim.example_columns))

    def test_station_groups_are_exclusive_across_networks(self):
        self.assertTrue(self.reg.groupby("spatial_group").station_role.nunique().eq(1).all())
        candidates=pd.read_csv(OUT/"identity_candidates.csv")
        groups=self.reg.set_index("station_key").spatial_group
        self.assertTrue(candidates.manual_key.map(groups).eq(candidates.telemetry_key.map(groups)).all())

    def test_daily_weather_recomputed_from_real_past(self):
        point=pd.read_csv(next(ROOT.glob("open-meteo*.csv")),skiprows=3,parse_dates=[0]).set_index("time")
        c=pd.read_parquet(DATA/"forecast/manual/train/historical_candidates.parquet")
        for day,g in c.groupby("weather_window_end"):
            window=point.loc[day-pd.Timedelta(days=29):day]
            self.assertEqual(len(window),30)
            np.testing.assert_allclose(g.point_rain_30d_mm,window.iloc[:,0].sum())
            np.testing.assert_allclose(g.point_et0_7d_mm,window.iloc[-7:,3].sum())
            np.testing.assert_allclose(g.point_rain_api7_mm,np.dot(window.iloc[-7:,0],0.85**np.arange(6,-1,-1)))

    def test_prefix_invariance_on_real_station(self):
        examples=pd.read_parquet(DATA/"forecast/manual/train/examples.parquet")
        chosen=examples.iloc[len(examples)//2]
        clean=next((DATA/"clean/manual").glob("*.parquet"))
        v=pd.read_parquet(clean,filters=[("station_key","=",chosen.station_key)]).rename(columns={"depth_mbgl":"value"})
        flags=pd.read_parquet(OUT/"manual_step_review.parquet")
        v=v[~v.observed_at.isin(flags.loc[flags.station_key==chosen.station_key,"observed_at"])]
        weather=pd.read_parquet(DATA/"clean/hyderabad_point_daily.parquet")
        origin=pd.DatetimeIndex([chosen.forecast_origin])
        full=observations_at_origins(v,origin,"manual",weather_windows(weather,True),{})
        prefix=observations_at_origins(v[v.observed_at<origin[0]],origin,"manual",
                                       weather_windows(weather[weather.day<origin[0]],True),{})
        pd.testing.assert_frame_equal(full,prefix)


if __name__=="__main__":
    unittest.main(verbosity=2)

