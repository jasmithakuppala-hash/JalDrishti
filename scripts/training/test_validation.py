import unittest
import numpy as np
import pandas as pd
from panels import make_panels,END,ROOT,OUT,CAL
import joblib

class Validation(unittest.TestCase):
    def test_fits(self):
        f=pd.read_csv(OUT/"fit_audit.csv")
        self.assertTrue((pd.to_datetime(f.max_train_available)<pd.to_datetime(f.fold)).all())
        self.assertEqual(set(f.train_roles),{"development"})

    def test_real_panels(self):
        reg=pd.read_csv(ROOT/"reports/phase2/verified_station_register.csv").set_index("station_key")
        for network in ("manual","telemetry"):
            f=make_panels(network)
            self.assertTrue((f.target<END).all() and (f.target>f.origin).all())
            self.assertTrue((f.latest+pd.to_timedelta(f.delay,unit="h")<=f.origin).all())
            self.assertTrue((f.weather_end<f.origin).all())
            self.assertFalse(f.role.eq("spatial_test").any())
            self.assertTrue(reg.loc[f.station.unique()].district_agrees.all())
            self.assertFalse(f.duplicated(["station","origin","delay","lead"]).any())

    def test_artifacts(self):
        wins=pd.read_csv(OUT/"horizon_comparison.csv")
        for w in wins.itertuples():
            a=joblib.load(ROOT/f"models/phase3/{w.network}_{w.lead}_{w.track}.joblib")
            self.assertEqual(w.model,a["model"])
            if w.track=="A":self.assertEqual(a["features"],CAL)
            self.assertFalse(set(a["features"]) & {"target","y","trend","seasonal"})

if __name__=="__main__":unittest.main(verbosity=2)

