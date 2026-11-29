"""End-to-end integration and unit test suite for JalDrishti FastAPI backend.

Tests:
1. System health and metadata endpoint
2. Groundwater Forecasting Intelligence (numerical bounds, conformal intervals, directional class, change detection)
3. Station observation historical time-series
4. Virtual Monitoring & GIS (stations GeoJSON, coverage gaps, spatial interpolation)
5. Geospatial Water Stress Simulation (predefined scenarios, simulation execution, station impacts)
6. Vulnerability & Early Warning (CGWB aquifers, indicators, sensor placement recommendations)
7. Water Sustainability & Economics (RWH potential, pumping energy, society sustainability index)
8. Community Engagement (incident report submission, incident listing, translated bulletins)
9. Multilingual Translation service
"""
import sys
import unittest
from pathlib import Path
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from main import app

client = TestClient(app)


class TestJalDrishtiBackend(unittest.TestCase):

    def test_01_health_check(self):
        resp = client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "HEALTHY")
        self.assertEqual(data["frozen_ml_version"], "Phase B5 Checkpoint")
        self.assertEqual(data["verified_stations_count"], 97)
        self.assertEqual(len(data["supported_horizons"]), 8)

    def test_02_gis_stations_geojson(self):
        resp = client.get("/api/gis/stations")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["type"], "FeatureCollection")
        self.assertEqual(len(data["features"]), 97)

        # Test telemetry filter
        resp_tel = client.get("/api/gis/stations?network=telemetry")
        self.assertEqual(resp_tel.status_code, 200)
        tel_data = resp_tel.json()
        self.assertTrue(len(tel_data["features"]) > 0)
        for f in tel_data["features"]:
            self.assertEqual(f["properties"]["network"], "telemetry")

    def test_03_forecasting_endpoint(self):
        # Fetch one station from GIS list
        resp = client.get("/api/gis/stations?network=telemetry")
        feature = resp.json()["features"][0]
        station_key = feature["properties"]["station_key"]

        # Test 24h forecast
        fc_resp = client.get(f"/api/forecasts/{station_key}?horizon=24h")
        self.assertEqual(fc_resp.status_code, 200)
        fc = fc_resp.json()
        self.assertEqual(fc["station_key"], station_key)
        self.assertEqual(fc["horizon"], "24h")
        self.assertIn("predicted_level_m", fc)
        self.assertIn("uncertainty", fc)
        self.assertEqual(fc["uncertainty"]["confidence_level"], 0.90)
        self.assertTrue(fc["uncertainty"]["interval_width"] > 0)
        self.assertIn("directional_classification", fc)
        self.assertIn("significant_change_detection", fc)
        self.assertIn(fc["advisory"]["status"], ["ACTIVE", "SUPPRESSED"])

    def test_04_station_history(self):
        resp = client.get("/api/gis/stations")
        station_key = resp.json()["features"][0]["properties"]["station_key"]

        hist_resp = client.get(f"/api/forecasts/history/{station_key}?limit=20")
        self.assertEqual(hist_resp.status_code, 200)
        hist = hist_resp.json()
        self.assertEqual(hist["station_key"], station_key)
        self.assertTrue(len(hist["observations"]) > 0)

    def test_05_coverage_gaps_and_spatial_interpolation(self):
        gaps_resp = client.get("/api/gis/coverage-gaps?buffer_km=2.0")
        self.assertEqual(gaps_resp.status_code, 200)
        gaps = gaps_resp.json()
        self.assertIn("summary", gaps)
        self.assertEqual(gaps["summary"]["total_wards"], 145)

        interp_resp = client.get("/api/gis/spatial-interpolation")
        self.assertEqual(interp_resp.status_code, 200)
        interp = interp_resp.json()
        self.assertIn("scientific_verdict", interp)
        self.assertIn("telemetry_signed_level_m", interp)

    def test_06_simulation_engine(self):
        # Check predefined scenarios
        sc_resp = client.get("/api/simulation/predefined-scenarios")
        self.assertEqual(sc_resp.status_code, 200)
        scenarios = sc_resp.json()
        self.assertTrue(len(scenarios) >= 5)

        # Run custom rainfall deficit scenario
        payload = {
            "scenario_id": "test_deficit_30",
            "scenario_type": "rainfall_deficit",
            "name": "30% Monsoon Deficit Simulation",
            "description": "Simulation for validation test",
            "duration_months": 6,
            "parameters": {"deficit_pct": 30.0}
        }
        sim_resp = client.post("/api/simulation/run", json=payload)
        self.assertEqual(sim_resp.status_code, 200)
        sim = sim_resp.json()
        self.assertEqual(sim["scenario_id"], "test_deficit_30")
        self.assertIn("hydrological_summary", sim)
        self.assertTrue(sim["hydrological_summary"]["average_net_drawdown_m"] > 0)
        self.assertTrue(len(sim["recommendations"]) > 0)
        self.assertTrue(len(sim["evidence_limitations"]) > 0)

    def test_07_vulnerability_and_sensor_placement(self):
        vuln_resp = client.get("/api/vulnerability/indicators")
        self.assertEqual(vuln_resp.status_code, 200)
        vuln = vuln_resp.json()
        self.assertIn("indicators", vuln)

        rec_resp = client.get("/api/vulnerability/sensor-recommendations?max_recommendations=5")
        self.assertEqual(rec_resp.status_code, 200)
        rec = rec_resp.json()
        self.assertIn("features", rec)
        self.assertTrue(len(rec["features"]) > 0)

    def test_08_water_sustainability_calculations(self):
        # 1. RWH calculation
        rwh_payload = {
            "rooftop_area_sqm": 300.0,
            "runoff_coefficient": 0.85,
            "annual_rainfall_mm": 820.0
        }
        rwh_resp = client.post("/api/sustainability/rwh-potential", json=rwh_payload)
        self.assertEqual(rwh_resp.status_code, 200)
        rwh = rwh_resp.json()
        self.assertTrue(rwh["annual_harvesting_potential_litres"] > 100000)
        self.assertTrue(rwh["economic_impact"]["avoided_cost_private_tanker_inr"] > 0)

        # 2. Pumping energy calculation
        pump_payload = {
            "daily_extraction_kl": 25.0,
            "water_table_depth_mbgl": 15.0,
            "pump_efficiency": 0.65
        }
        pump_resp = client.post("/api/sustainability/pumping-energy", json=pump_payload)
        self.assertEqual(pump_resp.status_code, 200)
        pump = pump_resp.json()
        self.assertTrue(pump["annual_energy_consumption_kwh"] > 0)
        self.assertTrue(pump["carbon_footprint_kg_co2_yr"] > 0)

        # 3. Colony sustainability index
        colony_payload = {
            "community_population": 500,
            "borewell_count": 4,
            "avg_depth_mbgl": 14.0,
            "has_rwh": True
        }
        colony_resp = client.post("/api/sustainability/colony-index", json=colony_payload)
        self.assertEqual(colony_resp.status_code, 200)
        col = colony_resp.json()
        self.assertIn("sustainability_score_0_100", col)
        self.assertIn(col["alert_level"], ["GREEN", "YELLOW", "RED"])

    def test_09_community_incident_and_bulletins(self):
        # Submit report
        rep_payload = {
            "report_id": "TEST_INC_999",
            "reporter_type": "RWA_MEMBER",
            "locality": "Kondapur",
            "incident_type": "BOREWELL_DRYOUT",
            "description": "Borewell depth dropped 12 meters, pump sucking air.",
            "latitude": 17.465,
            "longitude": 78.365
        }
        sub_resp = client.post("/api/community/incidents", json=rep_payload)
        self.assertEqual(sub_resp.status_code, 200)
        self.assertEqual(sub_resp.json()["status"], "RECEIVED")

        # List reports
        list_resp = client.get("/api/community/incidents?locality=Kondapur")
        self.assertEqual(list_resp.status_code, 200)
        reports = list_resp.json()
        self.assertTrue(any(r["report_id"] == "TEST_INC_999" for r in reports))

        # Advisory bulletin (Telugu)
        adv_resp = client.get("/api/community/advisories?lang=te")
        self.assertEqual(adv_resp.status_code, 200)
        adv = adv_resp.json()
        self.assertEqual(adv["language"], "te")
        self.assertTrue(len(adv["bulletins"]) > 0)

    def test_10_multilingual_translation_endpoint(self):
        tr_resp = client.get("/api/translation/translate?text=Groundwater%20level&target_lang=te")
        self.assertEqual(tr_resp.status_code, 200)
        tr = tr_resp.json()
        self.assertEqual(tr["language"], "te")
        self.assertTrue(len(tr["text"]) > 0)


if __name__ == "__main__":
    unittest.main()
