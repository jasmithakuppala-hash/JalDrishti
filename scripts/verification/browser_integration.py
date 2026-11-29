"""Exercise the running Vite application and compare displayed outputs with its API."""
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".runtime/browser-test"))
from playwright.sync_api import expect, sync_playwright


def main():
    with sync_playwright() as pw:
        chrome = Path(os.environ["ProgramFiles"]) / "Google/Chrome/Application/chrome.exe"
        browser = pw.chromium.launch(executable_path=str(chrome), headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.set_default_timeout(45000)
        page.goto("http://localhost:5173", wait_until="domcontentloaded")
        button = lambda name: page.get_by_role("button", name=name, exact=True)
        def navigate(menu, item):
            button(menu).click()
            page.get_by_role("button", name=re.compile(item)).first.click()
        def forecast_response(response):
            return "/api/forecasts/" in response.url and "/history/" not in response.url and response.status == 200
        with page.expect_response(forecast_response) as response:
            button("Launch Intelligence Portal").click()
        current = response.value.json()
        expect(page.get_by_text(current["directional_classification"]["model_name"], exact=True).first).to_be_visible()
        button("Search & Switch Station").click()
        station_list = page.locator('div.max-h-64 button')
        expect(station_list).to_have_count(97)
        button("Telemetry (65)").click()
        expect(station_list).to_have_count(65)
        with page.expect_response(forecast_response) as response:
            station_list.nth(1).click()
        telemetry = response.value.json()
        for label in ["6h", "7d", "15d", "30d", "60d", "90d", "24h"]:
            with page.expect_response(forecast_response) as response:
                button(label).click()
            result = response.value.json()
            assert result["station_key"] == telemetry["station_key"] and result["horizon"] == label
            expect(page.get_by_text(result["directional_classification"]["model_name"], exact=True).first).to_be_visible()
            expect(page.get_by_text(f'{result["current_value"]:.2f} m', exact=True).first).to_be_visible()
            # Phase B6: Numerical consistency checks
            if label == "60d" or result.get("station_role") in ("spatial_test", "spatial_validation") and "Persistence" in result["model_metadata"]["numerical_algorithm"]:
                assert result["predicted_level_m"] == result["current_value"]
                assert result["predicted_delta_m"] == 0.0
            else:
                assert abs(result["predicted_level_m"] - (result["current_value"] + result["predicted_delta_m"])) < 1e-3
            assert abs(sum(result["directional_classification"]["probabilities"].values()) - 1) < 1e-6
            if label in ("60d", "90d"):
                assert result["significant_change_detection"]["event_probability"] is None
        button("Search & Switch Station").click()
        button("Manual (32)").click()
        expect(station_list).to_have_count(32)
        with page.expect_response(lambda r: forecast_response(r) and "monthly" in r.url) as response:
            station_list.first.click()
        assert response.value.json()["network"] == "manual"
        expect(page.get_by_text("CatBoostClassifier", exact=True).first).to_be_visible()
        page.get_by_role("button", name=re.compile("Early Warnings")).click()
        expect(page.get_by_text(re.compile("obtain a current field measurement")).first).to_be_visible()
        button("Forecast & XAI").click()
        button("Inspect Blind Spot").click()
        expect(page.get_by_text("Forecast Withheld", exact=True)).to_be_visible()
        button("Model Validation").click()
        expect(page.locator("tbody tr")).to_have_count(8)
        print("PASS catalog, station switch, eight horizons, model labels, values, warnings and saved benchmark table", flush=True)
        navigate("Intelligence", "Virtual Monitoring")
        expect(page.locator(".leaflet-container")).to_be_visible()
        expect(page.get_by_text("Authoritative Citation:")).to_be_visible(timeout=15000)
        navigate("Planning", "Water & Climate")
        slider = page.locator('input[type="range"]').first
        with page.expect_response(lambda r: "/simulation/run" in r.url) as first:
            slider.press("Home")
        with page.expect_response(lambda r: "/simulation/run" in r.url) as second:
            slider.press("End")
        assert first.value.json()["hydrological_summary"]["scenario_rainfall_mm"] < second.value.json()["hydrological_summary"]["scenario_rainfall_mm"]
        ward = page.locator('label:has-text("Municipal Ward") select')
        expect(ward.locator("option")).to_have_count(145)
        ward.select_option(index=1)
        print("PASS map, aquifer card, ward selector, rainfall sensitivity", flush=True)
        navigate("Planning", "Recharge & Interventions")
        with page.expect_response(lambda r: "/rwh-potential" in r.url and r.request.method == "POST" and r.request.post_data_json.get("rooftop_area_sqm")==4321) as result:
            page.locator('label:has-text("Rooftop Area") input').fill("4321")
        assert result.value.json()["rooftop_area_sqm"] == 4321
        button("Gov Portal").first.click()
        portal_station = page.locator("main select").first
        expect(portal_station.locator("option")).to_have_count(97)
        portal_station.select_option(index=2)
        expect(page.locator("pre")).to_contain_text("Observation:")
        button("Sync Preview").click()
        expect(page.get_by_text("Read 97 station records.")).to_be_visible()
        button("Community Portal").first.click()
        expect(page.get_by_text("Household conservation", exact=True)).to_be_visible()
        # Exercise report submission against the real API and a disposable SQLite database.
        import tempfile
        from fastapi.testclient import TestClient
        sys.path.insert(0, str(ROOT))
        import main as backend
        from services.community import CommunityService
        with tempfile.TemporaryDirectory() as tmp:
            backend.community_service = CommunityService(db_path=Path(tmp) / "reports.sqlite")
            client = TestClient(backend.app)
            def isolated_incidents(route):
                request = route.request
                if request.method == "POST":
                    result = client.post("/api/community/incidents", json=request.post_data_json)
                else:
                    result = client.get("/api/community/incidents")
                route.fulfill(status=result.status_code, json=result.json())
            page.route("**/api/community/incidents*", isolated_incidents)
            page.locator("textarea").fill("QA isolated database verification")
            button("Submit Supplementary Community Report").click()
            expect(page.get_by_text("Report successfully submitted and saved to municipal database.")).to_be_visible()
            persisted = client.get("/api/community/incidents").json()
            assert len(persisted) == 1 and persisted[0]["description"] == "QA isolated database verification"
            assert persisted[0]["verification_count"] == 0
        button("20 Approved Capabilities").first.click()
        expect(page.locator("main button.liquid-glass-panel")).to_have_count(20)
        navigate("Planning", "Recharge & Interventions")
        checkbox = page.locator("main input[type=checkbox]")
        checkbox.check()
        expect(page.get_by_text("Inspect the existing catchment and first-flush filter.")).to_be_visible()
        page.route("**/api/forecasts/**", lambda route: route.abort())
        navigate("Intelligence", "Forecasting, XAI")
        expect(page.get_by_text("Forecast unavailable", exact=True)).to_be_visible()
        expect(page.get_by_text("Unavailable", exact=True).first).to_be_visible()
        assert not errors, errors
        print("PASS calculator, municipal report, catalog refresh, community guidance and 20-feature directory")
        browser.close()


if __name__ == "__main__":
    main()
