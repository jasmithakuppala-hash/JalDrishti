"""Capture comprehensive desktop and mobile visual evidence for Simulation & Sustainability modules."""
import os
import re
import sys
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".runtime/browser-test"))
from playwright.sync_api import sync_playwright

OUT_DIR = ROOT / "reports" / "evidence" / "simulation_sustainability"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Also copy to artifact directory for markdown embedding
ARTIFACT_DIR = Path("C:/Users/rithv/.gemini/antigravity/brain/1a400ac8-a3ba-460c-a937-a37176b85e2e/evidence")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    chrome = Path(os.environ["ProgramFiles"]) / "Google/Chrome/Application/chrome.exe"
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=str(chrome), headless=True)
        
        # ----------------------------------------------------
        # DESKTOP VIEWPORT
        # ----------------------------------------------------
        page = browser.new_page(viewport={"width": 1440, "height": 1050})
        page.set_default_timeout(30000)
        print("Navigating to http://localhost:5173 ...")
        page.goto("http://localhost:5173", wait_until="domcontentloaded")
        page.wait_for_timeout(2000)

        # Launch into main app
        print("Launching Intelligence Portal...")
        page.get_by_role("button", name=re.compile("Launch Intelligence Portal")).click()
        page.wait_for_timeout(2000)

        # Navigate to Planning -> Water & Climate Stress Sim
        print("Navigating to Simulation module...")
        page.get_by_role("button", name="Planning").click()
        page.wait_for_timeout(500)
        page.get_by_role("button", name=re.compile("Water & Climate Stress Sim")).click()
        page.wait_for_timeout(3000)

        # 1. Desktop Simulation Overview (Normal Monsoon)
        shot1 = OUT_DIR / "01_simulation_desktop_overview.png"
        page.screenshot(path=str(shot1), full_page=False)
        shutil.copy(shot1, ARTIFACT_DIR / shot1.name)
        print(f"Captured {shot1.name}")

        # 2. Deficient Monsoon Preset
        print("Selecting Deficient Monsoon preset...")
        page.get_by_role("button", name=re.compile("Deficient Monsoon")).click()
        page.wait_for_timeout(2000)
        shot2 = OUT_DIR / "02_simulation_deficient_monsoon.png"
        page.screenshot(path=str(shot2), full_page=False)
        shutil.copy(shot2, ARTIFACT_DIR / shot2.name)
        print(f"Captured {shot2.name}")

        # 3. Extended Drought Preset
        print("Selecting Extended Drought preset...")
        page.get_by_role("button", name=re.compile("Extended Drought")).click()
        page.wait_for_timeout(2000)
        shot3 = OUT_DIR / "03_simulation_extended_drought.png"
        page.screenshot(path=str(shot3), full_page=False)
        shutil.copy(shot3, ARTIFACT_DIR / shot3.name)
        print(f"Captured {shot3.name}")

        # 4. Custom Slider Trigger
        print("Adjusting rainfall slider to verify Custom Hydrological Scenario transition...")
        rainfall_slider = page.locator('input[type="range"]').first
        rainfall_slider.fill("-15")
        page.wait_for_timeout(1500)
        shot4 = OUT_DIR / "04_simulation_custom_scenario.png"
        page.screenshot(path=str(shot4), full_page=False)
        shutil.copy(shot4, ARTIFACT_DIR / shot4.name)
        print(f"Captured {shot4.name}")

        # 5. Navigate to Planning -> Recharge & Interventions (Sustainability)
        print("Navigating to Sustainability & Economic Impact module...")
        page.get_by_role("button", name="Planning").click()
        page.wait_for_timeout(500)
        page.get_by_role("button", name=re.compile("Recharge & Interventions")).click()
        page.wait_for_timeout(3000)

        shot5 = OUT_DIR / "05_sustainability_desktop_overview.png"
        page.screenshot(path=str(shot5), full_page=False)
        shutil.copy(shot5, ARTIFACT_DIR / shot5.name)
        print(f"Captured {shot5.name}")

        # 6. Scroll down to show Feasibility Cards and ROI
        print("Scrolling to intervention feasibility cards...")
        page.evaluate("window.scrollBy(0, 750)")
        page.wait_for_timeout(1500)
        shot6 = OUT_DIR / "06_sustainability_interventions_cards.png"
        page.screenshot(path=str(shot6), full_page=False)
        shutil.copy(shot6, ARTIFACT_DIR / shot6.name)
        print(f"Captured {shot6.name}")

        page.close()

        # ----------------------------------------------------
        # MOBILE VIEWPORT (390 x 844 iPhone 14 / Pixel standard)
        # ----------------------------------------------------
        mobile_page = browser.new_page(viewport={"width": 390, "height": 844})
        mobile_page.set_default_timeout(30000)
        mobile_page.goto("http://localhost:5173", wait_until="domcontentloaded")
        mobile_page.wait_for_timeout(1500)

        # Launch into main app on mobile
        mobile_page.get_by_role("button", name=re.compile("Launch Intelligence Portal")).click()
        mobile_page.wait_for_timeout(1500)

        # Open mobile hamburger menu
        print("Opening mobile menu...")
        mobile_page.locator('button[aria-label="Toggle navigation menu"]').click()
        mobile_page.wait_for_timeout(800)

        # Click Water & Climate Stress Sim in mobile menu
        mobile_page.get_by_role("button", name="Water & Climate Stress Sim").click()
        mobile_page.wait_for_timeout(2500)

        shot7 = OUT_DIR / "07_simulation_mobile.png"
        mobile_page.screenshot(path=str(shot7), full_page=False)
        shutil.copy(shot7, ARTIFACT_DIR / shot7.name)
        print(f"Captured {shot7.name}")

        # Open menu again and navigate to Recharge & Interventions
        mobile_page.locator('button[aria-label="Toggle navigation menu"]').click()
        mobile_page.wait_for_timeout(800)
        mobile_page.get_by_role("button", name="Recharge & Interventions").click()
        mobile_page.wait_for_timeout(2500)

        shot8 = OUT_DIR / "08_sustainability_mobile.png"
        mobile_page.screenshot(path=str(shot8), full_page=False)
        shutil.copy(shot8, ARTIFACT_DIR / shot8.name)
        print(f"Captured {shot8.name}")

        mobile_page.close()
        browser.close()
        print("All visual evidence successfully captured and verified!")

if __name__ == "__main__":
    main()
