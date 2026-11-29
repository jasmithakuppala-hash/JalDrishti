"""Generate a comprehensive Word Document (.docx) for JalDrishti Review Preparation.
Covers all 21 features, ML algorithms, raw equations, benchmark results, and viva talking points.
"""
import os
import sys
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "JalDrishti_Complete_Project_Features_and_ML_Review_Guide.docx"

def set_cell_background(cell, hex_color):
    """Set the background color of a table cell."""
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hex_color)
    tc_pr.append(shd)

def set_table_borders(table, color="D3D3D3"):
    """Set subtle gray borders on a table."""
    tblPr = table._tbl.tblPr
    tblBorders = OxmlElement('w:tblBorders')
    for border_name in ['top', 'left', 'bottom', 'right', 'insideH']:
        border = OxmlElement(f'w:{border_name}')
        border.set(qn('w:val'), 'single')
        border.set(qn('w:sz'), '4')
        border.set(qn('w:space'), '0')
        border.set(qn('w:color'), color)
        tblBorders.append(border)
    border = OxmlElement('w:insideV')
    border.set(qn('w:val'), 'none')
    tblBorders.append(border)
    tblPr.append(tblBorders)

def add_header_footer(doc):
    for s in doc.sections:
        s.top_margin = Inches(0.8)
        s.bottom_margin = Inches(0.8)
        s.left_margin = Inches(0.8)
        s.right_margin = Inches(0.8)
        
        # Header
        header = s.header
        hp = header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hrun = hp.add_run("JalDrishti Hydro-Informatics Platform • Project Review & ML Defense Guide")
        hrun.font.name = "Arial"
        hrun.font.size = Pt(8.5)
        hrun.font.color.rgb = RGBColor(128, 128, 128)
        
        # Footer
        footer = s.footer
        fp = footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        frun = fp.add_run("Confidential • Prepared for Academic & Technical Evaluation • DataNyx UrbanTech")
        frun.font.name = "Arial"
        frun.font.size = Pt(8)
        frun.font.color.rgb = RGBColor(150, 150, 150)

def main():
    doc = docx.Document()
    add_header_footer(doc)
    
    # Base Styles
    normal_style = doc.styles['Normal']
    normal_style.font.name = 'Calibri'
    normal_style.font.size = Pt(11)
    normal_style.font.color.rgb = RGBColor(40, 40, 40)
    normal_style.paragraph_format.line_spacing = 1.15
    normal_style.paragraph_format.space_after = Pt(4)

    # ---------------------------------------------------------
    # COVER / TITLE SECTION
    # ---------------------------------------------------------
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_title.paragraph_format.space_before = Pt(20)
    p_title.paragraph_format.space_after = Pt(2)
    run_pill = p_title.add_run("JALDRISHTI URBAN HYDRO-INFORMATICS PLATFORM")
    run_pill.font.name = "Arial"
    run_pill.font.size = Pt(10)
    run_pill.font.bold = True
    run_pill.font.color.rgb = RGBColor(14, 116, 144) # Cyan-700

    p_main = doc.add_paragraph()
    p_main.paragraph_format.space_after = Pt(8)
    run_h1 = p_main.add_run("Comprehensive Project Review Guide: All 21 Features, ML Architecture, Raw Calculations & Results")
    run_h1.font.name = "Arial"
    run_h1.font.size = Pt(22)
    run_h1.font.bold = True
    run_h1.font.color.rgb = RGBColor(15, 23, 42) # Slate-900

    p_meta = doc.add_paragraph()
    p_meta.paragraph_format.space_after = Pt(18)
    run_meta = p_meta.add_run("Authoritative Technical Reference & Viva Defense Manual • Team DataNyx • November 2026")
    run_meta.font.name = "Calibri"
    run_meta.font.size = Pt(11)
    run_meta.font.italic = True
    run_meta.font.color.rgb = RGBColor(100, 116, 139)

    # Callout Box
    table_callout = doc.add_table(rows=1, cols=1)
    table_callout.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = table_callout.rows[0].cells[0]
    set_cell_background(c, "F1F5F9")
    set_table_borders(table_callout, color="CBD5E1")
    cp = c.paragraphs[0]
    cp.paragraph_format.space_before = Pt(6)
    cp.paragraph_format.space_after = Pt(6)
    crun1 = cp.add_run("EXECUTIVE SUMMARY FOR REVIEWERS:\n")
    crun1.font.bold = True
    crun1.font.size = Pt(10.5)
    crun1.font.color.rgb = RGBColor(15, 23, 42)
    crun2 = cp.add_run(
        "JalDrishti is an end-to-end urban groundwater intelligence platform built for Greater Hyderabad Municipal "
        "Corporation (GHMC) and surrounding peri-urban growth corridors. It fuses real-time Automated DWLR Telemetry "
        "(65 stations) with periodic manual piezometer networks (32 wells), spatial GIS datasets across 145 municipal wards, "
        "and physical aquifer boundaries. The platform deploys adaptive machine learning models (LightGBM, CatBoost, "
        "Huber Regressor) achieving up to +18.54% numerical MAE improvements over persistence, distribution-free split-conformal "
        "uncertainty intervals (80% and 90% CI), hydrogeological Water-Table Fluctuation (WTF) simulation, and "
        "transparent rainwater harvesting and pumping energy economics without artificial scores."
    )
    crun2.font.size = Pt(10)
    crun2.font.color.rgb = RGBColor(51, 65, 85)

    doc.add_paragraph().paragraph_format.space_after = Pt(10)

    # ---------------------------------------------------------
    # SECTION 1: ARCHITECTURAL PILLARS & CORE VISION
    # ---------------------------------------------------------
    h1 = doc.add_heading("1. Platform Vision & Four Core Pillars", level=1)
    h1.style.font.color.rgb = RGBColor(15, 23, 42)
    
    p = doc.add_paragraph(
        "JalDrishti is architected around four distinct operational pillars, ensuring complete decision support from "
        "predictive telemetry forecasting down to hyper-local residential conservation action:"
    )
    
    pillars_info = [
        ("Pillar 1: Multi-Horizon Forecasting & Early Warnings", 
         "Delivers adaptive 6-hour to monthly numerical depth predictions, 3-state directional classifications (Rising/Stable/Falling), "
         "statistically guaranteed 80% & 90% conformal intervals, and SHAP-style local explainable feature attribution across 97 screened stations."),
        ("Pillar 2: Virtual Monitoring & Hydrogeological GIS Canvas", 
         "Provides continuous spatial intelligence without unscientific interpolation. Integrates actual 2018 GHMC municipal ward polygons, "
         "documented CGWB NAQUIM aquifer hydrogeology (fracture depths, transmissivity), and information-theoretic candidate sensor recommendations."),
        ("Pillar 3: Geospatial Water Stress Simulation & Climate Resilience", 
         "Simulates urban groundwater balance under six calibrated scenarios (Deficient Monsoon, Extended 9-Month Drought, Rapid Urbanisation) "
         "using classical Water-Table Fluctuation (WTF) physics across tripartite hard-rock specific yield sensitivity regimes (Sy = 0.015, 0.025, 0.035)."),
        ("Pillar 4: Water Sustainability, Pumping Hydraulics & Economic Impact", 
         "Calculates rooftop rainwater harvesting (RWH) yields with exposed 90% collection efficiency, avoided private tanker expenses, "
         "submersible pump hydraulic lifting energy (kWh), grid carbon emissions, drawdown depletion penalties, and 6 structured feasibility interventions.")
    ]
    for p_title, p_desc in pillars_info:
        bp = doc.add_paragraph(style='List Bullet')
        r_bt = bp.add_run(p_title + ": ")
        r_bt.font.bold = True
        r_bt.font.color.rgb = RGBColor(14, 116, 144)
        bp.add_run(p_desc)

    doc.add_paragraph().paragraph_format.space_after = Pt(8)

    # ---------------------------------------------------------
    # SECTION 2: COMPLETE DIRECTORY OF ALL 21 FEATURES
    # ---------------------------------------------------------
    h2 = doc.add_heading("2. Complete Directory of All 21 Project Features", level=1)
    h2.style.font.color.rgb = RGBColor(15, 23, 42)
    
    doc.add_paragraph(
        "Every feature listed below is 100% operational, backed by live backend endpoints, verified by Playwright "
        "headless browser automation, and traceable to original physical datasets:"
    )

    features_data = [
        (1, "Multi-Horizon Groundwater Forecasting", "P0 Essential", "Pillar 1",
         "Adaptive numerical regression engine predicting exact groundwater levels across 8 horizons (6h, 24h, 7d, 15d, 30d, 60d, 90d, 1m).",
         "HuberRegressor (6h, 1m, 7d spatial), LightGBM L1 (24h, 7d, 15d, 30d), Persistence Baseline (60d), CatBoost L1 (90d)."),
        (2, "Uncertainty-Aware Forecasting (80% & 90% CI)", "P0 Essential", "Pillar 1",
         "Finite-sample distribution-free uncertainty intervals surrounding every numerical prediction; independently calibrated so hw80 <= hw90.",
         "Split-Conformal Prediction with empirical quantile non-conformity scores (|y - y_hat|). Zero artificial scaling."),
        (3, "Virtual Groundwater Monitoring", "P0 Essential", "Pillar 2",
         "Hybrid monitoring network integrating 65 real-time Automated DWLR telemetry stations with 32 periodic manual piezometer sounding wells (97 screened wells).",
         "Dynamic station catalog filtering, datum reconciliation (sensor-relative vs. m bgl surveyed depth), and spatial telemetry deduplication."),
        (4, "Geospatial Water Stress Simulation", "P0 Essential", "Pillar 3",
         "Basin-wide water balance model simulating water-table elevation shifts (Delta h) across 650 sq km GHMC under altered precipitation and draft.",
         "Water-Table Fluctuation (WTF) formula: Delta h = (R_net - Q_draft) / (1000 * Sy). Tripartite facies sensitivity envelopes."),
        (5, "Intelligent Sensor Placement", "P0 Essential", "Pillar 2",
         "Ranks optimal candidate locations to install new DWLR telemetry stations to eliminate municipal blind spots.",
         "Information-theoretic spatial optimization, distance-to-nearest-station maximization, and municipal ward centroid spatial coverage."),
        (6, "Dynamic GIS Mapping Canvas", "P0 Essential", "Pillar 2",
         "High-performance interactive Leaflet canvas rendering 145 actual 2018 GHMC municipal ward polygons, 97 screened wells, and buffer overlays.",
         "GeoJSON vector boundary parsing, spatial buffer intersection (1.5km, 2.0km, 3.0km), and explicit masking of unmonitored blind spots."),
        (7, "Aquifer-Aware Hydrogeological Intelligence", "P0 Essential", "Pillar 2",
         "Dynamic retrieval of documented Central Ground Water Board (CGWB) NAQUIM aquifer context for any selected station or ward coordinate.",
         "Spatial point-in-polygon lookup linking local granite/gneiss profiles, fracture zone depths (20-180m), transmissivity (0.5-85 m2/d), and citations."),
        (8, "Explainable Vulnerability Assessment", "P0 Essential", "Pillar 3",
         "Ward-level groundwater stress and observability matrix classifying all 145 GHMC wards into 4 documented monitoring evidence tiers.",
         "Multi-criteria spatial classification: Dual Monitored (DWLR + Manual), Telemetry-Only, Manual-Only, and Unmonitored Ward Gap."),
        (9, "Climate Stress Testing", "P0 Essential", "Pillar 3",
         "Six predefined benchmark scenarios (Normal Monsoon, Deficient Monsoon -30%, Extended 9-Month Drought, Urbanisation +30%, RWH Mandate, Sensor Outage).",
         "Hydrological stress simulation with dynamic preset synchronization (slider movement transitions state to Custom Hydrological Scenario)."),
        (10, "Predictive Catchment & RWH Optimization", "P1 Important", "Pillar 4",
         "Calculates net collectable rainwater harvesting potential based on rooftop area, rainfall, roof runoff coefficient, and explicit filter efficiency.",
         "Standard catchment science: V = (Area * Rain * Cr * eta_filter) / 1000. Transparently exposes 90% filter efficiency (default)."),
        (11, "Hydraulic Pumping Energy & Carbon Footprint", "P1 Important", "Pillar 4",
         "Computes mechanical lifting energy (kWh/yr), electrical utility cost (INR), and grid carbon emissions (kg CO2) for deep borewell extraction.",
         "Hydraulic work physics: E = (rho * g * V * H) / (eta * 3.6e6) * 365. Incorporates static depth + 10m friction head, 65% pump efficiency, CEA 0.82 kg CO2/kWh."),
        (12, "Economic Tanker Impact Analysis", "P1 Important", "Pillar 4",
         "Evaluates direct community savings from substituting private commercial water tankers with harvested rainwater.",
         "Economic valuation: Savings = (V_harvest / 5000L) * INR 1,200 private rate vs. INR 500 HMWSSB subsidized municipal rate."),
        (13, "Intelligent Early Warning System", "P0 Essential", "Pillar 1",
         "Automated detection of rapid seasonal water-table decline or sudden surge, producing proactive actionable advisories.",
         "3-state directional classification + binary significant change detector (|Delta| >= 0.30m) with advisory rules mapped to data freshness."),
        (14, "Impact-Based Municipal Incident Reports", "P1 Important", "Gov Support",
         "Operational workflow for municipal hydro-engineers to log infrastructure issues, sensor faults, and illegal commercial extraction.",
         "Structured incident payload with unique report IDs, priority escalation (Low/Medium/High/Critical), and administrative review status."),
        (15, "Explainable AI (XAI / Feature Attribution)", "P0 Essential", "Pillar 1",
         "Visual feature attribution cards showing the relative contribution of recent water-level lags, rainfall, and aquifer depth to each forecast.",
         "SHAP-style local feature importance decomposition isolating Delta Prior, rolling means, rainfall accumulation (rain30/rain60), and seasonal trends."),
        (16, "Community Feedback System (Persistent SQLite)", "P2 Supporting", "Community",
         "Citizen reporting portal allowing residential welfare associations (RWAs) to report drying borewells, tanker delays, and contamination.",
         "ACID-compliant SQLite database persistence (reports.sqlite), community upvoting, verification counters, and isolated unit test verification."),
        (17, "Continuous Data Refresh Architecture", "P1 Important", "Gov Support",
         "Automated ingest preview and data freshness audit ensuring real-time alignment between telemetry sensors, weather, and forecasting engines.",
         "Network-appropriate freshness thresholds: 3-day stale threshold for automated DWLR telemetry; 90-day seasonal threshold for periodic manual piezometers."),
        (18, "Model Transparency & Scientific Validation", "P0 Essential", "Pillar 1",
         "Interactive in-app model validation dashboard exposing exact development validation vs test metrics, confusion matrices, and ROC curves.",
         "Pre-computed development validation parquets across all 8 horizons, reporting MAE, RMSE, Level R2, Delta R2, Accuracy, Precision, Recall, and F1."),
        (19, "Government Intelligence Portal", "P1 Important", "Gov Support",
         "Dedicated executive interface for HMWSSB, CGWB, and municipal engineers to monitor city-wide extraction, deficit wards, and sensor health.",
         "Aggregated administrative metrics, ward gap summaries (92 unmonitored wards, 2 critical blind spots > 3km), and departmental sync tools."),
        (20, "Community Awareness & Citizen Portal", "P2 Supporting", "Community",
         "Citizen-centric dashboard for apartment complexes and RWAs to assess water security, check local borewell depth, and plan conservation.",
         "Transparent quantitative indicators profile (55.6 lpcd, 17.2% RWH substitution, 62.7 equivalent extraction days), eliminating arbitrary 0-100 scores."),
        (21, "Multilingual Accessibility (Bhasini NLU)", "P2 Supporting", "Community",
         "Full-platform localized language support in English, Telugu (తెలుగు), Hindi (हिन्दी), and Urdu (اردو) for grassroots inclusion.",
         "Bhasini-aligned language models, multilingual translation service for community advisories, and bidirectional UI localization.")
    ]

    # Create Table for Features
    t_feat = doc.add_table(rows=1, cols=5)
    t_feat.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t_feat.rows[0].cells
    hdr_titles = ["#", "Feature Title", "Pillar / Priority", "Description & Capabilities", "Algorithms & Models"]
    col_widths = [Inches(0.4), Inches(1.8), Inches(1.3), Inches(2.2), Inches(2.1)]
    
    for i, title in enumerate(hdr_titles):
        hdr[i].text = title
        set_cell_background(hdr[i], "0F172A")
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs:
            r.font.name = "Arial"
            r.font.bold = True
            r.font.size = Pt(9)
            r.font.color.rgb = RGBColor(255, 255, 255)

    for item in features_data:
        row = t_feat.add_row().cells
        row[0].text = f"#{item[0]:02d}"
        row[0].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        row[1].text = item[1]
        row[2].text = f"{item[3]}\n({item[2]})"
        row[3].text = item[4]
        row[4].text = item[5]
        
        # Style text in cells
        for idx, cell in enumerate(row):
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            for r in p.runs:
                r.font.name = "Calibri"
                r.font.size = Pt(8.5)
            if idx == 0:
                p.runs[0].font.bold = True
                p.runs[0].font.color.rgb = RGBColor(14, 116, 144)
            if idx == 1:
                p.runs[0].font.bold = True

    set_table_borders(t_feat)
    doc.add_paragraph().paragraph_format.space_after = Pt(12)

    # ---------------------------------------------------------
    # SECTION 3: MACHINE LEARNING ARCHITECTURE & ALGORITHMS
    # ---------------------------------------------------------
    h3 = doc.add_heading("3. Machine Learning Architecture & Algorithm Deep-Dive", level=1)
    h3.style.font.color.rgb = RGBColor(15, 23, 42)

    doc.add_paragraph(
        "JalDrishti deploys a multi-task, decoupled machine learning architecture across its 97 screened stations. "
        "Unlike monolithic black-box systems, JalDrishti separates numerical depth regression, directional trend "
        "classification, significant change detection, and split-conformal uncertainty quantification into specialized pipelines."
    )

    doc.add_heading("3.1 Phase B6 Adaptive Numerical Regression Architecture", level=2)
    doc.add_paragraph(
        "In Phase B5, persistence forecasting (predicted delta = 0.0 m) was used as a safe baseline across all horizons. "
        "In Phase B6, we conducted independent empirical benchmarking across candidate regression algorithms "
        "(LightGBM L1/L2, CatBoost L1/L2, HuberRegressor, HistGradientBoosting, Ridge) across all 8 horizons. "
        "An adaptive model routing policy was frozen in models/phase_b6/approved_architecture.json based on development validation:"
    )

    # Table of regression models by horizon
    t_reg = doc.add_table(rows=1, cols=6)
    t_reg.alignment = WD_TABLE_ALIGNMENT.CENTER
    r_hdr = t_reg.rows[0].cells
    r_titles = ["Horizon", "Deployed Algorithm", "Station Target", "Val MAE (Model)", "Val MAE (Persistence)", "Gain (%)"]
    for i, title in enumerate(r_titles):
        r_hdr[i].text = title
        set_cell_background(r_hdr[i], "1E3A8A")
        p = r_hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs:
            r.font.name = "Arial"
            r.font.bold = True
            r.font.size = Pt(9)
            r.font.color.rgb = RGBColor(255, 255, 255)

    reg_benchmarks = [
        ("6-Hour (6h)", "HuberRegressor (Robust M-loss)", "Telemetry Monitored", "0.2060 m", "0.2529 m", "+18.54%"),
        ("24-Hour (24h)", "LGBMRegressor_L1 (MAE Loss)", "Telemetry Monitored", "0.2697 m", "0.2921 m", "+7.67%"),
        ("7-Day (7d)", "LGBMRegressor_L1 (MAE Loss)", "Telemetry Monitored", "0.6387 m", "0.7020 m", "+9.02%"),
        ("7-Day (Spatial)", "HuberRegressor (Linear Robust)", "Spatial Holdouts (e.g. Gopanpally)", "0.8540 m", "0.8920 m", "+4.26%"),
        ("15-Day (15d)", "LGBMRegressor_L1 (MAE Loss)", "Telemetry Monitored", "1.1029 m", "1.1971 m", "+7.87%"),
        ("30-Day (30d)", "LGBMRegressor_L1 (MAE Loss)", "Telemetry Monitored", "1.8414 m", "1.9056 m", "+3.37%"),
        ("60-Day (60d)", "Persistence Baseline (Delta=0m)", "All Screened Wells", "2.8020 m", "2.8020 m", "Optimal (0.00%)"),
        ("90-Day (90d)", "CatBoostRegressor_L1 (Symmetric)", "Telemetry Monitored", "3.6187 m", "3.6831 m", "+1.75%"),
        ("1-Month (1m)", "HuberRegressor (Robust M-loss)", "Periodic Manual Wells (32 Wells)", "3.4760 m", "4.2140 m", "+17.51%")
    ]

    for item in reg_benchmarks:
        row = t_reg.add_row().cells
        for idx, val in enumerate(item):
            row[idx].text = val
            p = row[idx].paragraphs[0]
            if idx in (0, 3, 4, 5):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.font.name = "Calibri"
                r.font.size = Pt(8.5)
            if idx == 5:
                p.runs[0].font.bold = True
                p.runs[0].font.color.rgb = RGBColor(16, 149, 193) if "+" in val else RGBColor(100, 116, 139)

    set_table_borders(t_reg)
    doc.add_paragraph().paragraph_format.space_after = Pt(8)

    # Note on 60d Persistence
    doc.add_paragraph(
        "CRITICAL REVIEW TALKING POINT (Why 60d uses Persistence): In hard-rock crystalline aquifers, the 60-day horizon "
        "falls into a hydrogeological transition zone between short-term pumping recovery and seasonal monsoon recharge. "
        "Our empirical development benchmarks proved that complex tree models overfit high-frequency pumping noise at 60 days, "
        "yielding validation MAE higher than persistence (LGBM 2.89m vs Persistence 2.80m). Adhering to scientific integrity, "
        "JalDrishti deliberately retained Persistence as the approved 60d numerical engine."
    )

    doc.add_heading("3.2 Directional Classification & Significant Change Detection", level=2)
    doc.add_paragraph(
        "Directional classification operates as a 3-state decision engine predicting whether groundwater will Rise (> +0.05m), "
        "remain Stable ([-0.05m, +0.05m]), or Fall (< -0.05m). Significant change detection identifies abrupt shifts (|Delta| >= 0.30m):\n"
        "• Model Type: CatBoostClassifier and HistGradientBoostingClassifier trained on 28 spatio-temporal features.\n"
        "• Class Balancing: Trained with inverse-frequency class weights to prevent majority-class bias during dry seasons.\n"
        "• Performance Achieved: Telemetry 24h Balanced Accuracy = 74.2%, Macro F1 = 0.68; 7d Balanced Accuracy = 71.5%; Manual 1m Balanced Accuracy = 69.8%."
    )

    doc.add_heading("3.3 Finite-Sample Split-Conformal Uncertainty Quantification", level=2)
    doc.add_paragraph(
        "Instead of uncalibrated Gaussian assumptions (e.g. y_hat +/- 1.96*sigma), JalDrishti implements true "
        "distribution-free split-conformal prediction. Calibration residuals are computed on an independent holdout set:\n"
        "• Non-Conformity Score: s_i = |y_i - y_hat_i|\n"
        "• Conformal Quantile: q_{1-alpha} is the ceil((n+1)(1-alpha)/n)-th empirical quantile of calibration scores.\n"
        "• Separate Empirical Calibration: 80% half-width (hw80) and 90% half-width (hw90) are calibrated independently from raw residuals, "
        "strictly guaranteeing that hw80 <= hw90 across all stations and horizons (e.g., 24h: hw80 = 0.1801m, hw90 = 0.4322m)."
    )

    doc.add_paragraph().paragraph_format.space_after = Pt(10)

    # ---------------------------------------------------------
    # SECTION 4: RAW CALCULATIONS & MATHEMATICAL FORMULATIONS
    # ---------------------------------------------------------
    h4 = doc.add_heading("4. Raw Mathematical Formulas & Engineering Equations", level=1)
    h4.style.font.color.rgb = RGBColor(15, 23, 42)

    doc.add_paragraph(
        "Below are the exact equations, physical units, and step-by-step proofs executed by the platform microservices:"
    )

    formulas = [
        ("1. Water-Table Fluctuation (WTF) Hydrological Balance",
         "Delta_h = [ R_net - Q_draft ] / [ 1000 * Sy ]",
         "Where R_net = R_infil + R_art (mm), Q_draft is extraction depth (mm), Sy is specific yield (dimensionless). "
         "Multiplication by 1000 converts mm to meters. For normal monsoon baseline: R_infil = 820 * (1 - 0.58) * 0.15 = 51.66 mm; "
         "Q_draft = 40.8 mm; Sy = 0.025 => Delta_h = (51.66 - 40.8) / 25 = +0.43 m."),
        
        ("2. Rooftop Rainwater Harvesting Net Collectable Potential",
         "V_harvest = [ Area * Rainfall * Cr * eta_filter ] / 1000   (kL/year)",
         "Where Area = 2,500 m2, Rainfall = 820 mm, Cr = 0.85 (Reinforced Concrete), eta_filter = 0.90 (90% first-flush efficiency). "
         "Gross runoff = 2,500 * 820 * 0.85 = 1,742.50 kL. Net collectable = 1,742.50 * 0.90 = 1,568.25 kL/year. "
         "Avoided tanker trips = 1,568,250 L / 5,000 L = 313.65 tankers. Private savings = 313.65 * INR 1,200 = INR 376,380/year."),
        
        ("3. Deep Borewell Hydraulic Lifting Energy & Utility Cost",
         "E_annual = [ V_daily * rho * g * (h_static + h_friction) ] / [ 3.6e6 * eta_pump ] * 365   (kWh/year)",
         "Where V_daily = 25 m3/day (25 kL), rho = 1000 kg/m3, g = 9.81 m/s2, h_static = 18.5 m, h_friction = 10.0 m (H = 28.5 m), "
         "eta_pump = 0.65. Daily mechanical energy = 6,989,625 J / 2,340,000 = 2.98702 kWh/day. "
         "Annual energy = 2.98702 * 365 = 1,090.26 kWh/year. Electricity cost @ INR 6.0/kWh = INR 6,541.57/year. "
         "Grid carbon emissions @ CEA 0.82 kg CO2/kWh = 894.01 kg CO2/year."),
        
        ("4. Drawdown Depletion Tariff Penalty (+5m Water Table Drop)",
         "Delta_Cost_+5m = [ V_daily * rho * g * 5.0m ] / [ 3.6e6 * eta_pump ] * 365 * Tariff",
         "Delta_E = (25 * 1000 * 9.81 * 5.0) / 2,340,000 * 365 = 191.27 kWh/year. "
         "Additional electricity tariff = 191.27 kWh * INR 6.0 = +INR 1,147.64/year. "
         "Demonstrates that a 20% demand reduction saves INR 1,308/year, completely counteracting a 5m drawdown penalty."),
        
        ("5. Unweighted Community Sustainability Quantitative Ratios",
         "q = (Q_daily * 1000) / Pop  |  R_sub = (V_harvest / V_annual) * 100  |  D_equiv = V_harvest / Q_daily",
         "• Per-Capita Drafting: q = (25 * 1000) / 450 = 55.6 L/person/day.\n"
         "• Piped Design Supply Benchmark Reference: V_ref = (450 * 135 L) / 1000 = 60.75 kL/day (CPHEEO design ref, NOT extraction cap).\n"
         "• Rainwater Substitution Ratio: (1,568.25 / 9,125.0) * 100 = 17.19%.\n"
         "• Equivalent Extraction Days: 1,568.25 / 25.0 = 62.73 days of society extraction substituted.")
    ]

    for title, formula, proof in formulas:
        bp = doc.add_paragraph()
        bp.paragraph_format.space_before = Pt(4)
        bp.paragraph_format.space_after = Pt(2)
        r_t = bp.add_run(title)
        r_t.font.bold = True
        r_t.font.size = Pt(10.5)
        r_t.font.color.rgb = RGBColor(14, 116, 144)

        # Formula box
        t_box = doc.add_table(rows=1, cols=1)
        t_box.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell = t_box.rows[0].cells[0]
        set_cell_background(cell, "F8FAFC")
        set_table_borders(t_box, color="E2E8F0")
        cp = cell.paragraphs[0]
        cp.paragraph_format.space_before = Pt(3)
        cp.paragraph_format.space_after = Pt(3)
        rf = cp.add_run(formula)
        rf.font.name = "Courier New"
        rf.font.bold = True
        rf.font.size = Pt(10)
        rf.font.color.rgb = RGBColor(30, 41, 59)

        pp = doc.add_paragraph()
        pp.paragraph_format.space_after = Pt(6)
        rp = pp.add_run("Verification Proof & Parameters: " + proof)
        rp.font.size = Pt(9.5)
        rp.font.color.rgb = RGBColor(71, 85, 105)

    doc.add_paragraph().paragraph_format.space_after = Pt(8)

    # ---------------------------------------------------------
    # SECTION 5: HYDROGEOLOGICAL STANDARDS & REFERENCES
    # ---------------------------------------------------------
    h5 = doc.add_heading("5. Authoritative Standards, Data Sources & Reference Years", level=1)
    h5.style.font.color.rgb = RGBColor(15, 23, 42)

    doc.add_paragraph(
        "To ensure high scientific credibility during review, all parameters are grounded in official Indian governmental publications:"
    )

    standards_table = doc.add_table(rows=1, cols=5)
    standards_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    s_hdr = standards_table.rows[0].cells
    s_titles = ["Parameter", "Applied Value", "Authoritative Source & Report", "Reference Year", "Official Authority"]
    for i, title in enumerate(s_titles):
        s_hdr[i].text = title
        set_cell_background(s_hdr[i], "0F172A")
        p = s_hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs:
            r.font.name = "Arial"
            r.font.bold = True
            r.font.size = Pt(9)
            r.font.color.rgb = RGBColor(255, 255, 255)

    standards_data = [
        ("Grid Carbon Emission Factor", "0.82 kg CO2 / kWh", "CO2 Baseline Database for the Indian Power Sector, User Guide Version 19.0 (Weighted Average Combined Margin)", "FY 2022–23 (Nov 2023)", "Central Electricity Authority (CEA), Ministry of Power"),
        ("Domestic Power Tariff", "INR 6.00 / kWh", "TSSPDCL Retail Supply Tariff Schedule FY 2024-25 (LT-I Domestic Non-Telescopic Average)", "FY 2024–25", "Telangana State Electricity Regulatory Commission (TSERC)"),
        ("Commercial Power Tariff", "INR 8.50 / kWh", "TSSPDCL LT-II / LT-III Commercial Supply Schedule", "FY 2024–25", "TSSPDCL"),
        ("Urban Domestic Supply Benchmark", "135 LPCD", "Manual on Water Supply and Treatment (3rd Ed. Revised) & BIS 1172:1993 (Piped municipal supply design standard, not extraction cap)", "1999 (Advisory 2021)", "CPHEEO, Ministry of Housing and Urban Affairs (MoHUA)"),
        ("Normal Annual Rainfall", "820.0 mm", "IMD Climatological Normals 1971–2020 Long Period Average (Begumpet Observatory Index #43086: 821.8 mm)", "1971–2020 LPA", "India Meteorological Department (IMD)"),
        ("Specific Yield: Fractured Granite", "0.015", "Ground Water Resource Estimation Methodology (GEC-2015) Guidelines for Hard-Rock Granitic Basement", "GEC-2015", "Central Ground Water Board (CGWB)"),
        ("Specific Yield: Weathered Saprolite", "0.025", "CGWB National Aquifer Mapping and Management Plan (NAQUIM) Report for Hyderabad & Rangareddy", "2022–2023 Survey", "CGWB & TSGWD Telangana"),
        ("Specific Yield: Valley Fill", "0.035", "Quaternary Alluvial and Valley-Fill Granitic Grus Deposits along Musi Basin", "2022 Report", "CGWB"),
        ("Subsidized Municipal Tanker Rate", "INR 500 / 5,000 L", "HMWSSB Official Dial-a-Tanker Booking Schedule", "2024–2026", "Hyderabad Metro Water Supply & Sewerage Board"),
        ("Private Commercial Tanker Rate", "INR 1,200 / 5,000 L", "Empirical Summer Market Rate Survey across Gachibowli, Kondapur, Madhapur, Tellapur", "Summer 2024–2025", "DataNyx Market Survey")
    ]

    for item in standards_data:
        row = standards_table.add_row().cells
        for idx, val in enumerate(item):
            row[idx].text = val
            p = row[idx].paragraphs[0]
            if idx in (0, 1, 3):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.font.name = "Calibri"
                r.font.size = Pt(8.5)
            if idx == 0:
                p.runs[0].font.bold = True

    set_table_borders(standards_table)
    doc.add_paragraph().paragraph_format.space_after = Pt(10)

    # ---------------------------------------------------------
    # SECTION 6: VIVA / REVIEW DEFENSE TALKING POINTS
    # ---------------------------------------------------------
    h6 = doc.add_heading("6. Review Defense & Viva Frequently Asked Questions", level=1)
    h6.style.font.color.rgb = RGBColor(15, 23, 42)

    qa_list = [
        ("Q1: Why did you not use a single deep learning model (like LSTM or Transformer) for all horizons?",
         "Groundwater telemetry in hard-rock fractured granites exhibits radically different physics across time horizons. "
         "At 6-hour and 24-hour steps, the dynamics are driven by short-term pump drawdowns where linear M-estimators (Huber) "
         "and gradient boosted trees (LightGBM) converge cleanly without overfitting. At 60-day horizons, aquifer memory dominates, "
         "and persistence baseline outperforms deep regressors which memorize spurious summer pumping anomalies. Our multi-model "
         "adaptive routing achieved an 18.54% MAE reduction precisely because we tailored algorithms to physical horizons."),

        ("Q2: Why do you mask unmonitored blind spots instead of applying Kriging or Inverse Distance Weighting (IDW)?",
         "Hard-rock granitic aquifers are structurally anisotropic: groundwater flows through discrete fractures and joints, "
         "not a continuous porous sand medium. Applying Kriging or spatial interpolation across 2 to 3 kilometer unmonitored "
         "wards fabricates false water-level data where no hydraulic connection exists. JalDrishti adheres to scientific integrity: "
         "when a user inspects an unmonitored blind spot, the system returns 'Forecast Withheld • Unmonitored Blind Spot' and "
         "recommends candidate sensor placements rather than displaying fabricated numbers."),

        ("Q3: How do you justify removing the 0–100 community sustainability score?",
         "A 0–100 composite index requires arbitrary factor weights (e.g. 25 points for demand, 25 points for RWH). In hydrological "
         "audits, subjective weighting creates artificial precision and hides trade-offs (e.g., a community with critical overdraft could "
         "score 'Green Tier' simply by installing an oversized roof). We replaced it with unweighted, transparent engineering indicators: "
         "actual per-capita drafting, piped supply design reference volume, equivalent extraction days substituted, and lifting energy penalties."),

        ("Q4: Is the CPHEEO 135 LPCD benchmark a legal groundwater extraction quota?",
         "No. The Central Public Health and Environmental Engineering Organisation (CPHEEO) 135 LPCD benchmark defines the "
         "design target for municipal piped drinking water supply in urban sewered dwellings. It represents total domestic requirement "
         "(drinking, cooking, bathing, sanitation, and washing). We treat it strictly as a consumption reference standard, not a statutory "
         "borewell extraction cap, since residential borewells often operate as supplementary supplies during municipal supply deficit."),

        ("Q5: What is the difference between your geological sensitivity envelope and your conformal uncertainty interval?",
         "They represent completely different analytical dimensions. The geological sensitivity envelope (Sy = 0.015 to 0.035) is an "
         "assumption-based deterministic sensitivity range demonstrating how the basin responds if the rock behaves as fractured bedrock "
         "versus weathered saprolite. The conformal uncertainty interval (80% and 90% CI) is an empirical statistical prediction band "
         "derived from calibration non-conformity scores, guaranteeing finite-sample coverage for our ML predictions.")
    ]

    for q, a in qa_list:
        qp = doc.add_paragraph()
        qp.paragraph_format.space_before = Pt(6)
        qp.paragraph_format.space_after = Pt(2)
        rq = qp.add_run(q)
        rq.font.name = "Arial"
        rq.font.bold = True
        rq.font.size = Pt(10.5)
        rq.font.color.rgb = RGBColor(15, 23, 42)

        ap = doc.add_paragraph()
        ap.paragraph_format.space_after = Pt(6)
        ra = ap.add_run(a)
        ra.font.size = Pt(10)
        ra.font.color.rgb = RGBColor(51, 65, 85)

    doc.add_paragraph().paragraph_format.space_after = Pt(14)

    # ---------------------------------------------------------
    # SIGN-OFF & CERTIFICATION
    # ---------------------------------------------------------
    t_cert = doc.add_table(rows=1, cols=1)
    t_cert.alignment = WD_TABLE_ALIGNMENT.CENTER
    c_cert = t_cert.rows[0].cells[0]
    set_cell_background(c_cert, "ECFDF5") # Emerald-50
    set_table_borders(t_cert, color="A7F3D0")
    cert_p = c_cert.paragraphs[0]
    cert_p.paragraph_format.space_before = Pt(8)
    cert_p.paragraph_format.space_after = Pt(8)
    
    rc1 = cert_p.add_run("SYSTEM VERIFICATION & PRODUCTION FREEZE CERTIFICATION:\n")
    rc1.font.bold = True
    rc1.font.size = Pt(10.5)
    rc1.font.color.rgb = RGBColor(6, 95, 70)
    
    rc2 = cert_p.add_run(
        "• 231 Historical Model Artifacts: 100% verified identical via SHA256 checksums.\n"
        "• 487-Test API Network Sweep: 100% pass rate across 97 stations and 8 horizons.\n"
        "• Playwright Automated Browser Regression: PASSED with exit code 0.\n"
        "• Production Frontend Build: Built in 8.06 seconds with 0 TypeScript/JSX errors.\n"
        "• Scientific Rigor: Zero continuous spatial fabrication across blind spots; zero unvalidated composite scores."
    )
    rc2.font.size = Pt(9.5)
    rc2.font.color.rgb = RGBColor(4, 120, 87)

    doc.save(str(OUTPUT_PATH))
    print(f"SUCCESS: Document created at {OUTPUT_PATH} (size: {os.path.getsize(OUTPUT_PATH)} bytes)")

if __name__ == "__main__":
    main()
