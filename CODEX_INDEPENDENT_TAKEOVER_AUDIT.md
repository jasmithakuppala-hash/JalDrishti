# JalDrishti independent takeover audit

## Initial read-only inspection

All 231 files under models/ matched the named backup by relative path and full SHA-256. No project .git directory was present and git status failed at an ancestor. Timestamps establish file order only. GIS changed at 02:32, the evaluation script at 02:45 and the engine at 02:56 on November 29. The previous author cannot be independently established.

The eight configured directional artifacts, both hierarchical stages, eight event detectors, and persistence policy exist. The hierarchy multiplies conditional direction by change probability, consistent with train_and_evaluate_b5.py:878. Source inspection found these defects before corrections.

* services/ml_engine.py:154 uses future rows if history before cutoff is empty. predict at line 653 takes the latest reading even for a retrospective origin. Lines 641–648 silently substitute an unsupported horizon. Lines 482–570 invent equal feature importances and infer direction from feature names.
* scripts/verification/independent_model_evaluation.py:219 estimates 80% coverage on the same test residuals used to choose the radius. Line 303 onward overwrites previous reproduction tables. Undefined ROC-AUC can become 50%.
* scripts/phase_b5/train_and_evaluate_b5.py:698–705 draws calibration rows from the development pool also eligible for fitting. Nominal coverage is not a validated local guarantee. The feature extractor at line 292 contains learned-pipeline conventions including default profile constants, zero neighbor aggregates and regional point weather delayed two days. These are limitations even with exact serving parity.
* services/gis.py:81 fixes freshness to March 1. ForecastAndWarnings.tsx:218 reads sample alerts, line 241 scales the 90% band to invent an 80% band, and line 1100 onward contains literal performance metrics.
* PortalsAndRoadmap.tsx:90 builds municipal advice from static zone evidence and sample warnings. SimulationAndInterventions.tsx:258 ranks predefined interventions. These include conservation, staggered pumping, harvesting, recharge structures, alternative supply, recycled water and sensor placement. They do not establish site feasibility, pumping limits or restoration volumes.

## Initial feature assessment

Scope follows items 1–20 in FRONTEND_BACKEND_INTEGRATION_PLAN.md. Its item 21 is cross-cutting translation.

|#|Capability|Initial classification and evidence|
|---|---|---|
|1|Forecasts|Partially functional. Artifact inference with origin and routing defects.|
|2|Intervals|Broken. Frontend scales the outer width.|
|3|Monitoring|Partially functional. Catalog fetch with fallback counts.|
|4|Stress simulation|Partially functional. Scenario API, location parity untested.|
|5|Sensor placement|Partially functional. API plus sample fallback.|
|6|GIS map|Partially functional. Station geometry wired, layers unverified.|
|7|Aquifer intelligence|Partially functional. Regional evidence returned by location.|
|8|Vulnerability|Static zone indicators displayed in portal.|
|9|Climate stress|Partially functional. Scenario presets with assumptions.|
|10|Intervention optimisation|Static intervention catalog and scores.|
|11|Recharge potential|Partially functional. Calculator, site infiltration unverified.|
|12|Economics|Partially functional. Assumption-dependent calculator.|
|13|Warnings|Static feed despite backend event inference.|
|14|Municipal reports|Partially functional. Live incidents mixed with sample claims.|
|15|XAI|Broken. Synthetic attribution fallback.|
|16|Feedback|Partially functional. SQLite API and sample records.|
|17|Continuous refresh|Static refresh log.|
|18|Transparency|Static performance table.|
|19|Government portal|Partially functional. Mixed live and sample data.|
|20|Community portal|Partially functional. Incident API and static zone guidance.|

Priority order is causal forecasting and interval provenance, selected-station warnings and history, location/scenario parity, then browser verification of the full matrix. Initial engineering estimate 2–4 days including independent QA. Historical benchmark reports are retained as prior evidence.
