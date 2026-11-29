# JalDrishti: Final Machine Learning Architecture Specification

**Project:** Community Water Stress Forecasting and Early Warning System for Hyderabad  
**Hackathon:** DataNyx UrbanTech (Problem Statement 1705)  
**Status:** FROZEN & APPROVED FOR PRODUCTION INTEGRATION  
**Date of Freeze:** November 28, 2026  
**Reference Configuration:** [models/phase_b5/frozen_architecture.json](file:///c:/Users/rithv/OneDrive/Documents/Desktop/JalDrishti/models/phase_b5/frozen_architecture.json)  

---

## 1. Architectural Blueprint & Multi-Engine Hybrid Design

JalDrishti employs a decoupled, multi-engine hybrid architecture that separates physical depth bounding, directional advisory classification, and critical event detection into three independent, specialized subsystems:

```mermaid
flowchart TD
    Raw["Raw Telemetry / Manual Well Observation y(t)"] --> Val["Phase 5 Spatial & GIS Validation Engine"]
    Val --> Causal["Causal Spatiotemporal Graph & Feature Pipeline (81 Features)"]
    
    subgraph Engine1 ["Engine 1: Numerical Forecaster (Physical Level Bounding)"]
        Causal --> Persist["Persistence Baseline Engine (y(t+tau) = y(t))"]
        Persist --> Bounds["Calibrated Empirical Conformal Bounds (80% & 90%)"]
    end
    
    subgraph Engine2 ["Engine 2: Directional Advisory Classifier"]
        Causal --> ClassModel["Horizon-Specific Classifier (HGB / MoE / Soft-Hierarchical)"]
        ClassModel --> DirLabel["Increasing / Stable / Decreasing Advisory"]
        ClassModel --> Conf["Calibrated Confidence Score P(class)"]
    end
    
    subgraph Engine3 ["Engine 3: Critical Significant-Change Early Warning"]
        Causal --> EventDet["Calibrated Binary Event Detector (|delta y| > theta)"]
        EventDet --> Gate{"Horizon Spatial Verification Status"}
        Gate -->|6h, 24h, 7d, 15d, 30d| ActiveAlert["Active Automated Early Warning Alert"]
        Gate -->|60d, 90d, 1m| DisabledAlert["AUTOMATED ALERT DISABLED (Spatial Drift / Small-N)"]
    end
    
    Bounds --> Synthesis["Unified JalDrishti Multi-Horizon Advisory Payload"]
    DirLabel --> Synthesis
    Conf --> Synthesis
    ActiveAlert --> Synthesis
    DisabledAlert --> Synthesis
    
    Synthesis --> Gov["Government Dashboard (HMWSSB / CGWB / GHMC)"]
    Synthesis --> RWA["Community RWA Multilingual Advisory Feed"]
```

---

## 2. Horizon Support Matrix & Selected Production Models

Exactly one model architecture is frozen for each horizon and predictive task:

| Horizon | Lead Time | Network | Selected Numerical Engine | Selected Direction Classifier | Selected Event Detector | Automated Event Advisory Status | Feature Count | Training Samples ($N$) | Training Stations |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **6h** | 6 hours | Telemetry | Persistence Baseline | `HistGradientBoostingClassifier` | `B5_Dedicated_Event_Detector` | **ENABLED** (ROC-AUC: 87.90%) | 81 | 45,141 | 557 |
| **24h** | 24 hours | Telemetry | Persistence Baseline | `HistGradientBoostingClassifier` | `B5_Dedicated_Event_Detector` | **ENABLED** (ROC-AUC: 86.57%) | 81 | 45,410 | 557 |
| **7d** | 7 days | Telemetry | Persistence Baseline | `HistGradientBoostingClassifier` | `B5_Dedicated_Event_Detector` | **ENABLED** (ROC-AUC: 83.30%) | 81 | 45,382 | 556 |
| **15d** | 15 days | Telemetry | Persistence Baseline | `B5_Hydrological_MoE` | `B5_Dedicated_Event_Detector` | **ENABLED** (ROC-AUC: 83.66%) | 81 | 44,597 | 556 |
| **30d** | 30 days | Telemetry | Persistence Baseline | `B5_Joint_MultiTask` | `B5_Dedicated_Event_Detector` | **ENABLED** (ROC-AUC: 82.89%) | 81 | 45,304 | 556 |
| **60d** | 60 days | Telemetry | Persistence Baseline | `B5_Hierarchical_Tuned_Soft` | `B5_Dedicated_Event_Detector` | **DISABLED (Spatial Drift)** | 81 | 42,096 | 556 |
| **90d** | 90 days | Telemetry | Persistence Baseline | `B5_Hierarchical_Tuned_Soft` | `B5_Dedicated_Event_Detector` | **DISABLED (Spatial Drift)** | 81 | 42,381 | 554 |
| **1m** | 1 month | Manual | Persistence Baseline | `CatBoostClassifier` | `B5_Dedicated_Event_Detector` | **DISABLED (Small-N Drift)** | 81 | 177,698 | 1,451 |

---

## 3. Policy on Inactive & Disabled Automated Advisories

### 1. Spatial Extrapolation Drift (60-Day & 90-Day Telemetry)
- **Empirical Evidence:** On retrospective temporal holdouts, 60d and 90d event detectors achieve strong predictive discrimination (ROC-AUC **78.60%** and **76.20%**, Youden $J \ge 0.35$). However, when extrapolated to unseen spatial held stations in differing micro-watersheds, spatial ROC-AUC falls to **42.20% (60d)** and **27.05% (90d)**, with false-positive rates reaching **90.48%** and **100.00%** (negative informedness $J = -0.0303$).
- **Operational Rule:** **Automated event alerts are strictly DISABLED for 60d and 90d spatial predictions.** Users viewing 60d or 90d forecasts for uninstrumented borewells receive numerical level bounds and seasonal directional trend indicators, but no automated emergency change alarm is triggered.

### 2. Manual Monthly Small-Sample Degeneracy (1-Month Manual)
- **Empirical Evidence:** In the quarantined retrospective 2026 spatial validation set, only 4 observations exist due to state quarterly manual monitoring schedules. The event detector flagged all 4 samples positive, yielding 100% recall and 100% false-positive rate. This is mathematically identical to a trivial Always-Positive dummy predictor (Informedness $J = 0.0000$).
- **Operational Rule:** **Automated event alerts are DISABLED for manual spatial predictions.** Only verified historical trend tracking and calibrated conformal depth bounds are surfaced.

---

## 4. Hydro-Informatics Infeasibility of 1-Hour Telemetry Forecasting

1. **Hardware Sampling Boundaries:** State Digital Water Level Recorders (DWLR) across Telangana record and transmit on a strict **6-hourly cadence** (`00:00, 06:00, 12:00, 18:00 UTC/IST`). Zero physically measured 1-hour records exist in government repositories.
2. **Prohibition of Interpolated Ground Truth:** Sub-sampling to 1 hour using linear or cubic spline interpolation fabricates synthetic ground truth. In urban aquifers, morning and evening submersible pumping cycles cause rapid drawdown and subsequent recovery; smooth interpolation masks these physical spikes and creates fictitious targets.
3. **Architecture Decision:** JalDrishti prohibits synthetic hourly interpolation and establishes **6 hours as the minimum physical temporal resolution**.

---

## 5. Mandatory Advisory Terminology & Verification Protocol

Until a wellhead collar elevation is geodetically surveyed relative to Mean Sea Level (MSL), advisory directions are strictly presented to users as:
- **Telemetry Network:**
  * `"Increasing Measurement"` (Transducer reading rising; potential recharge)
  * `"Decreasing Measurement"` (Transducer reading falling; potential drawdown)
  * `"Stable Measurement"` ($|\Delta y| \le \theta$)
- **Manual Open-Well Network:**
  * `"Rising Water Table"` (Depth decreasing, aquifer recovery)
  * `"Falling Water Table"` (Depth increasing, aquifer stress)

---

## 6. Concrete Model Artifact Paths

All approved model artifacts are serialized and version-locked in the repository:
- **Numerical Baseline Engine:** [models/phase4/approved.json](file:///c:/Users/rithv/OneDrive/Documents/Desktop/JalDrishti/models/phase4/approved.json)
- **Production Architecture Config:** [models/phase_b5/frozen_architecture.json](file:///c:/Users/rithv/OneDrive/Documents/Desktop/JalDrishti/models/phase_b5/frozen_architecture.json)
- **Event Detectors:**
  * 6h: [models/phase_b5/event_detector_6h.joblib](file:///c:/Users/rithv/OneDrive/Documents/Desktop/JalDrishti/models/phase_b5/event_detector_6h.joblib)
  * 24h: [models/phase_b5/event_detector_24h.joblib](file:///c:/Users/rithv/OneDrive/Documents/Desktop/JalDrishti/models/phase_b5/event_detector_24h.joblib)
  * 7d: [models/phase_b5/event_detector_7d.joblib](file:///c:/Users/rithv/OneDrive/Documents/Desktop/JalDrishti/models/phase_b5/event_detector_7d.joblib)
  * 15d: [models/phase_b5/event_detector_15d.joblib](file:///c:/Users/rithv/OneDrive/Documents/Desktop/JalDrishti/models/phase_b5/event_detector_15d.joblib)
  * 30d: [models/phase_b5/event_detector_30d.joblib](file:///c:/Users/rithv/OneDrive/Documents/Desktop/JalDrishti/models/phase_b5/event_detector_30d.joblib)
  * 60d: [models/phase_b5/event_detector_60d.joblib](file:///c:/Users/rithv/OneDrive/Documents/Desktop/JalDrishti/models/phase_b5/event_detector_60d.joblib)
  * 90d: [models/phase_b5/event_detector_90d.joblib](file:///c:/Users/rithv/OneDrive/Documents/Desktop/JalDrishti/models/phase_b5/event_detector_90d.joblib)
  * 1m: [models/phase_b5/event_detector_1m.joblib](file:///c:/Users/rithv/OneDrive/Documents/Desktop/JalDrishti/models/phase_b5/event_detector_1m.joblib)
- **Directional Classifiers:**
  * 6h, 24h, 7d: `HistGradientBoostingClassifier` (`models/phase_b/`)
  * 15d: [models/phase_b5/moe_15d.joblib](file:///c:/Users/rithv/OneDrive/Documents/Desktop/JalDrishti/models/phase_b5/moe_15d.joblib)
  * 30d: [models/phase_b5/joint_multitask_30d.joblib](file:///c:/Users/rithv/OneDrive/Documents/Desktop/JalDrishti/models/phase_b5/joint_multitask_30d.joblib)
  * 60d, 90d: `B5_Hierarchical_Tuned_Soft` (`models/phase_b5/`)
  * 1m: `CatBoostClassifier` (`models/phase_b/`)
