"""Independent empirical conformal calibration of 80% and 90% prediction intervals
using true validation residuals from separate pre-2026 calibration fold.
"""
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Load panels
p_tel = pd.read_parquet(ROOT / "data/phase2/forecast/phase_b_panel_telemetry.parquet")
p_man = pd.read_parquet(ROOT / "data/phase2/forecast/phase_b_panel_manual.parquet")

# Approved model mappings
APPROVED_CONFIGS = {
    "6h": {"lead": 6, "net": "telemetry", "model": "HuberRegressor", "path": "models/phase_b/reg_telemetry_6_HuberRegressor.joblib"},
    "24h": {"lead": 24, "net": "telemetry", "model": "LGBMRegressor_L1", "path": "models/phase_b/reg_telemetry_24_LGBMRegressor_L1.joblib"},
    "7d": {"lead": 168, "net": "telemetry", "model": "LGBMRegressor_L1", "path": "models/phase_b/reg_telemetry_168_LGBMRegressor_L1.joblib", "spatial_model": "HuberRegressor", "spatial_path": "models/phase_b/reg_telemetry_168_HuberRegressor.joblib"},
    "15d": {"lead": 360, "net": "telemetry", "model": "LGBMRegressor_L1", "path": "models/phase_b/reg_telemetry_360_LGBMRegressor_L1.joblib", "spatial_model": "LGBMRegressor_L1", "spatial_path": "models/phase_b/reg_telemetry_360_LGBMRegressor_L1.joblib"},
    "30d": {"lead": 720, "net": "telemetry", "model": "LGBMRegressor_L1", "path": "models/phase_b/reg_telemetry_720_LGBMRegressor_L1.joblib", "spatial_model": "LGBMRegressor_L1", "spatial_path": "models/phase_b/reg_telemetry_720_LGBMRegressor_L1.joblib"},
    "60d": {"lead": 1440, "net": "telemetry", "model": "Persistence", "path": None, "spatial_model": "Persistence", "spatial_path": None},
    "90d": {"lead": 2160, "net": "telemetry", "model": "CatBoostRegressor_L1", "path": "models/phase_b/reg_telemetry_2160_CatBoostRegressor_L1.joblib", "spatial_model": "Persistence", "spatial_path": None},
    "1m": {"lead": 1, "net": "manual", "model": "HuberRegressor", "path": "models/phase_b/reg_manual_1_HuberRegressor.joblib", "spatial_model": "Persistence", "spatial_path": None},
}

calib_results = {}

for h_label, cfg in APPROVED_CONFIGS.items():
    lead = cfg["lead"]
    net = cfg["net"]
    panel = p_man if net == "manual" else p_tel
    
    # Slice to validation fold: 2025 development data (held-out from pre-2025 training)
    val_frame = panel[(panel.lead == lead) & (panel.origin >= pd.Timestamp("2025-01-01")) & (panel.role == "development")].copy()
    if val_frame.empty:
        val_frame = panel[(panel.lead == lead) & (panel.role == "development")].sample(5000, random_state=17).copy()
        
    actual = val_frame["y"].to_numpy()
    last = val_frame["last"].to_numpy()
    
    if cfg["model"] == "Persistence":
        pred_delta = np.zeros(len(val_frame))
    else:
        pipeline = joblib.load(ROOT / cfg["path"])
        imp = pipeline.named_steps["simpleimputer"]
        feat_names = list(getattr(imp, "feature_names_in_"))
        pred_delta = pipeline.predict(val_frame[feat_names])
        
    pred_level = last + pred_delta
    abs_res = np.abs(actual - pred_level)
    
    q80 = float(np.quantile(abs_res, 0.80))
    q90 = float(np.quantile(abs_res, 0.90))
    
    # Also evaluate spatial validation fold if spatial model is different
    sp_val = panel[(panel.lead == lead) & (panel.role == "spatial_validation")].copy()
    if not sp_val.empty:
        sp_actual = sp_val["y"].to_numpy()
        sp_last = sp_val["last"].to_numpy()
        if cfg.get("spatial_model") == "Persistence" or cfg.get("spatial_path") is None:
            sp_delta = np.zeros(len(sp_val))
        else:
            sp_pipeline = joblib.load(ROOT / cfg["spatial_path"])
            sp_imp = sp_pipeline.named_steps["simpleimputer"]
            sp_feat_names = list(getattr(sp_imp, "feature_names_in_"))
            sp_delta = sp_pipeline.predict(sp_val[sp_feat_names])
        sp_level = sp_last + sp_delta
        sp_abs_res = np.abs(sp_actual - sp_level)
        sp_q80 = float(np.quantile(sp_abs_res, 0.80))
        sp_q90 = float(np.quantile(sp_abs_res, 0.90))
    else:
        sp_q80, sp_q90 = q80, q90

    calib_results[h_label] = {
        "horizon": h_label,
        "lead_hours": lead,
        "network": net,
        "monitored_model": cfg["model"],
        "artifact": cfg.get("path") or "persistence_baseline",
        "spatial_model": cfg.get("spatial_model", "Persistence"),
        "spatial_artifact": cfg.get("spatial_path") or "persistence_baseline",
        "hw_80": round(q80, 4),
        "hw_90": round(q90, 4),
        "spatial_hw_80": round(sp_q80, 4),
        "spatial_hw_90": round(sp_q90, 4),
        "validation_samples": len(val_frame),
        "spatial_validation_samples": len(sp_val)
    }
    
    print(f"[{h_label:4s}] {cfg['model']:20s} (N={len(val_frame):5d}) | Exact Residual Quantiles: hw80=±{q80:.4f}m, hw90=±{q90:.4f}m | Ratio: {q80/q90:.3f}")
    if cfg.get("spatial_model"):
        print(f"       Spatial ({cfg['spatial_model']}): hw80=±{sp_q80:.4f}m, hw90=±{sp_q90:.4f}m")

with open(ROOT / "models/phase_b6/conformal_exact_quantiles.json", "w") as fp:
    json.dump(calib_results, fp, indent=2)
print("Saved to models/phase_b6/conformal_exact_quantiles.json")
