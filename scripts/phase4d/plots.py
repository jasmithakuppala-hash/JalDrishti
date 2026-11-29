"""Phase 4D Publication-Grade Plot Generator.
Generates 8 diagnostic and comparative visualizations for ML_IMPROVEMENT_REPORT.md.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports/phase4d"
PLOTS = REPORTS / "plots"
PLOTS.mkdir(exist_ok=True, parents=True)

# Set high-quality styling
plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
})


def generate_plots():
    df_test = pd.read_csv(REPORTS / "algorithm_comparison.csv")
    df_ab = pd.read_csv(REPORTS / "feature_ablation.csv")
    df_unc = pd.read_csv(REPORTS / "uncertainty_evaluation.csv")
    df_raw = pd.read_parquet(REPORTS / "residual_analysis.parquet")

    # -------------------------------------------------------------
    # Plot 1: Model Comparison Across Horizons (Temporal & Spatial Test)
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    leads = [6, 24, 168, 360, 720, 1440, 2160]
    lead_labels = ["6h", "24h", "7d", "15d", "30d", "60d", "90d"]

    for ax_idx, (split_name, title_suffix) in enumerate([("test", "Temporal Test (Development Stations)"), ("spatial_test", "Spatial Test (Held-Out Stations)")]):
        ax = axes[ax_idx]
        sub = df_test[(df_test.network == "telemetry") & (df_test.split == split_name)]
        x = np.arange(len(leads))
        w = 0.2

        for i, (algo, col, label) in enumerate([
            ("persistence", "#2980b9", "Persistence Baseline"),
            ("CatBoost", "#27ae60", "CatBoost (Delta)"),
            ("LGBM", "#e67e22", "LightGBM (Delta)"),
            ("ridge", "#8e44ad", "Ridge Regression (Delta)"),
        ]):
            vals = []
            for l in leads:
                row = sub[(sub.lead == l) & (sub.algorithm == algo)]
                vals.append(row.iloc[0].mae if not row.empty else np.nan)
            ax.bar(x + (i - 1.5) * w, vals, w, label=label, color=col, alpha=0.9)

        ax.set_xticks(x)
        ax.set_xticklabels(lead_labels)
        ax.set_xlabel("Forecast Horizon")
        ax.set_title(f"Telemetry MAE: {title_suffix}")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        if ax_idx == 0:
            ax.set_ylabel("Mean Absolute Error (m)")
            ax.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(PLOTS / "model_comparison_horizons_delta.png", dpi=200)
    plt.close()
    print("Saved model_comparison_horizons_delta.png")

    # -------------------------------------------------------------
    # Plot 2: Feature Ablation Comparison
    # -------------------------------------------------------------
    plt.figure(figsize=(10, 5))
    ab_grouped = df_ab.groupby(["feature_set", "algorithm"])["gain_vs_persistence_pct"].mean().unstack()
    feature_order = ["full_delta_model", "no_weather", "no_autoregressive", "no_station_norm", "no_seasonal"]
    labels_clean = [
        "Full Delta Model (All Features)",
        "Ablation 1: No Weather & API",
        "Ablation 2: No Autoregressive Deltas",
        "Ablation 3: No Station-Normalized Levels",
        "Ablation 4: No Seasonal Calendar",
    ]
    ab_grouped = ab_grouped.reindex(feature_order)

    x = np.arange(len(feature_order))
    w = 0.25
    plt.bar(x - w, ab_grouped["CatBoost"], w, label="CatBoost", color="#27ae60", alpha=0.9)
    plt.bar(x, ab_grouped["LGBM"], w, label="LightGBM", color="#e67e22", alpha=0.9)
    plt.bar(x + w, ab_grouped["ridge"], w, label="Ridge Regression", color="#8e44ad", alpha=0.9)

    plt.axhline(0, color="black", linestyle="--", linewidth=1.0)
    plt.xticks(x, labels_clean, rotation=20, ha="right")
    plt.ylabel("Validation Gain over Persistence (%)")
    plt.title("Feature Ablation Analysis: Long Horizons (30d, 60d, 90d Average)")
    plt.legend(loc="upper right")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(PLOTS / "feature_ablation_comparison.png", dpi=200)
    plt.close()
    print("Saved feature_ablation_comparison.png")

    # -------------------------------------------------------------
    # Plot 3: Before vs After Delta Formulation Comparison
    # -------------------------------------------------------------
    plt.figure(figsize=(10, 5))
    # Comparison on 90-day (2160h) and 60-day (1440h)
    models_compare = ["60d HGB / CatBoost", "90d CatBoost", "1-Mo Manual"]
    phase4_abs_temp = [3.1359, 4.6137, 5.4665]  # Phase 4 absolute models
    phase4d_delta_temp = [3.1577, 4.1293, 3.6891]  # Phase 4D delta CatBoost
    phase4_abs_spat = [7.1665, 9.5478, 3.7050]
    phase4d_delta_spat = [6.4116, 8.8193, 1.2801]
    persist_temp = [2.8476, 3.6831, 4.2140]

    x = np.arange(len(models_compare))
    w = 0.18
    plt.bar(x - 2 * w, persist_temp, w, label="Persistence Baseline", color="#34495e", alpha=0.9)
    plt.bar(x - w, phase4_abs_temp, w, label="Phase 4 Absolute Models (Temporal)", color="#e74c3c", alpha=0.9)
    plt.bar(x, phase4d_delta_temp, w, label="Phase 4D Delta CatBoost (Temporal)", color="#2ecc71", alpha=0.9)
    plt.bar(x + w, phase4_abs_spat, w, label="Phase 4 Absolute Models (Spatial)", color="#c0392b", alpha=0.9)
    plt.bar(x + 2 * w, phase4d_delta_spat, w, label="Phase 4D Delta CatBoost (Spatial)", color="#27ae60", alpha=0.9)

    plt.xticks(x, models_compare)
    plt.ylabel("Mean Absolute Error (m)")
    plt.title("Performance Comparison: Phase 4 Absolute vs. Phase 4D Delta Models")
    plt.legend(loc="upper left")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(PLOTS / "before_vs_after_delta_formulation.png", dpi=200)
    plt.close()
    print("Saved before_vs_after_delta_formulation.png")

    # -------------------------------------------------------------
    # Plot 4: Actual vs Predicted Delta Scatter Plot
    # -------------------------------------------------------------
    plt.figure(figsize=(10, 5))
    raw_90d = df_raw[(df_raw.lead == 2160) & (df_raw.algorithm == "CatBoost")].dropna(subset=["delta_actual", "delta_pred"])

    plt.scatter(raw_90d["delta_actual"], raw_90d["delta_pred"], color="#27ae60", alpha=0.4, s=25, label="CatBoost Delta Predictions")
    lims = [-15, 10]
    plt.plot(lims, lims, color="#e74c3c", linestyle="--", linewidth=1.5, label="Ideal 1:1 Identity Line")
    plt.axhline(0, color="gray", linestyle=":", alpha=0.6)
    plt.axvline(0, color="gray", linestyle=":", alpha=0.6)
    plt.xlabel("Actual Water Level Delta $\\Delta y = y_{t+90d} - y_t$ (m)")
    plt.ylabel("Predicted Water Level Delta $\\widehat{\\Delta y}$ (m)")
    plt.title("CatBoost Actual vs. Predicted Hydrological Delta (90-Day Horizon, 2026 Test Set)")
    plt.legend(loc="upper left")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(PLOTS / "actual_vs_predicted_scatter_delta.png", dpi=200)
    plt.close()
    print("Saved actual_vs_predicted_scatter_delta.png")

    # -------------------------------------------------------------
    # Plot 5: Residual and Bias Distributions (Phase 4 vs Phase 4D)
    # -------------------------------------------------------------
    plt.figure(figsize=(10, 5))
    res_cb = raw_90d["error"].to_numpy()
    res_pers = (raw_90d["actual"] - raw_90d["last"]).to_numpy()

    plt.hist(res_cb, bins=40, density=True, alpha=0.6, color="#27ae60", label=f"CatBoost Delta (Mean Bias: {res_cb.mean():.2f}m, Std: {res_cb.std():.2f}m)")
    plt.hist(res_pers, bins=40, density=True, alpha=0.5, color="#2980b9", label=f"Persistence (Mean Bias: {res_pers.mean():.2f}m, Std: {res_pers.std():.2f}m)")
    plt.axvline(0, color="black", linestyle="--", linewidth=1.2)
    plt.xlabel("Residual Error (Actual - Predicted Level in meters)")
    plt.ylabel("Probability Density")
    plt.title("Residual Distribution & Bias Elimination: 90-Day Horizon (2026 Test Set)")
    plt.legend(loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(PLOTS / "residual_bias_distributions_delta.png", dpi=200)
    plt.close()
    print("Saved residual_bias_distributions_delta.png")

    # -------------------------------------------------------------
    # Plot 6: Uncertainty Calibration & Empirical Coverage
    # -------------------------------------------------------------
    plt.figure(figsize=(10, 5))
    leads_cov = [6, 24, 168, 360, 720, 1440, 2160]
    lead_lbls = ["6h", "24h", "7d", "15d", "30d", "60d", "90d"]

    cb_cov90 = []
    pers_cov90 = []
    for l in leads_cov:
        c_cb = df_unc[(df_unc.lead == l) & (df_unc.split == "test") & (df_unc.algorithm == "CatBoost") & (df_unc.nominal_level == 0.9)]
        cb_cov90.append(c_cb.iloc[0].empirical_coverage if not c_cb.empty else np.nan)
        c_p = df_unc[(df_unc.lead == l) & (df_unc.split == "test") & (df_unc.algorithm == "persistence") & (df_unc.nominal_level == 0.9)]
        pers_cov90.append(c_p.iloc[0].empirical_coverage if not c_p.empty else np.nan)

    x = np.arange(len(leads_cov))
    plt.plot(x, pers_cov90, marker="o", linewidth=2.2, color="#2980b9", label="Persistence 90% Conformal Interval")
    plt.plot(x, cb_cov90, marker="s", linewidth=2.2, color="#27ae60", label="CatBoost (Delta) 90% Conformal Interval")
    plt.axhline(0.90, color="#e74c3c", linestyle="--", linewidth=1.5, label="Nominal 90% Target Coverage")
    plt.axhline(0.80, color="gray", linestyle=":", label="80% Acceptable Tolerance Boundary")

    plt.xticks(x, lead_lbls)
    plt.xlabel("Forecast Horizon")
    plt.ylabel("Empirical Test Coverage Rate")
    plt.ylim(0.65, 1.0)
    plt.title("Prediction Interval Reliability: Nominal 90% vs. Empirical Test Coverage")
    plt.legend(loc="lower left")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(PLOTS / "uncertainty_calibration_delta.png", dpi=200)
    plt.close()
    print("Saved uncertainty_calibration_delta.png")

    # -------------------------------------------------------------
    # Plot 7: Macro-Averaged vs Micro-Averaged Station MAE
    # -------------------------------------------------------------
    plt.figure(figsize=(10, 5))
    df_st = pd.read_csv(REPORTS / "station_error_analysis.csv")
    sub_st = df_st[(df_st.network == "telemetry") & (df_st.split == "test") & (df_st.algorithm.isin(["persistence", "CatBoost"]))]

    macro_pers = []
    micro_pers = []
    macro_cb = []
    micro_cb = []

    for l in leads:
        st_p = sub_st[(sub_st.lead == l) & (sub_st.algorithm == "persistence")]
        macro_pers.append(st_p.mae.mean())
        row_p = df_test[(df_test.lead == l) & (df_test.split == "test") & (df_test.algorithm == "persistence")]
        micro_pers.append(row_p.iloc[0].mae if not row_p.empty else np.nan)

        st_c = sub_st[(sub_st.lead == l) & (sub_st.algorithm == "CatBoost")]
        macro_cb.append(st_c.mae.mean())
        row_c = df_test[(df_test.lead == l) & (df_test.split == "test") & (df_test.algorithm == "CatBoost")]
        micro_cb.append(row_c.iloc[0].mae if not row_c.empty else np.nan)

    x = np.arange(len(leads))
    w = 0.2
    plt.bar(x - 1.5 * w, micro_pers, w, label="Persistence Micro (Pooled) MAE", color="#3498db", alpha=0.8)
    plt.bar(x - 0.5 * w, macro_pers, w, label="Persistence Macro (Station Avg) MAE", color="#2980b9", alpha=0.9)
    plt.bar(x + 0.5 * w, micro_cb, w, label="CatBoost Micro (Pooled) MAE", color="#2ecc71", alpha=0.8)
    plt.bar(x + 1.5 * w, macro_cb, w, label="CatBoost Macro (Station Avg) MAE", color="#27ae60", alpha=0.9)

    plt.xticks(x, lead_labels)
    plt.xlabel("Forecast Horizon")
    plt.ylabel("Mean Absolute Error (m)")
    plt.title("Evaluation Robustness: Micro-Averaged (Pooled) vs. Macro-Averaged (Station-Balanced) MAE")
    plt.legend(loc="upper left")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(PLOTS / "station_macro_vs_micro_error.png", dpi=200)
    plt.close()
    print("Saved station_macro_vs_micro_error.png")

    # -------------------------------------------------------------
    # Plot 8: Time-Series Drawdown Trajectory at Representative Station
    # -------------------------------------------------------------
    plt.figure(figsize=(11, 5))
    # Pick a station with good 90-day coverage
    st_sample = raw_90d["station"].value_counts().index[0]
    sub_ts = raw_90d[raw_90d.station == st_sample].sort_values("target_date")

    plt.plot(pd.to_datetime(sub_ts["target_date"]), sub_ts["actual"], marker="o", color="#2c3e50", linewidth=2.0, label="Observed Groundwater Level")
    plt.plot(pd.to_datetime(sub_ts["target_date"]), sub_ts["last"], marker="x", linestyle=":", color="#3498db", linewidth=1.5, label="Persistence Forecast ($y_t$)")
    plt.plot(pd.to_datetime(sub_ts["target_date"]), sub_ts["pred"], marker="s", linestyle="--", color="#27ae60", linewidth=1.8, label="CatBoost Delta Forecast ($y_t + \\widehat{\\Delta y}$)")

    plt.xlabel("Target Arrival Date (2026)")
    plt.ylabel("Sensor Level (m)")
    plt.title(f"2026 Pre-Monsoon Drawdown Trajectory: Station {st_sample} (90-Day Lead)")
    plt.legend(loc="lower left")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(PLOTS / "timeseries_drawdown_trajectories_delta.png", dpi=200)
    plt.close()
    print("Saved timeseries_drawdown_trajectories_delta.png")

    print("All 8 plots successfully generated in reports/phase4d/plots/")


if __name__ == "__main__":
    generate_plots()
