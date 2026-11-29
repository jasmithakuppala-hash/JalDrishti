import json
import pandas as pd

with open('models/phase4d/candidate_config.json') as f:
    cfg = json.load(f)

print('=== Candidate Selections Across Horizons ===')
for k, v in cfg['selections'].items():
    print(f"\nHorizon {k}:")
    print(f"  Selected Model: {v['selected_model']}")
    print(f"  Rationale: {v['decision_rationale']}")
    print(f"  Persistence MAE - Temporal: {v['persistence_temp_mae']}m, Spatial: {v['persistence_spat_mae']}m")
    for ch in v['challengers']:
        tg = f"{ch['temporal_gain_pct']:>6.2f}%" if ch['temporal_gain_pct'] is not None else "   N/A"
        sg = f"{ch['spatial_gain_pct']:>6.2f}%" if ch['spatial_gain_pct'] is not None else "   N/A"
        print(f"    {ch['algorithm']:<12}: Temp Gain: {tg}, Spat Gain: {sg}, RMSE safe: {str(ch['rmse_not_worse']):<5}, Cov OK: {str(ch['uncertainty_calibrated']):<5} -> {ch['decision']}")

print('\n=== Feature Ablation Summary (Averaged across 30d, 60d, 90d) ===')
df_ab = pd.read_csv('reports/phase4d/feature_ablation.csv')
print(df_ab.groupby(['algorithm', 'feature_set'])[['mae', 'rmse', 'r2_delta', 'gain_vs_persistence_pct']].mean().round(4))

print('\n=== Test Algorithm Comparison Table ===')
df_test = pd.read_csv('reports/phase4d/algorithm_comparison.csv')
pivot_mae = df_test.pivot_table(index=['network', 'lead', 'split'], columns='algorithm', values='mae').round(4)
print("\n--- MAE by Algorithm ---")
print(pivot_mae)

pivot_gain = df_test.pivot_table(index=['network', 'lead', 'split'], columns='algorithm', values='gain_vs_persistence_pct').round(2)
print("\n--- Gain vs Persistence (%) ---")
print(pivot_gain)
