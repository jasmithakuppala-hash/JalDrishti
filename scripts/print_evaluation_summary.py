import pandas as pd

df = pd.read_csv('reports/phase_b5/regression_metrics.csv')
for lead_label, grp in df.groupby('lead_label', sort=False):
    t_pers = grp[(grp['split'] == 'test') & (grp['model'] == 'Persistence')].iloc[0]
    t_models = grp[(grp['split'] == 'test') & (grp['model'] != 'Persistence')]
    sp_pers = grp[(grp['split'] == 'spatial_test') & (grp['model'] == 'Persistence')].iloc[0]
    sp_models = grp[(grp['split'] == 'spatial_test') & (grp['model'] != 'Persistence')]
    
    print(f"\n==================== HORIZON {lead_label} ====================")
    print(f"  [Monitored Test Split] (Persistence Baseline: MAE={t_pers.mae_m:.4f}m, RMSE={t_pers.rmse_m:.4f}m):")
    for _, r in t_models.iterrows():
        print(f"    {r['model']:22s}: MAE={r.mae_m:.4f}m, RMSE={r.rmse_m:.4f}m, Gain={r.gain_vs_pers_pct:+.2f}%, r2_delta={r.r2_delta:.4f}, cov90={r.coverage_90:.1f}%, width90={r.interval_width_90_m:.2f}m")
    print(f"  [Spatial Holdout Split] (Persistence Baseline: MAE={sp_pers.mae_m:.4f}m, RMSE={sp_pers.rmse_m:.4f}m):")
    for _, r in sp_models.iterrows():
        print(f"    {r['model']:22s}: MAE={r.mae_m:.4f}m, RMSE={r.rmse_m:.4f}m, Gain={r.gain_vs_pers_pct:+.2f}%, r2_delta={r.r2_delta:.4f}, cov90={r.coverage_90:.1f}%, width90={r.interval_width_90_m:.2f}m")
