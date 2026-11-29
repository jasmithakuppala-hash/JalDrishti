import pandas as pd
df_dir = pd.read_csv('reports/phase4e/direction_of_change_evaluation.csv')
print("=== Direction of Change Evaluation Summary (Theta = 0.10m) ===")
sub10 = df_dir[df_dir.threshold_m == 0.10]
cols_show = ['network', 'lead', 'algorithm', 'pct_actual_falling', 'pct_actual_stable', 'pct_actual_rising', 'majority_class_baseline_pct', 'overall_accuracy_pct', 'balanced_accuracy_pct', 'recall_falling_pct', 'recall_stable_pct', 'recall_rising_pct']
print(sub10[cols_show].to_string())

print("\n=== Confusion Matrices for CatBoost vs Persistence at 24h, 90d, and Manual 1m (Theta = 0.10m) ===")
for lead_target in [(24, 'telemetry'), (2160, 'telemetry'), (1, 'manual')]:
    l, n = lead_target
    sub = sub10[(sub10.lead == l) & (sub10.network == n)]
    for _, r in sub.iterrows():
        print(f"\n{r['network']} lead {r['lead']} - {r['algorithm']}:")
        print(f"  Actual Classes: Falling={r['pct_actual_falling']}%, Stable={r['pct_actual_stable']}%, Rising={r['pct_actual_rising']}%")
        print(f"  Majority Baseline: {r['majority_class_baseline_pct']}%, Overall Acc: {r['overall_accuracy_pct']}%, Balanced Acc: {r['balanced_accuracy_pct']}%")
        print(f"  Confusion Matrix [Rows=True(Fall,Stab,Rise), Cols=Pred(Fall,Stab,Rise)]:")
        print(f"    Fall : [ {r['cm_fall_as_fall']:>6}, {r['cm_fall_as_stable']:>6}, {r['cm_fall_as_rise']:>6} ] (Recall: {r['recall_falling_pct']}%)")
        print(f"    Stab : [ {r['cm_stable_as_fall']:>6}, {r['cm_stable_as_stable']:>6}, {r['cm_stable_as_rise']:>6} ] (Recall: {r['recall_stable_pct']}%)")
        print(f"    Rise : [ {r['cm_rise_as_fall']:>6}, {r['cm_rise_as_stable']:>6}, {r['cm_rise_as_rise']:>6} ] (Recall: {r['recall_rising_pct']}%)")
