import pandas as pd
df = pd.read_csv('reports/phase4d/algorithm_comparison.csv')
cols = ['network', 'lead', 'split', 'algorithm', 'mae', 'rmse', 'r2_level', 'r2_delta', 'bias', 'pct_within_1_0m', 'direction_accuracy_pct', 'gain_vs_persistence_pct']
print(df[cols].to_string())
