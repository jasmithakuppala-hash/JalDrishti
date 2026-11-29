# Extract and consolidate complete horizon-wise metrics for Phase B5
import sys, os, time, json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy import stats
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)

ROOT = Path('.').resolve()
sys.path.insert(0, str(ROOT))
from services.forecast import ForecastEngine
from scripts.phase_b5.features_b5 import ALL_PHASE_B5_FEATURES
from scripts.phase_b5.train_and_evaluate_b5 import extract_test_features_b5, compute_enriched_weather_b5

REPORTS_DIR = ROOT / 'reports/phase_b5'
MODELS_DIR = ROOT / 'models/phase_b5'
DATA_DIR = ROOT / 'data/phase2/forecast'

print('=== COMPUTING CONSOLIDATED METRICS FOR ALL 8 HORIZONS ===')
t0 = time.time()

engine = ForecastEngine(ROOT)
with open(REPORTS_DIR / 'station_relationship_graph.json') as f:
    spatio_graph = json.load(f)
with open(ROOT / 'reports/phase_b4/station_profiles.json') as f:
    station_profiles = json.load(f)

raw_wx = pd.read_parquet(ROOT / 'data/phase2/clean/hyderabad_point_daily.parquet')
wx_feats = compute_enriched_weather_b5(raw_wx)

# Thresholds per horizon
THRESHOLDS = {
    6: 0.05, 24: 0.10, 168: 0.25, 360: 0.50, 720: 0.75, 1440: 1.00, 2160: 1.50, '1m': 0.50
}
LEAD_LABELS = {
    6: '6h', 24: '24h', 168: '7d', 360: '15d', 720: '30d', 1440: '60d', 2160: '90d', '1m': '1m'
}

features = ALL_PHASE_B5_FEATURES

# Load existing regression metrics to combine
df_existing_reg = pd.read_csv(REPORTS_DIR / 'regression_metrics.csv')

event_metrics_list = []
numerical_metrics_list = []

for lead, lead_lbl in LEAD_LABELS.items():
    net = 'manual' if lead == '1m' else 'telemetry'
    lead_val = 1 if lead == '1m' else lead
    th = THRESHOLDS[lead]
    
    # Load event detector model
    ev_clf_path = MODELS_DIR / f'event_detector_{lead_lbl}.joblib'
    ev_clf = joblib.load(ev_clf_path) if ev_clf_path.exists() else None
    
    for split, role in [('test', 'development'), ('spatial_test', 'spatial_test')]:
        if net == 'manual' or lead_val in (6, 24):
            ex_path = DATA_DIR / f'{net}/{split}/examples.parquet'
            if not ex_path.exists():
                continue
            v_ex = pd.read_parquet(ex_path, filters=[('horizon', '=', lead_val)])
            sites = list(v_ex.groupby('station_key'))
        else:
            groups = []
            for key in engine.stations.query(f"network=='{net}' and station_role=='{role}'").index:
                h = engine.history(key)
                origin = h.index - pd.Timedelta(hours=lead_val)
                ok = (origin >= pd.Timestamp('2026-01-01')) & (origin.weekday == 0) & (origin.hour == 0)
                if ok.any():
                    groups.append((key, pd.DataFrame(dict(forecast_origin=origin[ok], target_value=h.to_numpy()[ok]))))
            sites = groups
        
        if not sites:
            continue
            
        test_df = extract_test_features_b5(sites, engine, net, lead_val, station_profiles, spatio_graph, wx_feats)
        if len(test_df) == 0:
            continue
            
        actual_deltas = test_df['delta_actual'].to_numpy()
        actual_targets = test_df['actual_target'].to_numpy()
        last_y = test_df['last'].to_numpy()
        
        y_true = np.where(actual_deltas < -th, 0, np.where(actual_deltas > th, 2, 1))
        is_event_true = (y_true != 1).astype(int)
        X_eval = test_df[features]
        n_samples = len(y_true)
        total_events = int(np.sum(is_event_true))
        
        # 1. Event Detection Metrics
        if ev_clf is not None:
            p_event = ev_clf.predict_proba(X_eval)[:, 1]
            pred_event = (p_event >= 0.35).astype(int)
            
            ev_acc = round(float(accuracy_score(is_event_true, pred_event) * 100), 2)
            ev_prec = round(float(precision_score(is_event_true, pred_event, zero_division=0) * 100), 2)
            ev_rec = round(float(recall_score(is_event_true, pred_event, zero_division=0) * 100), 2)
            ev_f1 = round(float(f1_score(is_event_true, pred_event, zero_division=0) * 100), 2)
            pr_auc = round(float(average_precision_score(is_event_true, p_event) * 100), 2)
            try:
                roc_auc = round(float(roc_auc_score(is_event_true, p_event) * 100), 2)
            except Exception:
                roc_auc = np.nan
                
            cm_ev = confusion_matrix(is_event_true, pred_event, labels=[0, 1])
            tn, fp, fn, tp = cm_ev.ravel()
            fpr = round(float(fp / max(1, fp + tn) * 100), 2)
            missed_events = int(fn)
            
            event_metrics_list.append({
                'horizon': lead_lbl,
                'lead_hours': lead_val,
                'network': net,
                'split': split,
                'algorithm': 'B5_Dedicated_Event_Detector',
                'accuracy': ev_acc,
                'precision': ev_prec,
                'recall': ev_rec,
                'f1': ev_f1,
                'pr_auc': pr_auc,
                'roc_auc': roc_auc,
                'false_positive_rate': fpr,
                'missed_events': missed_events,
                'total_events': total_events,
                'sample_count': n_samples
            })
            
        # 2. Compute Level variance for Level R2 calculation
        var_level = float(np.var(actual_targets))
        
        # Pull existing regression records for this lead and split
        sub_reg = df_existing_reg[(df_existing_reg['lead_label'] == lead_lbl) & (df_existing_reg['split'] == split)]
        
        # Extract persistence MAE
        pers_row = sub_reg[sub_reg['model'] == 'Persistence']
        pers_mae = float(pers_row['mae_m'].iloc[0]) if len(pers_row) else float(np.mean(np.abs(actual_deltas)))
        
        for _, rrow in sub_reg.iterrows():
            m_name = rrow['model']
            m_mae = float(rrow['mae_m'])
            m_rmse = float(rrow['rmse_m'])
            m_mse = round(m_rmse ** 2, 4)
            m_r2_delta = float(rrow['r2_delta'])
            m_r2_level = round(float(1.0 - m_mse / (var_level + 1e-6)), 4)
            m_gain = float(rrow['gain_vs_pers_pct'])
            cov80 = float(rrow['coverage_80'])
            cov90 = float(rrow['coverage_90'])
            w90 = float(rrow['interval_width_90_m'])
            
            numerical_metrics_list.append({
                'horizon': lead_lbl,
                'lead_hours': lead_val,
                'network': net,
                'split': split,
                'algorithm': m_name,
                'mae': m_mae,
                'mse': m_mse,
                'rmse': m_rmse,
                'level_r2': m_r2_level,
                'delta_r2': m_r2_delta,
                'persistence_mae': pers_mae,
                'percentage_improvement': m_gain,
                'coverage_80': cov80,
                'coverage_90': cov90,
                'interval_width_90_m': w90,
                'sample_count': n_samples
            })

df_ev = pd.DataFrame(event_metrics_list)
df_ev.to_csv(REPORTS_DIR / 'event_detection_metrics_extended.csv', index=False)
print('Saved event_detection_metrics_extended.csv, shape:', df_ev.shape)

df_num = pd.DataFrame(numerical_metrics_list)
df_num.to_csv(REPORTS_DIR / 'numerical_forecasting_metrics_extended.csv', index=False)
print('Saved numerical_forecasting_metrics_extended.csv, shape:', df_num.shape)
print(f'Done in {time.time()-t0:.2f}s')

