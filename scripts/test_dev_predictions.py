import sys
from pathlib import Path
ROOT = Path('.').resolve()
sys.path.insert(0, str(ROOT))
from services.ml_engine import UnifiedMLEngine

engine = UnifiedMLEngine(ROOT)
st = 'telemetry-51c22428bbb7a931'
print(f"Testing Station: {st} (Role: development)")
for h in ['6h', '24h', '7d', '15d', '30d', '60d', '90d']:
    res = engine.predict(st, horizon=h)
    d = res['predicted_delta_m']
    lvl = res['predicted_level_m']
    algo = res['model_metadata']['numerical_algorithm']
    hw90 = res['uncertainty']['hw_90']
    print(f"[{h:4s}] Delta: {d:+.3f}m | Level: {lvl:+.3f}m | HW90: ±{hw90:.3f}m | Algo: {algo}")

st_man = 'manual-e1a884f2608747b9'
print(f"\nTesting Station: {st_man} (Role: development, Network: manual)")
res_man = engine.predict(st_man, horizon='1m')
d_man = res_man['predicted_delta_m']
lvl_man = res_man['predicted_level_m']
algo_man = res_man['model_metadata']['numerical_algorithm']
hw90_man = res_man['uncertainty']['hw_90']
print(f"[1m  ] Delta: {d_man:+.3f}m | Level: {lvl_man:+.3f}m | HW90: ±{hw90_man:.3f}m | Algo: {algo_man}")
