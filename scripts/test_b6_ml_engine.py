import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from services.ml_engine import UnifiedMLEngine

engine = UnifiedMLEngine()

# Test 24h on Indira Park (telemetry)
r24 = engine.predict('telemetry-7548d3298c31a298', horizon='24h')
print('=== 24h Indira Park ===')
print(f"  Current: {r24['current_value']} m")
print(f"  Delta:   {r24['predicted_delta_m']} m")
print(f"  Level:   {r24['predicted_level_m']} m")
print(f"  Algo:    {r24['model_metadata']['numerical_algorithm']}")
print(f"  HW90:    {r24['uncertainty']['hw_90']} m (Coverage: {r24['uncertainty']['coverage_90_pct']}%)")
print(f"  Rule:    {r24['xai_explanation']['forecasting_rule']}")

# Test 6h
r6 = engine.predict('telemetry-7548d3298c31a298', horizon='6h')
print('\n=== 6h Indira Park ===')
print(f"  Delta:   {r6['predicted_delta_m']} m")
print(f"  Level:   {r6['predicted_level_m']} m")
print(f"  Algo:    {r6['model_metadata']['numerical_algorithm']}")

# Test 60d (should be Persistence)
r60 = engine.predict('telemetry-7548d3298c31a298', horizon='60d')
print('\n=== 60d Indira Park ===')
print(f"  Delta:   {r60['predicted_delta_m']} m")
print(f"  Algo:    {r60['model_metadata']['numerical_algorithm']}")

# Test 1m on Langer House (manual)
rman = engine.predict('manual-86d7bb0cc1950f02', horizon='1m')
print('\n=== 1m Langer House (manual) ===')
print(f"  Current: {rman['current_value']} m bgl")
print(f"  Delta:   {rman['predicted_delta_m']} m")
print(f"  Level:   {rman['predicted_level_m']} m bgl")
print(f"  Algo:    {rman['model_metadata']['numerical_algorithm']}")
print(f"  HW90:    {rman['uncertainty']['hw_90']} m")

# Test blind spot
rblind = engine.predict('unmonitored-tellapur-fringe', horizon='24h')
print('\n=== Blind Spot ===')
print(f"  Status:  {rblind['advisory']['status']}")
print(f"  Level:   {rblind['predicted_level_m']}")
