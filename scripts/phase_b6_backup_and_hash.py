import os
import hashlib
import json
import shutil

dirs_to_hash = ['models/phase_b', 'models/phase_b4', 'models/phase_b5', 'models/phase4d']
checksums = {}
for d in dirs_to_hash:
    if os.path.exists(d):
        for root, _, files in os.walk(d):
            for f in sorted(files):
                p = os.path.join(root, f)
                h = hashlib.sha256()
                with open(p, 'rb') as fp:
                    while True:
                        chunk = fp.read(65536)
                        if not chunk:
                            break
                        h.update(chunk)
                rel = os.path.relpath(p, '.').replace('\\', '/')
                checksums[rel] = h.hexdigest()

os.makedirs('reports/phase_b6', exist_ok=True)
with open('reports/phase_b6/pre_b6_model_checksums.json', 'w') as out:
    json.dump(checksums, out, indent=2)

print(f"Hashed {len(checksums)} model artifacts successfully into reports/phase_b6/pre_b6_model_checksums.json")

# Backup critical files
backup_dir = 'backups/phase_b5_pre_b6'
os.makedirs(backup_dir, exist_ok=True)
files_to_backup = [
    'services/ml_engine.py',
    'services/gis.py',
    'main.py',
    'FRONTEND/datanyx/src/components/VirtualMonitoringAndGIS.tsx',
    'FRONTEND/datanyx/src/components/ForecastAndWarnings.tsx',
    'FRONTEND/datanyx/src/services/api.ts'
]
for f in files_to_backup:
    if os.path.exists(f):
        dst = os.path.join(backup_dir, os.path.basename(f))
        shutil.copy2(f, dst)
        print(f"Backed up {f} -> {dst}")
