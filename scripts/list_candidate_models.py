import os
import glob

print("--- Listing models across directories ---")
for d in ['models/phase_b', 'models/phase_b4', 'models/phase4d', 'models/phase_b5']:
    if os.path.exists(d):
        files = os.listdir(d)
        reg_files = [f for f in files if 'clf' not in f and not f.endswith('.json')]
        print(f"\nDirectory: {d} (Total files: {len(files)}, Non-clf/models: {len(reg_files)})")
        for f in sorted(reg_files)[:25]:
            print(f"  {f}")
        if len(reg_files) > 25:
            print(f"  ... and {len(reg_files) - 25} more")
