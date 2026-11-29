import os

for root, dirs, files in os.walk('scripts'):
    for f in sorted(files):
        if any(w in f.lower() for w in ['train', 'eval', 'model', 'b4', 'b5', 'phase_b']):
            print(os.path.join(root, f).replace('\\', '/'))
