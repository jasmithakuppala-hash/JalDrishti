import os
import re

secret_patterns = [
    ("Generic Secret/Key", re.compile(r'(?i)(api[_-]?key|secret|token|password|auth[_-]?key)\s*[:=]\s*["\']([a-zA-Z0-9_\-\.]{16,})["\']')),
    ("GitHub Token", re.compile(r'ghp_[a-zA-Z0-9]{36}')),
    ("GitHub Fine-Grained", re.compile(r'github_pat_[a-zA-Z0-9]{82}')),
    ("Google API Key", re.compile(r'AIza[0-9A-Za-z-_]{35}')),
    ("Private Key", re.compile(r'-----BEGIN [A-Z]+ PRIVATE KEY-----')),
    ("AWS Key", re.compile(r'(?i)AKIA[0-9A-Z]{16}')),
]

ignored_dirs = {'.git', 'node_modules', '.venv', 'backups', '.runtime'}
found = 0

print("=== Starting Secret Scanner ===")
for root, dirs, files in os.walk('.'):
    # prune ignored dirs
    dirs[:] = [d for d in dirs if d not in ignored_dirs and not d.startswith('codex_evaluation')]
    for f in files:
        if f.endswith(('.py', '.json', '.env', '.env.example', '.ts', '.tsx', '.md', '.txt', '.yml', '.yaml', '.toml')):
            p = os.path.join(root, f)
            try:
                with open(p, 'r', encoding='utf-8', errors='ignore') as fp:
                    for line_no, line in enumerate(fp, 1):
                        for name, pat in secret_patterns:
                            m = pat.search(line)
                            if m:
                                matched_text = m.group(0)
                                lower = matched_text.lower()
                                if any(x in lower for x in ['dummy', 'your_', 'sample', 'placeholder', 'example', 'test', 'secret_key_here', 'token_here', 'secret_name', 'session_secret', 'schema', 'description']):
                                    continue
                                print(f"[{name}] {p}:{line_no} -> {matched_text[:40]}...")
                                found += 1
            except Exception as e:
                pass

print(f"=== Scan Complete. Found {found} flagged items ===")
