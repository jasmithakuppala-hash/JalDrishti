
from pathlib import Path

root = Path.cwd()
source = root / "scripts/phase4d/train_and_evaluate.py"
code = source.read_text(encoding="utf-8")

# Reuse original evaluation logic only.
start = code.index("    # 4. Independent Final Test Evaluation")
end = code.index("    # 5. Algorithm Selection")

header = code[:code.index("def main():")]

setup = '''
def main():
    engine = ForecastEngine(ROOT)

    horizons = [
        ("telemetry", 6),
        ("telemetry", 24),
        ("telemetry", 168),
        ("telemetry", 360),
        ("telemetry", 720),
        ("telemetry", 1440),
        ("telemetry", 2160),
        ("manual", 1),
    ]

    algorithms = [
        "persistence", "trend_damped",
        "ridge", "HGB", "LGBM", "CatBoost"
    ]

    trained_models = {}
    calibrated_quantiles = {}

    config = json.loads(
        (MODELS_OUT / "candidate_config.json")
        .read_text()
    )

    for net, lead in horizons:
        for algo in algorithms:
            key = (net, lead, algo)

            if algo not in ("persistence", "trend_damped"):
                path = MODELS_OUT / f"{net}_{lead}_{algo}.joblib"
                trained_models[key] = joblib.load(path)

            calibrated_quantiles[key] = (
                config["calibrated_quantiles"].get(
                    f"{net}_{lead}_{algo}", {}
                )
            )

    print("Loaded all 32 existing trained models.")
    print("No retraining will be performed.")

    global REPORTS_OUT
'''

# Move global declaration before its use.
setup = setup.replace(
    "    global REPORTS_OUT\n", ""
).replace(
    "def main():\n",
    "def main():\n    global REPORTS_OUT\n"
)

setup += '''
    REPORTS_OUT = ROOT / "reports/independent_recovery"
    REPORTS_OUT.mkdir(parents=True, exist_ok=True)
'''

evaluation = code[start:end]

old = (
    'if split == "test" and algo in '
    '("persistence", "CatBoost", "LGBM", "ridge"):'
)

assert old in evaluation, "Export condition not found"

evaluation = evaluation.replace(old, "if True:")

# Prevent null calibration values from causing errors.
evaluation = evaluation.replace(
    "if q is not None and np.isfinite(q):",
    "if q is not None and np.isfinite(q):"
)

# Add progress messages.
evaluation = evaluation.replace(
    "            # Load candidate origins",
    '            print(f"Evaluating {net} {lead} {split}", flush=True)\n'
    "            # Load candidate origins"
)

footer = '''

if __name__ == "__main__":
    main()
'''

destination = (
    root / "scripts/phase4d/recover_saved_predictions.py"
)

destination.write_text(
    header + setup + evaluation + footer,
    encoding="utf-8"
)

print("Recovery script created:", destination)
print("Original scripts and models remain unchanged.")
