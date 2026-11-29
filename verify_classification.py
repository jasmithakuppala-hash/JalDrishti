
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

df = pd.read_parquet(
    "reports/phase4d/residual_analysis.parquet"
)

thresholds = {
    6: 0.05,
    24: 0.05,
    168: 0.25,
    360: 0.25,
    720: 0.50,
    1440: 0.50,
    2160: 0.50
}

labels = [-1, 0, 1]
names = ["Decreasing", "Stable", "Increasing"]

results = []

for (network, lead, split, algorithm), g in df.groupby(
    ["network", "lead", "split", "algorithm"]
):
    g = g.replace([np.inf, -np.inf], np.nan)
    g = g.dropna(subset=["delta_actual", "delta_pred"])

    if g.empty:
        continue

    t = 0.50 if network == "manual" else thresholds[lead]

    actual = np.where(
        g["delta_actual"] > t, 1,
        np.where(g["delta_actual"] < -t, -1, 0)
    )

    pred = np.where(
        g["delta_pred"] > t, 1,
        np.where(g["delta_pred"] < -t, -1, 0)
    )

    report = classification_report(
        actual, pred,
        labels=labels,
        target_names=names,
        output_dict=True,
        zero_division=0
    )

    row = {
        "network": network,
        "lead": lead,
        "split": split,
        "algorithm": algorithm,
        "threshold": t,
        "samples": len(g),
        "stations": g["station"].nunique(),
        "accuracy": accuracy_score(actual, pred),
        "balanced_accuracy": balanced_accuracy_score(actual, pred),
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_precision": report["weighted avg"]["precision"],
        "weighted_recall": report["weighted avg"]["recall"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "majority_baseline": pd.Series(actual).value_counts(
            normalize=True
        ).max()
    }

    for name in names:
        for metric in ["precision", "recall", "f1-score", "support"]:
            row[f"{name}_{metric}"] = report[name][metric]

    matrix = confusion_matrix(actual, pred, labels=labels)
    row["confusion_matrix"] = str(matrix.tolist())

    results.append(row)

out = pd.DataFrame(results)

out.to_csv(
    "reports/phase4d/classification_verification.csv",
    index=False
)

cols = [
    "network", "lead", "split", "algorithm",
    "accuracy", "balanced_accuracy",
    "macro_precision", "macro_recall",
    "macro_f1", "majority_baseline"
]

print(out[cols].round(4).to_string(index=False))
print("\nClassification verification completed.")
