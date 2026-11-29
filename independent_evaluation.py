
import pandas as pd
import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)

df = pd.read_parquet(
    "reports/phase4d/residual_analysis.parquet"
)

print("Total records:", len(df))
print("Missing values:\n", df.isna().sum())

keys = ["network", "lead", "station",
        "origin", "target_date", "split"]

print("\nDuplicate prediction keys:",
      df.duplicated(keys + ["algorithm"]).sum())

print("\nChecking matched samples:")
for (network, lead, split), g in df.groupby(
    ["network", "lead", "split"]
):
    counts = g.groupby(keys)["algorithm"].nunique()
    print(network, lead, split,
          "Matched:", (counts == 4).all())

results = []
class_results = []

# Exploratory threshold used in Phase 4E.
# Not yet approved as a physical stress threshold.
theta = 0.10

def classify(values):
    return np.where(
        values < -theta, -1,
        np.where(values > theta, 1, 0)
    )

for (network, lead, algorithm, split), g in df.groupby(
    ["network", "lead", "algorithm", "split"]
):
    actual = g["actual"].to_numpy()
    pred = g["pred"].to_numpy()
    last = g["last"].to_numpy()

    if not np.isfinite(
        np.column_stack([actual, pred, last])
    ).all():
        raise ValueError("Non-finite prediction records found")

    error = actual - pred
    actual_delta = actual - last
    pred_delta = pred - last

    y_true = classify(actual_delta)
    y_pred = classify(pred_delta)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true, y_pred,
            labels=[-1, 0, 1],
            average="macro",
            zero_division=0
        )
    )

    _, _, weighted_f1, _ = (
        precision_recall_fscore_support(
            y_true, y_pred,
            average="weighted",
            zero_division=0
        )
    )

    station_mae = (
        g.assign(abs_error=np.abs(error))
        .groupby("station")["abs_error"]
        .mean().mean()
    )

    results.append({
        "Network": network,
        "Horizon": lead,
        "Algorithm": algorithm,
        "Split": split,
        "Samples": len(g),
        "Stations": g["station"].nunique(),
        "MAE": mean_absolute_error(actual, pred),
        "MSE": mean_squared_error(actual, pred),
        "RMSE": np.sqrt(
            mean_squared_error(actual, pred)
        ),
        "R2": r2_score(actual, pred),
        "Delta_R2": r2_score(
            actual_delta, pred_delta
        ),
        "Median_AE": np.median(np.abs(error)),
        "Bias_Pred_Minus_Actual": -np.mean(error),
        "Station_Macro_MAE": station_mae,
        "Within_0.5m_%": np.mean(
            np.abs(error) <= 0.5
        ) * 100,
        "Within_1m_%": np.mean(
            np.abs(error) <= 1
        ) * 100,
        "Within_2m_%": np.mean(
            np.abs(error) <= 2
        ) * 100,
        "Accuracy_%": accuracy_score(
            y_true, y_pred
        ) * 100,
        "Balanced_Accuracy_%": balanced_accuracy_score(
            y_true, y_pred
        ) * 100,
        "Macro_Precision_%": precision * 100,
        "Macro_Recall_%": recall * 100,
        "Macro_F1_%": f1 * 100,
        "Weighted_F1_%": weighted_f1 * 100,
        "Majority_Baseline_%": (
            pd.Series(y_true)
            .value_counts(normalize=True).max() * 100
        )
    })

    p, r, f, support = (
        precision_recall_fscore_support(
            y_true, y_pred,
            labels=[-1, 0, 1],
            zero_division=0
        )
    )

    cm = confusion_matrix(
        y_true, y_pred, labels=[-1, 0, 1]
    )

    for i, label in enumerate(
        ["Decreasing", "Stable", "Increasing"]
    ):
        class_results.append({
            "Network": network,
            "Horizon": lead,
            "Algorithm": algorithm,
            "Split": split,
            "Class": label,
            "Precision_%": p[i] * 100,
            "Recall_%": r[i] * 100,
            "F1_%": f[i] * 100,
            "Support": support[i],
            "Pred_Decreasing": cm[i, 0],
            "Pred_Stable": cm[i, 1],
            "Pred_Increasing": cm[i, 2]
        })

result = pd.DataFrame(results).round(4)
classes = pd.DataFrame(class_results).round(4)

result.to_csv(
    "independent_model_metrics.csv", index=False
)
classes.to_csv(
    "independent_class_metrics.csv", index=False
)

print("\n=== REGRESSION METRICS ===")
print(result[[
    "Network", "Horizon", "Algorithm",
    "Samples", "Stations", "MAE",
    "RMSE", "R2", "Delta_R2", "Within_1m_%"
]].to_string(index=False))

print("\n=== CLASSIFICATION METRICS ===")
print(result[[
    "Network", "Horizon", "Algorithm",
    "Accuracy_%", "Balanced_Accuracy_%",
    "Macro_Precision_%", "Macro_Recall_%",
    "Macro_F1_%", "Weighted_F1_%",
    "Majority_Baseline_%"
]].to_string(index=False))

print("\nEvaluation complete.")
print("Saved independent_model_metrics.csv")
print("Saved independent_class_metrics.csv")
