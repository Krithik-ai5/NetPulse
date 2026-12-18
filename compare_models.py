import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPORTS = Path("reports")
NAMES = {
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "lgbm": "LightGBM",
    "rf_noport": "RF without Destination Port",
    "rf_robust": "RF without port and TCP window",
    "rf_nfs": "RF with NFStream-compatible features",
}

rows = []
for key, label in NAMES.items():
    f = REPORTS / f"metrics_{key}.json"
    if f.exists():
        m = json.loads(f.read_text())
        m["model"] = label
        rows.append(m)

if not rows:
    raise SystemExit("No metrics files found in reports/")

df = pd.DataFrame(rows).set_index("model")
table = df[
    [
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "benign_false_positive_rate",
        "attack_detection_rate",
        "train_seconds",
        "predict_seconds",
    ]
]
print(table.round(4).to_string())
table.to_csv(REPORTS / "model_comparison.csv")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
table["macro_f1"].plot(kind="bar", ax=axes[0], color="#2a6fdb", title="Macro F1 (higher is better)")
table["benign_false_positive_rate"].plot(kind="bar", ax=axes[1], color="#d9534f", title="False-positive rate (lower is better)")
table["predict_seconds"].plot(kind="bar", ax=axes[2], color="#5cb85c", title="Prediction time, seconds (lower is better)")
for ax in axes:
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
plt.tight_layout()
plt.savefig(REPORTS / "model_comparison.png", dpi=150)
print("\nSaved reports/model_comparison.csv and reports/model_comparison.png")