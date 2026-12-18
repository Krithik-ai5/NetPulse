import json
from pathlib import Path

import pandas as pd

from classification import DATA_FILE
from nfs_features import NFS_FEATURES

STATS_FILE = Path("models/benign_stats.json")


def build_stats():
    """Typical value and normal spread of every feature, from benign traffic."""
    df = pd.read_parquet(DATA_FILE, columns=NFS_FEATURES + ["Category"])
    benign = df[df["Category"] == "Benign"].drop(columns="Category")
    q1, med, q3, std = (
        benign.quantile(0.25),
        benign.median(),
        benign.quantile(0.75),
        benign.std(),
    )
    stats = {}
    for c in benign.columns:
        iqr = float(q3[c] - q1[c])
        spread = iqr if iqr > 0 else float(std[c])
        stats[c] = {"median": float(med[c]), "scale": spread if spread > 0 else 1.0}
    STATS_FILE.write_text(json.dumps(stats, indent=1))
    print("Saved", STATS_FILE, "for", len(stats), "features")


def load_stats():
    return json.loads(STATS_FILE.read_text())


def top_deviations(row, stats, k=5):
    """The k features that differ most from normal traffic."""
    scored = []
    for name, s in stats.items():
        if name in row.index:
            z = (float(row[name]) - s["median"]) / s["scale"]
            scored.append((abs(z), name, z))
    scored.sort(reverse=True)
    return [
        {
            "feature": name,
            "direction": "higher" if z > 0 else "lower",
            "times_normal_spread": round(abs(z), 1),
        }
        for _, name, z in scored[:k]
    ]


if __name__ == "__main__":
    build_stats()