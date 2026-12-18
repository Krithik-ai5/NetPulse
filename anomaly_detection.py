from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

DATA_FILE = Path("data/processed/cicids2017_clean.parquet")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
RANDOM_STATE = 42
N_TRAIN = 200_000        # normal traffic the model learns from
N_CALIB = 50_000         # normal traffic used to choose the alert threshold
N_TEST_BENIGN = 100_000  # normal traffic for the final test
MAX_PER_ATTACK = 20_000  # cap per attack type, for speed


def log_transform(X):
    """Compress heavy-tailed features (keeps the sign)."""
    return np.sign(X) * np.log1p(np.abs(X))


def load_sets():
    df = pd.read_parquet(DATA_FILE)
    feature_cols = [c for c in df.columns if c not in ("Label", "Category")]

    benign = df[df["Category"] == "Benign"].sample(
        n=N_TRAIN + N_CALIB + N_TEST_BENIGN, random_state=RANDOM_STATE
    )
    train = benign.iloc[:N_TRAIN]
    calib = benign.iloc[N_TRAIN : N_TRAIN + N_CALIB]
    test_benign = benign.iloc[N_TRAIN + N_CALIB :]

    parts = []
    for _, g in df[df["Category"] != "Benign"].groupby("Category"):
        parts.append(g.sample(n=min(len(g), MAX_PER_ATTACK), random_state=RANDOM_STATE))
    attacks = pd.concat(parts)
    return feature_cols, train, calib, test_benign, attacks


def run_variant(name, use_log, feature_cols, train, calib, test_benign, attacks):
    def prep(d):
        X = d[feature_cols].to_numpy(dtype=np.float32)
        return log_transform(X) if use_log else X

    print(f"\n=== Isolation Forest ({name}) ===")
    model = IsolationForest(
        n_estimators=200, max_samples=256, n_jobs=-1, random_state=RANDOM_STATE
    )
    model.fit(prep(train))

    def score(d):
        return -model.score_samples(prep(d))  # higher = more unusual

    calib_scores = score(calib)
    benign_scores = score(test_benign)
    attack_scores = score(attacks)
    cats = attacks["Category"].to_numpy()

    # Alert thresholds chosen on NORMAL traffic only
    thresholds = {
        "1% FPR": float(np.percentile(calib_scores, 99)),
        "5% FPR": float(np.percentile(calib_scores, 95)),
    }

    y_true = np.r_[np.zeros(len(benign_scores)), np.ones(len(attack_scores))]
    overall_auc = float(roc_auc_score(y_true, np.r_[benign_scores, attack_scores]))

    rows = []
    for cat in sorted(set(cats)):
        s = attack_scores[cats == cat]
        row = {"category": cat, "flows": len(s)}
        for label, thr in thresholds.items():
            row[f"detected @ {label}"] = float(np.mean(s > thr))
        labels = np.r_[np.zeros(len(benign_scores)), np.ones(len(s))]
        row["auc vs benign"] = float(roc_auc_score(labels, np.r_[benign_scores, s]))
        rows.append(row)
    table = pd.DataFrame(rows).set_index("category")

    test_fpr = {
        label: float(np.mean(benign_scores > thr)) for label, thr in thresholds.items()
    }

    print(f"Overall AUC (normal vs any attack): {overall_auc:.4f}")
    print("False alarms on held-out normal traffic:", test_fpr)
    print(table.round(3).to_string())

    REPORTS_DIR.mkdir(exist_ok=True)
    table.to_csv(REPORTS_DIR / f"anomaly_{name}.csv")
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "thresholds": thresholds,
            "use_log": use_log,
            "features": feature_cols,
        },
        MODELS_DIR / f"isolation_forest_{name}.joblib",
    )
    return table, overall_auc, test_fpr


def main():
    print("Loading data...")
    feature_cols, train, calib, test_benign, attacks = load_sets()
    print(
        f"Train: {len(train)} | Calibration: {len(calib)} | "
        f"Test normal: {len(test_benign)} | Test attacks: {len(attacks)}"
    )

    results = {}
    for name, use_log in [("raw", False), ("log", True)]:
        results[name] = run_variant(
            name, use_log, feature_cols, train, calib, test_benign, attacks
        )

    comp = pd.DataFrame(
        {name: res[0]["detected @ 5% FPR"] for name, res in results.items()}
    )
    ax = comp.plot(kind="bar", figsize=(10, 5), color=["#999999", "#2a6fdb"])
    ax.set_ylabel("Share of attack flows flagged")
    ax.set_ylim(0, 1)
    ax.set_title("Isolation Forest detection per attack type (5% false-alarm threshold)")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "anomaly_detection_rates.png", dpi=150)
    print("\nSaved reports/anomaly_detection_rates.png")


if __name__ == "__main__":
    main()