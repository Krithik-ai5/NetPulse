from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from classification import DATA_FILE, EXCLUDED_CATEGORIES, load_dataset, make_splits
from nfs_features import NFS_FEATURES

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
HIGH_CONFIDENCE = 0.80


def log_transform(X):
    return np.sign(X) * np.log1p(np.abs(X))


def train_anomaly_model(benign_train):
    """Isolation Forest trained on normal traffic only."""
    fit = benign_train.iloc[:200_000]
    calib = benign_train.iloc[200_000:250_000]
    model = IsolationForest(
        n_estimators=200, max_samples=256, n_jobs=-1, random_state=42
    )
    model.fit(log_transform(fit.to_numpy(dtype=np.float32)))
    calib_scores = -model.score_samples(
        log_transform(calib.to_numpy(dtype=np.float32))
    )
    return {
        "model": model,
        "threshold": float(np.percentile(calib_scores, 99)),
        "features": list(benign_train.columns),
    }


def assess(X, rf_bundle, if_bundle):
    """Return a risk level and a reason for every flow in X."""
    proba = rf_bundle["model"].predict_proba(X[rf_bundle["features"]])
    predicted = rf_bundle["encoder"].inverse_transform(proba.argmax(axis=1))
    confidence = proba.max(axis=1)

    scores = -if_bundle["model"].score_samples(
        log_transform(X[if_bundle["features"]].to_numpy(dtype=np.float32))
    )
    unusual = scores > if_bundle["threshold"]
    attack = predicted != "Benign"

    risk = np.full(len(X), "Low", dtype=object)
    risk[(~attack) & unusual] = "Medium"
    risk[attack & (confidence < HIGH_CONFIDENCE)] = "Medium"
    risk[attack & (confidence >= HIGH_CONFIDENCE)] = "High"

    reason = np.select(
        [attack & (confidence >= HIGH_CONFIDENCE), attack, (~attack) & unusual],
        [
            "Matches a known attack pattern with high confidence",
            "Resembles a known attack pattern, but the model is not sure",
            "Not a known attack, but unusual compared with normal traffic",
        ],
        default="Looks like normal traffic",
    )
    return pd.DataFrame(
        {
            "predicted": predicted,
            "confidence": confidence.round(3),
            "anomaly_score": scores.round(4),
            "risk": risk,
            "reason": reason,
        },
        index=X.index,
    )


def main():
    print("Loading data...")
    X, y, _ = load_dataset(keep_features=NFS_FEATURES)
    X_train, X_test, y_train, y_test, encoder = make_splits(X, y)

    benign_train = X_train[encoder.inverse_transform(y_train) == "Benign"]
    print(f"Training Isolation Forest on {len(benign_train)} benign training flows...")
    if_bundle = train_anomaly_model(benign_train)
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(if_bundle, MODELS_DIR / "isolation_forest_nfs.joblib")

    rf_bundle = joblib.load(MODELS_DIR / "rf_nfs.joblib")

    print("Assessing the test flows...")
    res = assess(X_test, rf_bundle, if_bundle)
    res["true"] = encoder.inverse_transform(y_test)

    # Rare attacks the classifier never saw
    full = pd.read_parquet(DATA_FILE, columns=rf_bundle["features"] + ["Category"])
    rare = full[full["Category"].isin(EXCLUDED_CATEGORIES)]
    rare_res = assess(rare[rf_bundle["features"]], rf_bundle, if_bundle)
    rare_res["true"] = rare["Category"].to_numpy()

    allres = pd.concat([res, rare_res])
    table = pd.crosstab(allres["true"], allres["risk"], normalize="index")
    table = table.reindex(columns=["Low", "Medium", "High"], fill_value=0)
    table["flows"] = allres["true"].value_counts()

    print("\nShare of each true traffic type placed at each risk level:")
    print(table.round(4).to_string())

    benign = table.loc["Benign"]
    attacks = table.drop(index="Benign")
    attack_flows = attacks["flows"]
    caught = ((1 - attacks["Low"]) * attack_flows).sum() / attack_flows.sum()
    print(f"\nNormal traffic raising an alert (Medium or High): {1 - benign['Low']:.2%}")
    print(f"Normal traffic raising a High alert: {benign['High']:.2%}")
    print(f"Attack flows raising any alert: {caught:.2%}")

    REPORTS_DIR.mkdir(exist_ok=True)
    table.to_csv(REPORTS_DIR / "risk_engine_summary.csv")
    ax = table[["Low", "Medium", "High"]].plot(
        kind="barh", stacked=True, figsize=(9, 5),
        color=["#5cb85c", "#f0ad4e", "#d9534f"],
    )
    ax.set_xlabel("Share of flows")
    ax.set_title("Risk level assigned, by true traffic type")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "risk_levels.png", dpi=150)
    print("Saved reports/risk_levels.png and reports/risk_engine_summary.csv")


if __name__ == "__main__":
    main()