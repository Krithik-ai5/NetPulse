import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.utils.class_weight import compute_sample_weight
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

DATA_FILE = Path("data/processed/cicids2017_clean.parquet")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
RANDOM_STATE = 42
BENIGN_TRAIN_CAP = 300_000
# Too few examples to learn: these are left for anomaly detection
EXCLUDED_CATEGORIES = ["Infiltration", "Heartbleed"]


def load_dataset(drop_features=(), keep_features=None):
    df = pd.read_parquet(DATA_FILE)
    df = df[~df["Category"].isin(EXCLUDED_CATEGORIES)].reset_index(drop=True)
    feature_cols = [
        c
        for c in df.columns
        if c not in ("Label", "Category") and c not in drop_features
    ]
    if keep_features is not None:
        missing = [c for c in keep_features if c not in feature_cols]
        if missing:
            print("Not in dataset (skipped):", missing)
        feature_cols = [c for c in keep_features if c in feature_cols]
    return df[feature_cols], df["Category"], feature_cols

def make_splits(X, y):
    encoder = LabelEncoder()
    y_enc = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, stratify=y_enc, random_state=RANDOM_STATE
    )

    # Undersample Benign in the TRAINING set only
    benign_code = encoder.transform(["Benign"])[0]
    benign_idx = np.where(y_train == benign_code)[0]
    other_idx = np.where(y_train != benign_code)[0]
    if len(benign_idx) > BENIGN_TRAIN_CAP:
        rng = np.random.default_rng(RANDOM_STATE)
        benign_idx = rng.choice(benign_idx, BENIGN_TRAIN_CAP, replace=False)
    keep = np.sort(np.concatenate([benign_idx, other_idx]))

    return X_train.iloc[keep], X_test, y_train[keep], y_test, encoder


def build_model(name):
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=100,
            n_jobs=-1,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
        )
    if name == "xgb":
        return XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    if name == "lgbm":
        return LGBMClassifier(
            n_estimators=200,
            learning_rate=0.1,
            num_leaves=63,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
    raise ValueError(f"Unknown model: {name}")


def evaluate(model, name, X_test, y_test, encoder, feature_cols, train_seconds):
    start = time.perf_counter()
    y_pred = model.predict(X_test)
    predict_seconds = time.perf_counter() - start

    classes = list(encoder.classes_)
    benign_code = classes.index("Benign")
    benign_mask = y_test == benign_code

    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted")),
        # share of normal traffic wrongly flagged as an attack
        "benign_false_positive_rate": float(np.mean(y_pred[benign_mask] != benign_code)),
        # share of attacks that were NOT called benign
        "attack_detection_rate": float(np.mean(y_pred[~benign_mask] != benign_code)),
        "train_seconds": round(train_seconds, 1),
        "predict_seconds": round(predict_seconds, 2),
        "test_rows": int(len(y_test)),
    }

    print("\n=== Results:", name, "===")
    print(classification_report(y_test, y_pred, target_names=classes, digits=4))
    for key, value in metrics.items():
        print(f"{key}: {value}")

    REPORTS_DIR.mkdir(exist_ok=True)
    with open(REPORTS_DIR / f"metrics_{name}.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Confusion matrix (each row sums to 1)
    cm = confusion_matrix(y_test, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(
        ax=ax, cmap="Blues", values_format=".2f", xticks_rotation=45
    )
    ax.set_title(f"Confusion matrix - {name}")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / f"confusion_matrix_{name}.png", dpi=150)
    plt.close()

    # Top 15 most important features
    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=feature_cols)
        top = imp.sort_values().tail(15)
        fig, ax = plt.subplots(figsize=(9, 6))
        top.plot(kind="barh", ax=ax, color="#2a6fdb")
        ax.set_title(f"Top 15 features - {name}")
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / f"feature_importance_{name}.png", dpi=150)
        plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="rf")
    parser.add_argument("--drop", nargs="*", default=[], help="feature names to leave out")
    parser.add_argument("--tag", default="", help="suffix for output file names")
    parser.add_argument("--feature-set", default="all", choices=["all", "nfs"])
    args = parser.parse_args()

    print("Loading data...")
    keep = None
    if args.feature_set == "nfs":
        from nfs_features import NFS_FEATURES

        keep = NFS_FEATURES
    X, y, feature_cols = load_dataset(args.drop, keep)
    run_name = args.model + args.tag
    X_train, X_test, y_train, y_test, encoder = make_splits(X, y)
    print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}")
    print("Classes:", list(encoder.classes_))

    model = build_model(args.model)
    print(f"Training {args.model} (this can take several minutes)...")
    start = time.perf_counter()
    if args.model == "xgb":
        # XGBoost has no class_weight option, so we pass per-row weights
        weights = compute_sample_weight("balanced", y_train)
        model.fit(X_train, y_train, sample_weight=weights)
    else:
        model.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start

    evaluate(model, run_name, X_test, y_test, encoder, feature_cols, train_seconds)

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {"model": model, "encoder": encoder, "features": feature_cols},
        MODELS_DIR / f"{run_name}.joblib",
    )
    print(f"\nSaved model to models/{run_name}.joblib")


if __name__ == "__main__":
    main()