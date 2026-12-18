import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

import store
from risk_engine import log_transform

MODELS = Path(__file__).resolve().parent.parent / "models"
MIN_FLOWS = 300


def main():
    store.init_db()
    con = store.connect()
    df = pd.read_sql_query(
        "SELECT features FROM flows WHERE risk != 'High' AND process != 'REPLAY (dataset attack)'",
        con,
    )
    con.close()
    if len(df) < MIN_FLOWS:
        raise SystemExit(
            f"Only {len(df)} flows stored. Browse normally for longer (need {MIN_FLOWS}+)."
        )

    feats = pd.DataFrame([json.loads(s) for s in df["features"]])
    names = list(feats.columns)
    X = log_transform(feats.to_numpy(dtype=np.float32))

    order = np.random.default_rng(42).permutation(len(X))
    cut = int(len(X) * 0.8)
    train, calib = X[order[:cut]], X[order[cut:]]

    model = IsolationForest(
        n_estimators=200, max_samples=min(256, len(train)), n_jobs=-1, random_state=42
    )
    model.fit(train)
    threshold = float(np.percentile(-model.score_samples(calib), 99))

    joblib.dump(
        {
            "model": model,
            "threshold": threshold,
            "features": names,
            "trained_on": len(X),
            "created": time.strftime("%Y-%m-%d %H:%M"),
        },
        MODELS / "isolation_forest_personal.joblib",
    )
    print(f"Personal baseline learned from {len(X)} of your own flows.")
    print("Saved models/isolation_forest_personal.joblib")


if __name__ == "__main__":
    main()