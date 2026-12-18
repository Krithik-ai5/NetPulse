import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import store
from live_monitor import maybe_notify
from risk_engine import assess

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
REPLAY = ROOT / "data" / "demo" / "replay_sample.parquet"
DEMO_PROGRAM = "REPLAY (dataset attack)"


def inject_attack(category: str, n: int = 25) -> int:
    """Score real labeled attack flows from the dataset and add them to the feed.
    They are marked as a replay and are not live traffic."""
    rf = joblib.load(MODELS / "rf_nfs.joblib")
    personal = MODELS / "isolation_forest_personal.joblib"
    iso = joblib.load(personal if personal.exists() else MODELS / "isolation_forest_nfs.joblib")

    df = pd.read_parquet(REPLAY)
    df = df[df["Category"] == category]
    df = df.sample(min(n, len(df)), random_state=int(time.time()) % 1000).reset_index(drop=True)
    feats = df[rf["features"]]
    res = assess(feats, rf, iso)

    now = time.time()
    out = pd.DataFrame(
        {
            "ts": now,
            "src_ip": "dataset",
            "dst_ip": "dataset-replay",
            "src_port": 0,
            "dst_port": feats["Destination Port"].astype(int),
            "protocol": 6,
            "application": "Replay",
            "server_name": "dataset-replay",
            "process": DEMO_PROGRAM,
            "start_ms": now * 1000 + np.arange(len(df)) * 100,
            "duration_ms": feats["Flow Duration"] / 1000.0,
            "packets": feats["Total Fwd Packets"] + feats["Total Backward Packets"],
            "upload_bytes": feats["Total Length of Fwd Packets"],
            "download_bytes": feats["Total Length of Bwd Packets"],
            "predicted": res["predicted"],
            "confidence": res["confidence"],
            "risk": res["risk"],
            "reason": res["reason"],
            "anomaly_score": res["anomaly_score"],
            "features": feats.apply(
                lambda r: json.dumps({k: float(v) for k, v in r.items()}), axis=1
            ),
        }
    )
    store.init_db()
    store.insert_flows(out)
    maybe_notify(out, {})
    return len(out)


def clear_replay() -> None:
    con = store.connect()
    con.execute("DELETE FROM flows WHERE process = ?", (DEMO_PROGRAM,))
    con.commit()
    con.close()


if __name__ == "__main__":
    import sys

    print("Added", inject_attack(sys.argv[1] if len(sys.argv) > 1 else "PortScan"), "replayed flows")