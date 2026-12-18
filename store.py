import sqlite3
import time
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "netpulse.db"

COLUMNS = [
    "ts", "src_ip", "dst_ip", "src_port", "dst_port", "protocol", "application",
    "server_name", "process", "start_ms", "duration_ms", "packets", "upload_bytes",
    "download_bytes", "predicted", "confidence", "risk", "reason", "anomaly_score",
    "features",
]


def connect():
    DB_PATH.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.execute("PRAGMA journal_mode=WAL")
    return con


def init_db():
    con = connect()
    con.execute(
        """CREATE TABLE IF NOT EXISTS flows (
            ts REAL, src_ip TEXT, dst_ip TEXT, src_port INTEGER, dst_port INTEGER,
            protocol INTEGER, application TEXT, server_name TEXT, process TEXT,
            start_ms REAL, duration_ms REAL, packets INTEGER, upload_bytes INTEGER,
            download_bytes INTEGER, predicted TEXT, confidence REAL, risk TEXT,
            reason TEXT, anomaly_score REAL, features TEXT)"""
    )
    con.execute("CREATE TABLE IF NOT EXISTS status (key TEXT PRIMARY KEY, value TEXT)")
    con.commit()
    con.close()


def insert_flows(df: pd.DataFrame):
    con = connect()
    df[COLUMNS].to_sql("flows", con, if_exists="append", index=False)
    con.commit()
    con.close()


def set_status(key: str, value):
    con = connect()
    con.execute("INSERT OR REPLACE INTO status VALUES (?, ?)", (key, str(value)))
    con.commit()
    con.close()


def get_status(key: str, default=None):
    con = connect()
    row = con.execute("SELECT value FROM status WHERE key = ?", (key,)).fetchone()
    con.close()
    return row[0] if row else default


def read_recent(minutes: float = 10) -> pd.DataFrame:
    con = connect()
    since = time.time() - minutes * 60
    df = pd.read_sql_query(
        "SELECT * FROM flows WHERE ts >= ? ORDER BY ts", con, params=(since,)
    )
    con.close()
    return df