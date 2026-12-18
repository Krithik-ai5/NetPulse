from pathlib import Path
import re

import numpy as np
import pandas as pd

RAW = Path("data/raw")
PROCESSED = Path("data/processed")
OUT_FILE = PROCESSED / "cicids2017_clean.parquet"

# Group the 15 raw labels into broader, learnable attack categories
CATEGORY_MAP = {
    "BENIGN": "Benign",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "FTP-Patator": "Brute Force",
    "SSH-Patator": "Brute Force",
    "Web Attack - Brute Force": "Web Attack",
    "Web Attack - XSS": "Web Attack",
    "Web Attack - Sql Injection": "Web Attack",
    "Bot": "Botnet",
    "Infiltration": "Infiltration",
    "Heartbleed": "Heartbleed",
}


def clean_label(label: str) -> str:
    """Fix the broken character in 'Web Attack ? XSS' style labels."""
    return re.sub(r"^Web Attack\s+\S+\s+", "Web Attack - ", label.strip())


def load_and_shrink() -> pd.DataFrame:
    """Load every CSV and store numbers as float32 to save memory."""
    frames = []
    for f in sorted(RAW.glob("*.csv")):
        df = pd.read_csv(f, low_memory=False)
        df.columns = df.columns.str.strip()
        df["Label"] = df["Label"].astype(str)
        feature_cols = [c for c in df.columns if c != "Label"]
        df[feature_cols] = (
            df[feature_cols].apply(pd.to_numeric, errors="coerce").astype(np.float32)
        )
        frames.append(df)
        print(f"Loaded {f.name}: {df.shape}")
    return pd.concat(frames, ignore_index=True)


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)

    df = load_and_shrink()
    print("\nRows loaded:", len(df))
    feature_cols = [c for c in df.columns if c != "Label"]

    # 1. Infinite values become missing values, then those rows are removed
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    bad_rows = int(df[feature_cols].isna().any(axis=1).sum())
    df = df.dropna(subset=feature_cols)
    print(f"Removed {bad_rows} rows with missing/infinite values")

    # 2. Fix label text
    mapping = {lab: clean_label(lab) for lab in df["Label"].unique()}
    df["Label"] = df["Label"].map(mapping)

    # 3. Remove duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed {before - len(df)} duplicate rows")

    # 4. Remove columns that never change (they carry no information)
    constant = [c for c in feature_cols if df[c].nunique() == 1]
    df = df.drop(columns=constant)
    print(f"Removed {len(constant)} constant columns: {constant}")

    # 5. Add the grouped attack category
    df["Category"] = df["Label"].map(CATEGORY_MAP)
    unmapped = df["Category"].isna().sum()
    if unmapped:
        print("WARNING: rows with an unmapped label:", unmapped)
        print(df.loc[df["Category"].isna(), "Label"].unique())

    df = df.reset_index(drop=True)
    df.to_parquet(OUT_FILE, index=False)

    print("\nFinal shape:", df.shape)
    print("\nLabel counts:")
    print(df["Label"].value_counts())
    print("\nCategory counts:")
    print(df["Category"].value_counts())
    print(f"\nSaved to {OUT_FILE}")


if __name__ == "__main__":
    main()