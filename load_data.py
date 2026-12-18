from pathlib import Path
import pandas as pd

RAW = Path("data/raw")


def load_all():
    files = sorted(RAW.glob("*.csv"))
    if not files:
        raise FileNotFoundError("No CSV files found in data/raw")
    frames = []
    for f in files:
        df = pd.read_csv(f, low_memory=False)
        df.columns = df.columns.str.strip()
        df["source_file"] = f.name
        frames.append(df)
        print(f"Loaded {f.name}: {df.shape}")
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    data = load_all()
    print("\nTotal shape:", data.shape)
    print("\nLabel counts:")
    print(data["Label"].value_counts())
    print("\nMissing values:", data.isna().sum().sum())
    print("Duplicate rows:", data.duplicated().sum())