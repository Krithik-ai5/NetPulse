from pathlib import Path

import pandas as pd

SRC = Path("data/processed/cicids2017_clean.parquet")
OUT = Path("data/demo")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(SRC)
parts = []
for cat, g in df.groupby("Category"):
    n = 8000 if cat == "Benign" else 600
    parts.append(g.sample(n=min(len(g), n), random_state=42))

demo = pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)
demo.to_parquet(OUT / "replay_sample.parquet", index=False)
print(demo["Category"].value_counts())
print("Saved", OUT / "replay_sample.parquet", demo.shape)