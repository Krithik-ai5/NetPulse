from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_parquet("data/processed/cicids2017_clean.parquet", columns=["Category"])
counts = df["Category"].value_counts()

Path("reports").mkdir(exist_ok=True)
ax = counts.sort_values().plot(kind="barh", figsize=(9, 5), color="#2a6fdb")
ax.set_xscale("log")
ax.set_xlabel("Number of flows (log scale)")
ax.set_title("CIC-IDS2017 class distribution after cleaning")
plt.tight_layout()
plt.savefig("reports/class_distribution.png", dpi=150)
print(counts)
print("Saved reports/class_distribution.png")