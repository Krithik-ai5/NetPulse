import pandas as pd

from explain_features import top_deviations

stats = {"a": {"median": 10.0, "scale": 2.0}, "b": {"median": 0.0, "scale": 1.0}}
row = pd.Series({"a": 30.0, "b": 0.5})
devs = top_deviations(row, stats, k=1)
assert devs[0]["feature"] == "a" and devs[0]["direction"] == "higher"
print("All feature-explanation tests passed")