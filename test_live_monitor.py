import pandas as pd

from live_monitor import orient_flows

df = pd.DataFrame({
    "src_ip": ["20.1.1.1"], "dst_ip": ["10.0.0.5"],
    "src_port": [443], "dst_port": [51404],
    "src2dst_packets": [10], "dst2src_packets": [3],
    "src2dst_bytes": [9000], "dst2src_bytes": [500],
})
out = orient_flows(df, {"10.0.0.5"})
assert out.loc[0, "src_ip"] == "10.0.0.5" and out.loc[0, "dst_port"] == 443
assert out.loc[0, "src2dst_packets"] == 3 and out.loc[0, "dst2src_bytes"] == 9000
print("All live monitor tests passed")