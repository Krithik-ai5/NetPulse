import pandas as pd

# CIC-IDS2017 columns that NFStream can really provide
NFS_FEATURES = [
    "Destination Port", "Flow Duration",
    "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Min",
    "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min",
    "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count",
    "ACK Flag Count", "URG Flag Count", "CWE Flag Count", "ECE Flag Count",
    "Min Packet Length", "Max Packet Length", "Packet Length Mean",
    "Packet Length Std", "Packet Length Variance",
    "Down/Up Ratio", "Average Packet Size",
    "Avg Fwd Segment Size", "Avg Bwd Segment Size",
]


def nfstream_to_cic(df: pd.DataFrame) -> pd.DataFrame:
    """Turn an NFStream table into CIC-IDS2017-style columns."""
    f = pd.DataFrame(index=df.index)
    ms = df["bidirectional_duration_ms"].astype("float64")
    secs = ms.clip(lower=1.0) / 1000.0  # NFStream's resolution is 1 ms

    f["Destination Port"] = df["dst_port"]
    f["Flow Duration"] = ms * 1000.0  # CIC uses microseconds
    f["Total Fwd Packets"] = df["src2dst_packets"]
    f["Total Backward Packets"] = df["dst2src_packets"]
    f["Total Length of Fwd Packets"] = df["src2dst_bytes"]
    f["Total Length of Bwd Packets"] = df["dst2src_bytes"]

    for cic, nfs in [("Fwd Packet Length", "src2dst"), ("Bwd Packet Length", "dst2src")]:
        f[f"{cic} Max"] = df[f"{nfs}_max_ps"]
        f[f"{cic} Min"] = df[f"{nfs}_min_ps"]
        f[f"{cic} Mean"] = df[f"{nfs}_mean_ps"]
        f[f"{cic} Std"] = df[f"{nfs}_stddev_ps"]

    f["Flow Bytes/s"] = df["bidirectional_bytes"] / secs
    f["Flow Packets/s"] = df["bidirectional_packets"] / secs
    f["Fwd Packets/s"] = df["src2dst_packets"] / secs
    f["Bwd Packets/s"] = df["dst2src_packets"] / secs

    for cic, nfs in [("Flow IAT", "bidirectional"), ("Fwd IAT", "src2dst"), ("Bwd IAT", "dst2src")]:
        f[f"{cic} Mean"] = df[f"{nfs}_mean_piat_ms"] * 1000.0
        f[f"{cic} Std"] = df[f"{nfs}_stddev_piat_ms"] * 1000.0
        f[f"{cic} Max"] = df[f"{nfs}_max_piat_ms"] * 1000.0
        f[f"{cic} Min"] = df[f"{nfs}_min_piat_ms"] * 1000.0

    flags = [("FIN", "fin"), ("SYN", "syn"), ("RST", "rst"), ("PSH", "psh"),
             ("ACK", "ack"), ("URG", "urg"), ("CWE", "cwr"), ("ECE", "ece")]
    for cic, nfs in flags:
        f[f"{cic} Flag Count"] = df[f"bidirectional_{nfs}_packets"]

    f["Min Packet Length"] = df["bidirectional_min_ps"]
    f["Max Packet Length"] = df["bidirectional_max_ps"]
    f["Packet Length Mean"] = df["bidirectional_mean_ps"]
    f["Packet Length Std"] = df["bidirectional_stddev_ps"]
    f["Packet Length Variance"] = df["bidirectional_stddev_ps"] ** 2
    f["Average Packet Size"] = df["bidirectional_mean_ps"]
    f["Avg Fwd Segment Size"] = df["src2dst_mean_ps"]
    f["Avg Bwd Segment Size"] = df["dst2src_mean_ps"]
    f["Down/Up Ratio"] = (
        df["dst2src_packets"] / df["src2dst_packets"].clip(lower=1)
    ).astype(int)

    return f[NFS_FEATURES].astype("float32")