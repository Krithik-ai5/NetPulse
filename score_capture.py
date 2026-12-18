import sys

import joblib
import numpy as np
from nfstream import NFStreamer

from nfs_features import nfstream_to_cic


def main():
    pcap = sys.argv[1]
    bundle = joblib.load("models/rf_nfs.joblib")
    model, encoder, features = bundle["model"], bundle["encoder"], bundle["features"]

    flows = NFStreamer(source=pcap, statistical_analysis=True).to_pandas()
    flows = flows[flows["protocol"].isin([6, 17])].reset_index(drop=True)  # TCP/UDP
    X = nfstream_to_cic(flows)[features]
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    proba = model.predict_proba(X)
    flows["predicted"] = encoder.inverse_transform(proba.argmax(axis=1))
    flows["confidence"] = proba.max(axis=1).round(3)

    print("TCP/UDP flows scored:", len(flows))
    print("\nPredictions:")
    print(flows["predicted"].value_counts())

    flagged = flows[flows["predicted"] != "Benign"]
    cols = ["dst_ip", "dst_port", "application_name", "bidirectional_packets",
            "bidirectional_bytes", "predicted", "confidence"]
    print("\nFlows flagged as attacks (first 20):")
    print(flagged[cols].head(20).to_string())


if __name__ == "__main__":
    main()