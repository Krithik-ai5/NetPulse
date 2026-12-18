import argparse
import json
import os
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
from dotenv import load_dotenv
from nfstream import NFStreamer

import store
from nfs_features import nfstream_to_cic
from risk_engine import assess

load_dotenv()

TEXT_FIELDS = {"src_ip", "dst_ip", "application_name", "requested_server_name",
               "system_process_name"}
HIGH_CONFIDENCE_TOAST = 0.90
TOAST_COOLDOWN_S = 60


def needed_fields():
    fields = ["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "application_name",
              "requested_server_name", "bidirectional_first_seen_ms",
              "bidirectional_duration_ms", "bidirectional_packets", "bidirectional_bytes",
              "bidirectional_min_ps", "bidirectional_max_ps", "bidirectional_mean_ps",
              "bidirectional_stddev_ps"]
    for d in ("src2dst", "dst2src"):
        fields += [f"{d}_packets", f"{d}_bytes", f"{d}_max_ps", f"{d}_min_ps",
                   f"{d}_mean_ps", f"{d}_stddev_ps"]
    for d in ("bidirectional", "src2dst", "dst2src"):
        fields += [f"{d}_{s}_piat_ms" for s in ("mean", "stddev", "max", "min")]
    fields += [f"bidirectional_{f}_packets"
               for f in ("fin", "syn", "rst", "psh", "ack", "urg", "cwr", "ece")]
    return list(dict.fromkeys(fields))


FIELDS = needed_fields()


def local_addresses():
    addrs = set()
    for items in psutil.net_if_addrs().values():
        for a in items:
            if a.family.name in ("AF_INET", "AF_INET6"):
                addrs.add(a.address.split("%")[0])
    return addrs


def orient_flows(df, local_ips):
    """If the capture began mid-connection, the server looks like the sender.
    Swap such flows so the local machine is the 'forward' side, like in training."""
    swap = (
        ~(df["src_ip"].isin(local_ips))
        & df["dst_ip"].isin(local_ips)
        & (df["dst_port"] >= 49152)
        & (df["src_port"] < 49152)
    )
    if not swap.any():
        return df
    df = df.copy()
    orig = df.loc[swap].copy()
    for col in [c for c in df.columns if c.startswith("src2dst_")]:
        other = "dst2src_" + col[len("src2dst_"):]
        if other in df.columns:
            df.loc[swap, col] = orig[other].values
            df.loc[swap, other] = orig[col].values
    for a, b in (("src_ip", "dst_ip"), ("src_port", "dst_port")):
        df.loc[swap, a] = orig[b].values
        df.loc[swap, b] = orig[a].values
    return df


def notify(title, msg):
    try:
        from winotify import Notification, audio

        toast = Notification(app_id="NetPulse", title=title, msg=msg, duration="short")
        toast.set_audio(audio.Default, loop=False)
        toast.show()
    except Exception as exc:
        print("(toast not shown:", type(exc).__name__, ")")


def maybe_notify(out, last_sent):
    hot = out[(out["risk"] == "High") & (out["confidence"] >= HIGH_CONFIDENCE_TOAST)]
    for _, r in hot.iterrows():
        target = r["server_name"] or r["dst_ip"]
        key = (r["predicted"], target)
        if time.time() - last_sent.get(key, 0) < TOAST_COOLDOWN_S:
            continue
        last_sent[key] = time.time()
        who = r["process"] or r["application"]
        notify(
            f"NetPulse: HIGH risk - {r['predicted']}",
            f"{who} -> {target}:{int(r['dst_port'])} ({r['confidence']:.0%} confidence)",
        )


def process_batch(rows, rf, iso, local_ips, last_sent):
    flows = pd.DataFrame(rows)
    numeric = [c for c in flows.columns if c not in TEXT_FIELDS]
    flows[numeric] = flows[numeric].apply(pd.to_numeric, errors="coerce")
    flows = flows[flows["protocol"].isin([6, 17])].reset_index(drop=True)  # TCP/UDP
    if flows.empty:
        return
    flows = orient_flows(flows, local_ips)

    feats = nfstream_to_cic(flows)[rf["features"]]
    feats = feats.replace([np.inf, -np.inf], np.nan).fillna(0)
    res = assess(feats, rf, iso)

    out = pd.DataFrame(
        {
            "ts": time.time(),
            "src_ip": flows["src_ip"],
            "dst_ip": flows["dst_ip"],
            "src_port": flows["src_port"],
            "dst_port": flows["dst_port"],
            "protocol": flows["protocol"],
            "application": flows["application_name"],
            "server_name": flows["requested_server_name"].fillna(""),
            "process": flows["system_process_name"].fillna(""),
            "start_ms": flows["bidirectional_first_seen_ms"],
            "duration_ms": flows["bidirectional_duration_ms"],
            "packets": flows["bidirectional_packets"],
            "upload_bytes": flows["src2dst_bytes"],
            "download_bytes": flows["dst2src_bytes"],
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
    store.insert_flows(out)
    counts = out["risk"].value_counts()
    print(
        f"{time.strftime('%H:%M:%S')}  {len(out)} flows  "
        f"High {counts.get('High', 0)}  Medium {counts.get('Medium', 0)}  "
        f"Low {counts.get('Low', 0)}"
    )
    maybe_notify(out, last_sent)


def heartbeat(iface, stop):
    while not stop.is_set():
        store.set_status("heartbeat", time.time())
        store.set_status("interface", iface)
        stop.wait(5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("interface", nargs="?", default=os.getenv("NETPULSE_IFACE"))
    parser.add_argument("--no-visibility", action="store_true",
                        help="do not ask Windows which program owns each connection")
    parser.add_argument("--generic", action="store_true",
                        help="ignore the personal baseline")
    args = parser.parse_args()
    if not args.interface:
        raise SystemExit('Give the adapter description, e.g. "Intel(R) Wireless-AC 9560"')

    models = Path(__file__).resolve().parent.parent / "models"
    rf = joblib.load(models / "rf_nfs.joblib")
    personal = models / "isolation_forest_personal.joblib"
    if personal.exists() and not args.generic:
        iso = joblib.load(personal)
        print("Anomaly baseline: PERSONAL (learned from your own traffic)")
    else:
        iso = joblib.load(models / "isolation_forest_nfs.joblib")
        print("Anomaly baseline: generic (2017 dataset)")
    store.init_db()
    local_ips = local_addresses()
    last_sent = {}

    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(args.interface, stop), daemon=True).start()

    streamer = NFStreamer(
        source=args.interface,
        statistical_analysis=True,
        idle_timeout=5,
        active_timeout=15,
        system_visibility_mode=0 if args.no_visibility else 1,
    )
    print("NetPulse monitor running on:", args.interface)
    print("Browse normally. Press Ctrl+C to stop.\n")

    buffer, last_flush = [], time.time()
    try:
        for flow in streamer:
            row = {f: getattr(flow, f, None) for f in FIELDS}
            row["system_process_name"] = getattr(flow, "system_process_name", "") or ""
            buffer.append(row)
            if len(buffer) >= 25 or time.time() - last_flush >= 3:
                process_batch(buffer, rf, iso, local_ips, last_sent)
                buffer, last_flush = [], time.time()
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        if buffer:
            process_batch(buffer, rf, iso, local_ips, last_sent)
        stop.set()


if __name__ == "__main__":
    main()