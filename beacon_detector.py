import ipaddress

import numpy as np
import pandas as pd

MIN_CONNECTIONS = 6      # need at least this many connections to judge a pattern
MAX_REGULARITY = 0.35    # gap variation (std / mean); lower = more regular


def _is_external(ip) -> bool:
    try:
        addr = ipaddress.ip_address(str(ip))
    except ValueError:
        return False
    return not (
        addr.is_private or addr.is_multicast or addr.is_loopback
        or addr.is_link_local or addr.is_reserved or addr.is_unspecified
    )


def find_beacons(flows: pd.DataFrame) -> pd.DataFrame:
    """Find external destinations contacted at regular intervals.

    flows needs the columns: dst_ip, server_name, application,
    Destination Port, start_ms, upload_bytes.
    """
    ext = flows[flows["dst_ip"].map(_is_external)].copy()
    if ext.empty:
        return pd.DataFrame()
    ext["target"] = ext["server_name"].fillna("").replace("", np.nan).fillna(ext["dst_ip"])

    rows = []
    for (target, port), g in ext.groupby(["target", "Destination Port"]):
        if len(g) < MIN_CONNECTIONS:
            continue
        secs = np.unique(np.round(g["start_ms"].to_numpy(dtype=float) / 1000.0))
        gaps = np.diff(secs)
        if len(gaps) < MIN_CONNECTIONS - 1 or gaps.mean() <= 0:
            continue
        regularity = float(gaps.std() / gaps.mean())
        if regularity > MAX_REGULARITY:
            continue
        rows.append(
            {
                "target": target,
                "application": g["application"].mode().iat[0],
                "Destination Port": int(port),
                "connections": len(g),
                "average_gap_seconds": round(float(gaps.mean()), 1),
                "regularity": round(regularity, 2),
                "average_upload_bytes": int(g["upload_bytes"].mean()),
                "total_upload_bytes": int(g["upload_bytes"].sum()),
                "minutes_observed": round(float(secs.max() - secs.min()) / 60, 1),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values("connections", ascending=False).reset_index(drop=True)


def _human(n) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def beacon_evidence(row) -> dict:
    """Evidence for Gemini. No IP address and no host name."""
    return {
        "risk_level": "Medium",
        "pattern": "repeated outbound connections to the same external destination",
        "application": row["application"],
        "destination_port": int(row["Destination Port"]),
        "connections_seen": int(row["connections"]),
        "average_gap_seconds": float(row["average_gap_seconds"]),
        "timing_regularity": f"{row['regularity']} (0 means perfectly regular)",
        "average_upload_per_connection": _human(row["average_upload_bytes"]),
        "total_uploaded": _human(row["total_upload_bytes"]),
        "minutes_observed": float(row["minutes_observed"]),
    }