import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from explanation import build_evidence, explain, explain_beacon, explain_privacy  # noqa: E402
from explain_features import load_stats, top_deviations  # noqa: E402
from nfs_features import nfstream_to_cic  # noqa: E402
from privacy_audit import privacy_risk, redact_text  # noqa: E402
from risk_engine import assess  # noqa: E402
from beacon_detector import beacon_evidence, find_beacons  # noqa: E402

RISK_COLORS = {"High": "#d9534f", "Medium": "#f0ad4e", "Low": "#5cb85c"}
RISK_ORDER = ["High", "Medium", "Low"]

st.set_page_config(page_title="NetPulse", layout="wide")


@st.cache_resource
def load_models():
    rf = joblib.load(ROOT / "models" / "rf_nfs.joblib")
    iso = joblib.load(ROOT / "models" / "isolation_forest_nfs.joblib")
    return rf, iso


def analyze_replay(n):
    rf, iso = load_models()
    df = pd.read_parquet(ROOT / "data" / "demo" / "replay_sample.parquet")
    if n < len(df):
        df = df.sample(n, random_state=7)
    df = df.reset_index(drop=True)
    res = assess(df[rf["features"]], rf, iso)
    out = pd.concat([df[rf["features"]], res], axis=1)
    out["true_label"] = df["Category"]
    return out


def analyze_pcap(path):
    rf, iso = load_models()
    csv = Path(tempfile.gettempdir()) / "netpulse_flows.csv"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "src" / "extract_flows.py"), str(path), str(csv)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-600:])
    flows = pd.read_csv(csv)
    flows = flows[flows["protocol"].isin([6, 17])].reset_index(drop=True)  # TCP/UDP
    feats = nfstream_to_cic(flows)[rf["features"]]
    feats = feats.replace([np.inf, -np.inf], np.nan).fillna(0)
    res = assess(feats, rf, iso)
    out = pd.concat([feats, res], axis=1)
    out["application"] = flows["application_name"]
    out["dst_ip"] = flows["dst_ip"]  # shown here only, never sent to Gemini
    out["server_name"] = flows["requested_server_name"].fillna("")
    out["start_ms"] = flows["bidirectional_first_seen_ms"]
    out["upload_bytes"] = flows["src2dst_bytes"]
    out["true_label"] = "(unknown: real capture)"
    return out

def build_report(res, source, privacy):
    counts = res["risk"].value_counts()
    cats = res["predicted"].value_counts()
    lines = [
        "# NetPulse analysis report",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"Traffic source: {source}",
        "",
        "## Summary",
        f"- Flows analyzed: {len(res)}",
        f"- High risk: {int(counts.get('High', 0))}",
        f"- Medium risk: {int(counts.get('Medium', 0))}",
        f"- Low risk: {int(counts.get('Low', 0))}",
        "",
        "## Predicted traffic types",
    ]
    lines += [f"- {k}: {int(v)}" for k, v in cats.items()]
    if privacy:
        _, findings = privacy
        lines += ["", "## Log privacy scan", f"- Overall privacy risk: {privacy_risk(findings)}"]
        kinds = pd.Series([f.kind for f in findings]).value_counts()
        lines += [f"- {k}: {int(v)}" for k, v in kinds.items()]
    lines += [
        "",
        "## Method and limits",
        "- Flow features come from traffic metadata; encrypted contents are never inspected.",
        "- Risk levels combine a Random Forest classifier with an Isolation Forest anomaly detector.",
        "- Results are machine-learning estimates and can be wrong; known weak spots are Botnet and Infiltration.",
        "- Log scanning is rule-based and may flag items that are not sensitive.",
    ]
    return "\n".join(lines)


def page_overview():
    st.title("NetPulse")
    st.subheader("AI-powered network behavior sniffer and privacy auditor")
    st.write(
        "NetPulse studies **traffic metadata** (packet counts, sizes, timing, flags), "
        "classifies it with machine learning, flags unusual behavior, scans application "
        "logs for sensitive data, and explains findings in plain English."
    )
    st.markdown(
        "**Pipeline:** capture or replay traffic -> flow features -> Random Forest + "
        "Isolation Forest -> risk level -> privacy scan -> Gemini explanation (redacted "
        "evidence only) -> report"
    )
    st.warning(
        "Encrypted traffic cannot be read. NetPulse can show that behavior looks unusual, "
        "but it cannot prove what data was sent."
    )


def page_traffic():
    st.header("Traffic analysis and risk levels")
    source = st.radio(
        "Traffic source",
        ["Replay sample (labeled dataset flows)", "Upload a PCAP capture", "A saved capture"],
        horizontal=True,
    )
    try:
        if source.startswith("Replay"):
            n = st.slider("Flows to analyze", 500, 11000, 3000, step=500)
            if st.button("Analyze replay"):
                with st.spinner("Scoring flows..."):
                    st.session_state.results = analyze_replay(n)
                    st.session_state.source = "Replay of dataset flows (not live traffic)"
        elif source.startswith("Upload"):
            up = st.file_uploader("PCAP or PCAPNG file", type=["pcap", "pcapng"])
            if up is not None and st.button("Analyze capture"):
                tmp = Path(tempfile.gettempdir()) / ("upload_" + up.name)
                tmp.write_bytes(up.getvalue())
                with st.spinner("Extracting flows and scoring..."):
                    st.session_state.results = analyze_pcap(tmp)
                    st.session_state.source = f"Uploaded capture: {up.name}"
        else:
            files = sorted((ROOT / "data" / "captures").glob("*.pcap*"))
            if not files:
                st.info("No captures found in data/captures.")
            else:
                choice = st.selectbox("Capture file", files, format_func=lambda p: p.name)
                if st.button("Analyze saved capture"):
                    with st.spinner("Extracting flows and scoring..."):
                        st.session_state.results = analyze_pcap(choice)
                        st.session_state.source = f"Saved capture: {choice.name}"
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")

    res = st.session_state.get("results")
    if res is None:
        st.info("Choose a source and press the analyze button.")
        return

    st.caption(st.session_state.source)
    counts = res["risk"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Flows analyzed", len(res))
    c2.metric("High risk", int(counts.get("High", 0)))
    c3.metric("Medium risk", int(counts.get("Medium", 0)))
    c4.metric("Low risk", int(counts.get("Low", 0)))

    left, right = st.columns(2)
    risk_df = pd.DataFrame(
        {"risk": RISK_ORDER, "flows": [int(counts.get(k, 0)) for k in RISK_ORDER]}
    )
    left.plotly_chart(
        px.bar(risk_df, x="risk", y="flows", color="risk", color_discrete_map=RISK_COLORS,
               title="Flows by risk level")
    )
    pred_df = res["predicted"].value_counts().rename_axis("category").reset_index(name="flows")
    right.plotly_chart(px.pie(pred_df, names="category", values="flows", title="Predicted traffic types"))

    flagged = res[res["risk"] != "Low"].copy()
    flagged["_order"] = flagged["risk"].map({"High": 0, "Medium": 1})
    flagged = flagged.sort_values(["_order", "confidence"], ascending=[True, False]).drop(columns="_order")

    if len(flagged):
        group_cols = [c for c in ["risk", "predicted", "Destination Port", "application"]
                      if c in flagged.columns]
        incidents = (
            flagged.groupby(group_cols, dropna=False)
            .agg(flows=("confidence", "size"), avg_confidence=("confidence", "mean"))
            .reset_index()
            .sort_values("flows", ascending=False)
        )
        incidents["avg_confidence"] = incidents["avg_confidence"].round(2)
        st.subheader(f"Incidents ({len(incidents)} groups)")
        st.caption("Flagged flows grouped by risk, predicted type, port and application, "
                   "so one pattern becomes one alert instead of hundreds.")
        st.dataframe(incidents.head(100))

    st.subheader(f"Flagged flows ({len(flagged)})")
    cols = [c for c in ["risk", "predicted", "confidence", "reason", "Destination Port",
                        "application", "dst_ip", "true_label"] if c in flagged.columns]
    st.dataframe(flagged[cols].head(500))

    if len(flagged):
        st.subheader("Explain a flagged flow")
        ids = list(flagged.index[:200])
        pick = st.selectbox(
            "Flow", ids,
            format_func=lambda i: f"#{i}: {flagged.loc[i, 'risk']} - {flagged.loc[i, 'predicted']} "
                                  f"(port {int(flagged.loc[i, 'Destination Port'])})",
        )
        if st.button("Explain with AI"):
            ev = build_evidence(res.loc[pick], res.loc[pick])
            devs = top_deviations(res.loc[pick], load_stats())
            ev["most_unusual_features"] = "; ".join(
                f"{d['feature']} is {d['direction']} than usual" for d in devs
            )
            with st.spinner("Writing explanation..."):
                out = explain(ev)
            st.write(out["text"])
            st.caption(f"Source: {out['source']}. Only the evidence below was used; no IP addresses are sent.")
            with st.expander("Why was this flow flagged? Most unusual features"):
                st.dataframe(pd.DataFrame(devs))
            with st.expander("Evidence used"):
                st.json(ev)


def page_live():
    st.header("Live replay monitor")
    st.warning(
        "This is a REPLAY of labeled dataset flows, not live capture. The sample contains "
        "about one third attacks, far more than real networks, so real-world precision "
        "would be lower."
    )
    if "live_df" not in st.session_state:
        with st.spinner("Preparing flows..."):
            df = analyze_replay(20000).sample(frac=1, random_state=11).reset_index(drop=True)
        st.session_state.live_df = df
        st.session_state.live_pos = 0
        st.session_state.live_hist = []
        st.session_state.live_run = False

    speed = st.slider("Flows per second", 5, 100, 25)
    b1, b2, b3 = st.columns(3)
    if b1.button("Start"):
        st.session_state.live_run = True
    if b2.button("Pause"):
        st.session_state.live_run = False
    if b3.button("Reset"):
        st.session_state.live_pos = 0
        st.session_state.live_hist = []
        st.session_state.live_run = False

    run_every = "1s" if st.session_state.live_run else None

    @st.fragment(run_every=run_every)
    def monitor():
        df = st.session_state.live_df
        if st.session_state.live_run and st.session_state.live_pos < len(df):
            start = st.session_state.live_pos
            end = min(start + speed, len(df))
            tick = df.iloc[start:end]
            st.session_state.live_pos = end
            st.session_state.live_hist.append(
                {"second": len(st.session_state.live_hist) + 1,
                 **{k: int((tick["risk"] == k).sum()) for k in RISK_ORDER}}
            )
            if end >= len(df):
                st.session_state.live_run = False
                st.rerun()

        seen = df.iloc[: st.session_state.live_pos]
        counts = seen["risk"].value_counts()
        alerts_all = seen[seen["risk"] != "Low"]
        real = (alerts_all["true_label"] != "Benign").mean() if len(alerts_all) else 0.0

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Flows seen", len(seen))
        c2.metric("High", int(counts.get("High", 0)))
        c3.metric("Medium", int(counts.get("Medium", 0)))
        c4.metric("Low", int(counts.get("Low", 0)))
        c5.metric("Alerts that were real attacks", f"{real:.0%}")

        hist = pd.DataFrame(st.session_state.live_hist).tail(60)
        if len(hist):
            long = hist.melt(id_vars="second", value_vars=RISK_ORDER,
                             var_name="risk", value_name="flows")
            st.plotly_chart(
                px.bar(long, x="second", y="flows", color="risk",
                       color_discrete_map=RISK_COLORS, title="Flows per second by risk level")
            )
        st.subheader("Latest alerts")
        latest = alerts_all.tail(10).iloc[::-1]
        if len(latest):
            st.dataframe(latest[["risk", "predicted", "confidence",
                                 "Destination Port", "true_label"]])
        else:
            st.caption("No alerts yet. Press Start.")

    monitor()


def page_models():
    st.header("Model comparison")
    csv = ROOT / "reports" / "model_comparison.csv"
    if csv.exists():
        st.dataframe(pd.read_csv(csv))
    for name, title in [("model_comparison.png", "Comparison chart"),
                        ("risk_levels.png", "Risk level by true traffic type"),
                        ("feature_importance_rf_nfs.png", "Most important features (NFStream-compatible model)"),
                        ("confusion_matrix_rf_nfs.png", "Confusion matrix (NFStream-compatible model)")]:
        path = ROOT / "reports" / name
        if path.exists():
            st.subheader(title)
            st.image(str(path))


def page_privacy():
    st.header("Privacy auditor")
    st.caption("Everything on this page stays on your computer. Findings show masked previews only.")
    sample = ROOT / "data" / "sample_logs" / "app.log"
    default = sample.read_text(encoding="utf-8") if sample.exists() else ""
    up = st.file_uploader("Upload a log file (.log or .txt)", type=["log", "txt"])
    text = up.getvalue().decode("utf-8", errors="replace") if up else default
    text = st.text_area("Log text to scan", text, height=220)

    if st.button("Scan log"):
        st.session_state.privacy = redact_text(text)

    privacy = st.session_state.get("privacy")
    if privacy is None:
        return
    redacted, findings = privacy
    st.metric("Overall privacy risk", privacy_risk(findings))
    if findings:
        st.dataframe(pd.DataFrame(
            [{"line": f.line, "type": f.kind, "severity": f.severity, "masked preview": f.preview}
             for f in findings]
        ))
    st.subheader("Redacted log (safe to share)")
    st.code(redacted)
    st.download_button("Download redacted log", redacted, file_name="redacted.log")
    if st.button("Explain with AI"):
        with st.spinner("Writing explanation..."):
            out = explain_privacy(findings)
        st.write(out["text"])
        st.caption(f"Source: {out['source']}. Only item types and counts were used.")


def page_reports():
    st.header("Reports")
    res = st.session_state.get("results")
    if res is None:
        st.info("Run an analysis on the Traffic analysis page first.")
        return
    report = build_report(res, st.session_state.source, st.session_state.get("privacy"))
    st.markdown(report)
    st.download_button("Download report (Markdown)", report, file_name="netpulse_report.md")
    flagged = res[res["risk"] != "Low"]
    st.download_button("Download flagged flows (CSV)", flagged.to_csv(index=False),
                       file_name="flagged_flows.csv")


def page_background():
    st.header("Background behavior")
    st.write(
        "Looks for **regular, repeating connections** to the same outside server, which can "
        "indicate background communication. This needs a real capture with timestamps."
    )
    res = st.session_state.get("results")
    if res is None or "start_ms" not in res.columns:
        st.info("On the Traffic analysis page, analyze a saved or uploaded capture first.")
        return
    beacons = find_beacons(res)
    if beacons.empty:
        st.success("No regular repeating connections to external servers were found.")
        return
    st.warning(
        f"{len(beacons)} destination(s) are contacted at regular intervals. Many normal "
        "programs do this (updates, sync, keep-alives). Check whether each one is expected."
    )
    st.dataframe(beacons)
    pick = st.selectbox(
        "Destination to explain",
        list(beacons.index),
        format_func=lambda i: f"{beacons.loc[i, 'target']} (port {beacons.loc[i, 'Destination Port']}, "
                              f"{beacons.loc[i, 'connections']} connections)",
    )
    if st.button("Explain this pattern"):
        ev = beacon_evidence(beacons.loc[pick])
        with st.spinner("Writing explanation..."):
            out = explain_beacon(ev)
        st.write(out["text"])
        st.caption(f"Source: {out['source']}. No IP address or host name was sent.")
        with st.expander("Evidence used"):
            st.json(ev)

PAGES = {
    "Overview": page_overview,
    "Traffic analysis": page_traffic,
    "Live replay monitor": page_live,
    "Background behavior": page_background,
    "Model comparison": page_models,
    "Privacy auditor": page_privacy,
    "Reports": page_reports,
}
choice = st.sidebar.radio("NetPulse", list(PAGES))
PAGES[choice]()