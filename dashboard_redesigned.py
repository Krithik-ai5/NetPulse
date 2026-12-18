import html
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import psutil
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

import store  # noqa: E402
from beacon_detector import beacon_evidence, find_beacons  # noqa: E402
from explain_features import load_stats, top_deviations  # noqa: E402
from explanation import build_evidence, explain, explain_beacon, explain_privacy  # noqa: E402
from privacy_audit import privacy_risk, redact_text  # noqa: E402

st.set_page_config(page_title="NetPulse Command Center", layout="wide")

RISK_COLORS = {"High": "#ff4560", "Medium": "#ffb547", "Low": "#c8ff00"}
LOCAL_TZ = datetime.now().astimezone().tzinfo
TRUSTED_FILE = ROOT / "data" / "trusted.json"



st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Inter:wght@400;500;600;700;800;900&display=swap');
:root {
    --acid: #c8ff00;
    --red: #ff4560;
    --amber: #ffb547;
    --blue: #00aaff;
    --dark: #090d12;
    --panel: #111821;
    --panel-2: #151e29;
    --border: #25313e;
    --text: #edf2f7;
    --muted: #82909f;
}
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp {
    color: var(--text);
    background:
      radial-gradient(ellipse at 72% -12%, #c8ff0010, transparent 34%),
      radial-gradient(ellipse at 0% 45%, #00aaff0a, transparent 32%),
      linear-gradient(145deg, #090d12 0%, #0b1118 58%, #0a1017 100%);
}
.block-container { max-width: 1680px; padding-top: 1.35rem; padding-bottom: 3rem; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0c1219 0%, #0b1016 100%);
    border-right: 1px solid #202b36;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.25rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #9aa8b7; }
.np-brand { padding: 8px 8px 20px; border-bottom: 1px solid #202b36; margin-bottom: 18px; }
.np-brand-mark { color: var(--acid); font: 500 10px 'DM Mono', monospace; letter-spacing: 2.5px; }
.np-brand-name { color: #f4f7fa; font-size: 25px; font-weight: 900; letter-spacing: -1.3px; margin-top: 3px; }
.np-brand-name span { color: var(--acid); }
.np-brand-sub { color: #687787; font: 10px 'DM Mono', monospace; letter-spacing: 1.1px; margin-top: 3px; }
.np-nav-label { color: #647384; font: 10px 'DM Mono', monospace; letter-spacing: 2px; padding: 4px 8px 8px; }
[data-testid="stSidebar"] [data-testid="stRadio"] > div { gap: 5px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    border: 1px solid transparent; border-radius: 8px; padding: 9px 11px;
    background: transparent; transition: all .18s ease; margin: 0;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label p { color: #aab6c2; font-size: 12px; font-weight: 650; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: linear-gradient(90deg, #c8ff0018, #c8ff0005);
    border-color: #c8ff0045; box-shadow: inset 3px 0 0 var(--acid);
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p { color: var(--acid); }
[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child { display: none; }
.np-side-divider { height: 1px; background: #202b36; margin: 18px 0; }
.np-side-status { border: 1px solid #283541; border-radius: 9px; background: #101821; padding: 10px 12px; margin: 10px 0 6px; }
.np-side-status strong { display: block; color: #e9eff5; font-size: 11px; letter-spacing: .7px; }
.np-side-status small { display: block; color: #7f8d9b; font-size: 10px; margin-top: 4px; }
.np-side-dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 7px; }
.np-dot-on { background: var(--acid); box-shadow: 0 0 9px #c8ff0088; }
.np-dot-off { background: var(--red); box-shadow: 0 0 9px #ff456088; }
.np-topbar {
    display:flex; justify-content:space-between; align-items:center; gap:18px;
    padding: 17px 22px; margin: 0 0 25px; border:1px solid #263441;
    border-radius: 13px; background: linear-gradient(105deg,#151f29 0%,#101720 68%,#121a22 100%);
    box-shadow: 0 12px 35px #00000030; position:relative; overflow:hidden;
}
.np-topbar:after { content:''; position:absolute; right:-50px; top:-85px; width:230px; height:230px; border:1px solid #c8ff0018; border-radius:50%; box-shadow:0 0 0 22px #c8ff0007,0 0 0 46px #c8ff0004; }
.np-topbar-kicker { color:#82909e; font:10px 'DM Mono',monospace; letter-spacing:2.2px; }
.np-topbar-title { color:#f4f7fa; font-size:25px; font-weight:900; letter-spacing:-1.1px; margin-top:3px; }
.np-topbar-title span { color:var(--acid); }
.np-topbar-sub { color:#8c9aa8; font-size:11px; margin-top:4px; }
.np-topbar-status { z-index:1; display:flex; align-items:center; gap:9px; border:1px solid #34424e; border-radius:8px; padding:10px 13px; background:#0d141b; color:#e9f0f6; font:11px 'DM Mono',monospace; letter-spacing:1px; white-space:nowrap; }
.np-status-on { color:var(--acid); }
.np-status-off { color:var(--red); }
.np-page-head { margin: 4px 0 21px; }
.np-page-eyebrow { color:var(--acid); font:10px 'DM Mono',monospace; letter-spacing:2.1px; text-transform:uppercase; margin-bottom:7px; }
.np-page-title { color:#f3f6f9; font-size:29px; line-height:1.1; font-weight:850; letter-spacing:-1.1px; }
.np-page-desc { color:#8d9aa8; font-size:12px; margin-top:7px; max-width:900px; line-height:1.6; }
.np-live-strip { display:flex; justify-content:space-between; align-items:center; gap:12px; padding:11px 15px; border:1px solid #293744; border-radius:9px; background:#101821; margin:3px 0 18px; }
.np-live-strip span:first-child { color:#91a0ae; font:10px 'DM Mono',monospace; letter-spacing:1.6px; }
.np-live-strip strong { font:11px 'DM Mono',monospace; letter-spacing:1px; }
.np-card {
    background: linear-gradient(145deg, #17212b 0%, #111922 100%);
    border: 1px solid #293744; border-radius: 12px; padding: 17px 18px;
    min-height: 118px; position:relative; overflow:hidden; transition:all .2s ease;
}
.np-card:before { content:''; position:absolute; left:0; top:0; bottom:0; width:2px; background:var(--acid); opacity:.65; }
.np-card:hover { border-color:#627b2a; transform:translateY(-2px); box-shadow:0 10px 25px #00000030; }
.np-card .label { color:#81909e; font:10px 'DM Mono',monospace; letter-spacing:1.35px; }
.np-card .value { font-size:29px; line-height:1.2; font-weight:850; color:#f4f7fa; margin-top:8px; letter-spacing:-.8px; }
.np-card .sub { color:#7f8d9b; font-size:10px; margin-top:5px; }
.np-panel { background:linear-gradient(145deg,#141e28,#101720); border:1px solid #263541; border-radius:12px; padding:15px 17px; }
.np-alert { background:linear-gradient(100deg,#171f29,#121a23); border:1px solid #2a3743; border-left:3px solid var(--red); border-radius:9px; padding:13px 15px; margin:0 0 9px; }
.np-alert .meta { color:#82909e; font-size:10px; margin-top:6px; line-height:1.5; }
.stButton > button, .stDownloadButton > button {
    background:linear-gradient(135deg,#c8ff00 0%,#a9db00 100%); color:#10150a;
    border:1px solid #d5ff43; border-radius:7px; font-weight:800; font-size:12px;
    min-height:2.35rem; transition:all .18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover { background:#ddff69; color:#10150a; border-color:#e5ff8a; box-shadow:0 0 18px #c8ff0025; }
.stButton > button:focus, .stDownloadButton > button:focus { box-shadow:0 0 0 2px #c8ff0040; }
[data-testid="stMetric"] { background:#141e28; border:1px solid #293744; border-radius:10px; padding:13px 15px; }
[data-testid="stMetricLabel"] { color:#8b99a7; }
[data-testid="stMetricValue"] { color:#f2f6f9; }
[data-testid="stDataFrame"] { border:1px solid #293744; border-radius:9px; overflow:hidden; }
[data-testid="stPlotlyChart"] { background:linear-gradient(145deg,#121b24,#0f171f); border:1px solid #263541; border-radius:11px; padding:5px 7px 0; }
[data-testid="stTextInput"] input, [data-testid="stSelectbox"] > div, [data-testid="stTextArea"] textarea {
    background:#101821; border-color:#2b3946; color:#e7edf3; border-radius:7px;
}
[data-testid="stFileUploader"] { background:#111a23; border:1px dashed #3b4b59; border-radius:10px; padding:10px; }
[data-testid="stExpander"] { background:#111a23; border:1px solid #293744; border-radius:9px; }
.stAlert { border-radius:9px; }
small, .stCaption { color:#82909e; }
h1,h2,h3,h4 { color:#f1f5f8; letter-spacing:-.45px; }
hr { border-color:#25313e; }
footer { visibility:hidden; }
@media (max-width: 900px) {
  .np-topbar { align-items:flex-start; flex-direction:column; }
  .np-page-title { font-size:25px; }
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- helpers
def fmt_bytes(n) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def card(label, value, sub="", color="#e6edf7") -> str:
    safe_label = html.escape(str(label))
    safe_value = html.escape(str(value))
    safe_sub = html.escape(str(sub))
    safe_color = color if str(color).startswith("#") else "#e6edf7"
    return (
        f'<div class="np-card"><div class="label">{safe_label}</div>'
        f'<div class="value" style="color:{safe_color}">{safe_value}</div>'
        f'<div class="sub">{safe_sub}</div></div>'
    )


def page_header(eyebrow, title, description):
    st.markdown(
        '<div class="np-page-head">'
        f'<div class="np-page-eyebrow">{html.escape(eyebrow)}</div>'
        f'<div class="np-page-title">{html.escape(title)}</div>'
        f'<div class="np-page-desc">{html.escape(description)}</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def style_fig(fig, height=300):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=12, r=12, t=48, b=14),
        legend=dict(orientation="h", y=-0.2, font=dict(size=10, color="#aab6c2")),
        font=dict(family="Inter, sans-serif", size=11, color="#aab6c2"),
        title_font=dict(size=13, color="#eaf0f5"),
        xaxis=dict(gridcolor="#25313e", zerolinecolor="#25313e", linecolor="#25313e"),
        yaxis=dict(gridcolor="#25313e", zerolinecolor="#25313e", linecolor="#25313e"),
    )
    return fig


def load_flows(minutes):
    store.init_db()
    df = store.read_recent(minutes)
    if df.empty:
        return df
    df["time"] = (
        pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
    )
    df["process"] = df["process"].fillna("")
    df["server_name"] = df["server_name"].fillna("")
    df["program"] = df["process"].replace("", "(system / unknown)")
    df["target"] = df["server_name"].where(df["server_name"] != "", df["dst_ip"])
    return df


def monitor_state():
    hb = store.get_status("heartbeat")
    if not hb:
        return False, None
    age = time.time() - float(hb)
    return age < 15, age


def start_monitor(iface):
    log = open(ROOT / "data" / "monitor.log", "ab")
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "src" / "live_monitor.py"), iface],
        stdout=log, stderr=log, cwd=str(ROOT),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    store.set_status("monitor_pid", proc.pid)


def stop_monitor() -> bool:
    pid = store.get_status("monitor_pid")
    if not pid:
        return False
    try:
        proc = psutil.Process(int(pid))
        for child in proc.children(recursive=True):
            child.terminate()
        proc.terminate()
        store.set_status("heartbeat", 0)
        return True
    except psutil.NoSuchProcess:
        return False


def load_trusted():
    if TRUSTED_FILE.exists():
        return json.loads(TRUSTED_FILE.read_text())
    return []


def save_trusted(items):
    TRUSTED_FILE.parent.mkdir(exist_ok=True)
    TRUSTED_FILE.write_text(json.dumps(items))


def network_graph(df, top=14):
    def worst(s):
        return "High" if (s == "High").any() else ("Medium" if (s == "Medium").any() else "Low")

    g = (
        df.groupby("target")
        .agg(up=("upload_bytes", "sum"), down=("download_bytes", "sum"),
             risk=("risk", worst), program=("program", lambda s: s.mode().iat[0]))
        .reset_index()
    )
    g["total"] = g["up"] + g["down"]
    g = g.sort_values("total", ascending=False).head(top).reset_index(drop=True)
    n = len(g)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    g["x"], g["y"] = np.cos(angles), np.sin(angles)
    biggest = max(float(g["total"].max()), 1.0)

    fig = go.Figure()
    for _, r in g.iterrows():
        fig.add_trace(go.Scatter(
            x=[0, r["x"]], y=[0, r["y"]], mode="lines", hoverinfo="skip", showlegend=False,
            opacity=0.55, line=dict(width=1 + 7 * r["total"] / biggest, color=RISK_COLORS[r["risk"]]),
        ))
    labels = [t if len(t) <= 24 else t[:22] + ".." for t in g["target"]]
    fig.add_trace(go.Scatter(
        x=g["x"], y=g["y"], mode="markers+text", text=labels, textposition="top center",
        textfont=dict(size=10), showlegend=False, hoverinfo="text",
        hovertext=[f"{r['target']}<br>{r['program']}<br>{fmt_bytes(r['total'])} total"
                   for _, r in g.iterrows()],
        marker=dict(size=14 + 22 * g["total"] / biggest,
                    color=[RISK_COLORS[v] for v in g["risk"]],
                    line=dict(width=1, color="#0b1220")),
    ))
    fig.add_trace(go.Scatter(
        x=[0], y=[0], mode="markers+text", text=["This PC"], textposition="bottom center",
        marker=dict(size=34, color="#38bdf8"), showlegend=False, hoverinfo="skip",
    ))
    fig.update_xaxes(visible=False, range=[-1.6, 1.6])
    fig.update_yaxes(visible=False, range=[-1.5, 1.5])
    fig.update_layout(title="Who your PC talks to (line width = data, color = risk)")
    return style_fig(fig, 420)


def make_report(df, minutes):
    counts = df["risk"].value_counts()
    lines = [
        "# NetPulse incident report",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
        f"Window: last {minutes} minutes",
        "",
        "## Summary",
        f"- Flows analyzed: {len(df)}",
        f"- High risk: {int(counts.get('High', 0))}",
        f"- Medium risk: {int(counts.get('Medium', 0))}",
        f"- Low risk: {int(counts.get('Low', 0))}",
        "",
        "## Top programs by upload",
    ]
    top = df.groupby("program")["upload_bytes"].sum().sort_values(ascending=False).head(5)
    lines += [f"- {p}: {fmt_bytes(v)}" for p, v in top.items()]
    lines += ["", "## Latest alerts"]
    for r in df[df["risk"] != "Low"].tail(20).itertuples():
        lines.append(
            f"- {r.time:%H:%M:%S} {r.risk} {r.predicted} ({r.confidence:.0%}) - "
            f"{r.program} -> {r.target}:{int(r.dst_port)}"
        )
    lines += [
        "", "## Limits",
        "- Based on traffic metadata only; encrypted contents are never read.",
        "- Risk levels are machine-learning estimates and can be wrong.",
        "- Regular timing is common for normal background services.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- sidebar
store.init_db()
st.sidebar.markdown(
    '<div class="np-brand"><div class="np-brand-mark">NETWORK DEFENSE PLATFORM</div>'
    '<div class="np-brand-name">NET<span>PULSE</span></div>'
    '<div class="np-brand-sub">AI BEHAVIORAL SECURITY / SOC</div></div>',
    unsafe_allow_html=True,
)
st.sidebar.markdown('<div class="np-nav-label">WORKSPACES</div>', unsafe_allow_html=True)
page = st.sidebar.radio(
    "Navigation",
    ["Command Center", "Threat Intelligence", "Program Intelligence",
     "Background Behavior", "Privacy Auditor", "System Architecture"],
    label_visibility="collapsed",
    key="np_navigation",
)
st.sidebar.markdown('<div class="np-side-divider"></div>', unsafe_allow_html=True)
st.sidebar.markdown("### MONITOR CONTROLS")
minutes = st.sidebar.selectbox(
    "Time window", [5, 15, 30, 60, 180], index=1, key="minutes",
    format_func=lambda m: f"Last {m} min",
)
IS_CLOUD = (
    str(ROOT).replace("\\", "/").startswith("/mount/src/")
    or os.getenv("NETPULSE_CLOUD") == "1"
)

if IS_CLOUD:
    st.sidebar.text_input(
        "Network adapter",
        value="Unavailable — Cloud Environment",
        disabled=True,
    )
    st.sidebar.warning(
        "Live network capture is unavailable on Streamlit Cloud. "
        "Run NetPulse locally to monitor your laptop's network adapter."
    )
else:
    iface = st.sidebar.text_input(
        "Network adapter",
        os.getenv("NETPULSE_IFACE", ""),
    )

    b1, b2 = st.sidebar.columns(2)

    if b1.button("Start monitor"):
        pid = store.get_status("monitor_pid")
        running_now = monitor_state()[0] or bool(
            pid and psutil.pid_exists(int(pid))
        )

        if running_now:
            st.sidebar.info("Monitor is already running.")
        elif not iface:
            st.sidebar.error("Enter the adapter description first.")
        else:
            start_monitor(iface)
            st.sidebar.success("Starting... give it a few seconds.")

    if b2.button("Stop monitor"):
        if stop_monitor():
            st.sidebar.success("Monitor stopped.")
        else:
            st.sidebar.warning(
                "Not started from here. Stop it with Ctrl+C in its terminal."
            )
            personal = (ROOT / "models" / "isolation_forest_personal.joblib").exists()
st.sidebar.caption(
    "Baseline: " + ("PERSONAL (learned from your own traffic)" if personal
                    else "generic (2017 dataset)")
)

with st.sidebar.expander("Demo lab"):
    st.caption("Safe ways to trigger alerts while the monitor is running.")
    if st.button("Start simulated background leak (2.5 min)"):
        subprocess.Popen(
            [sys.executable, str(ROOT / "src" / "simulate_beacon.py")],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=str(ROOT),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        st.success("Started. Open 'Background behavior' in about 2 minutes.")
    attack = st.selectbox("Replay a dataset attack", ["PortScan", "DDoS", "Brute Force", "Web Attack"])
    if st.button("Replay attack"):
        from demo_lab import inject_attack

        added = inject_attack(attack)
        st.success(f"Added {added} replayed {attack} flows, marked REPLAY.")
    if st.button("Remove replayed flows"):
        from demo_lab import clear_replay

        clear_replay()
        st.success("Replayed flows removed.")
        
@st.fragment(run_every="3s")
def hero():
    running, _ = monitor_state()
    if running:
        status = '<span class="np-status-on">● SYSTEM MONITORING</span>'
    else:
        status = '<span class="np-status-off">● MONITOR OFFLINE</span>'
    st.markdown(
        '<div class="np-topbar">'
        '<div><div class="np-topbar-kicker">SECURITY OPERATIONS CENTER / LIVE TELEMETRY</div>'
        '<div class="np-topbar-title">NETPULSE <span>COMMAND</span></div>'
        '<div class="np-topbar-sub">Network behavior analysis · encrypted traffic metadata · privacy protection</div></div>'
        f'<div class="np-topbar-status">{status}</div>'
        '</div>',
        unsafe_allow_html=True,
    )


@st.fragment(run_every="3s")
def side_status():
    ok, age = monitor_state()
    if ok:
        st.markdown(
            f'<div class="np-side-status"><strong><span class="np-side-dot np-dot-on"></span>MONITOR ACTIVE</strong>'
            f'<small>Last heartbeat {age:.0f}s ago</small></div>', unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="np-side-status"><strong><span class="np-side-dot np-dot-off"></span>MONITOR STOPPED</strong>'
            '<small>Start capture to collect live flows</small></div>', unsafe_allow_html=True)


with st.sidebar:
    side_status()
hero()



# ---------------------------------------------------------------- Live
if page == "Command Center":
    page_header("01 / LIVE OPERATIONS", "Command Center",
                "A real-time view of network activity, machine-learning risk signals, and the programs communicating from this device.")

    @st.fragment(run_every="3s")
    def live_view():
        mins = st.session_state.get("minutes", 15)
        df = load_flows(mins)

        running, age = monitor_state()
        status_text = "SYSTEM ONLINE" if running else "MONITOR OFFLINE"
        status_color = "#c8ff00" if running else "#ff4560"
        heartbeat = f"LAST SIGNAL {age:.0f}s AGO" if age is not None else "NO HEARTBEAT"
        st.markdown(
            f'<div class="np-live-strip"><span>LIVE TELEMETRY / {heartbeat}</span>'
            f'<strong style="color:{status_color}">● {status_text}</strong></div>',
            unsafe_allow_html=True,
        )

        if df.empty:
            st.info("No traffic recorded. Start the monitor and browse to collect live flows.")
            return

        counts = df["risk"].value_counts()
        high = int(counts.get("High", 0))
        medium = int(counts.get("Medium", 0))
        low = int(counts.get("Low", 0))
        total_upload = df["upload_bytes"].sum()
        total_download = df["download_bytes"].sum()

        # TOP SECURITY METRICS
        st.caption("LIVE TELEMETRY  /  LAST {} MINUTES".format(mins))
        c1, c2, c3, c4 = st.columns(4)

        c1.markdown(card("TOTAL NETWORK FLOWS", f"{len(df):,}",
                         "Connections observed"), unsafe_allow_html=True)
        c2.markdown(card("HIGH RISK EVENTS", high,
                         "Requires investigation", "#ff5c70"), unsafe_allow_html=True)
        c3.markdown(card("MEDIUM RISK EVENTS", medium,
                         "Unusual behaviour", "#ffbd4a"), unsafe_allow_html=True)
        c4.markdown(card("ACTIVE PROGRAMS", df["program"].nunique(),
                         "Programs using network"), unsafe_allow_html=True)

        st.write("")

        # MAIN ANALYTICS
        st.markdown("### THREAT ACTIVITY & TRAFFIC INTELLIGENCE")
        left, right = st.columns([1.15, 1])

        bins = df["time"].dt.floor("30s")
        rt = (
            pd.crosstab(bins, df["risk"])
            .reindex(columns=["Low", "Medium", "High"], fill_value=0)
            .reset_index()
        )
        rt = rt.melt(id_vars="time", var_name="risk", value_name="flows")

        fig = px.bar(
            rt, x="time", y="flows", color="risk",
            color_discrete_map=RISK_COLORS,
            title="Network activity by risk level",
        )
        fig.update_layout(barmode="stack")
        left.plotly_chart(style_fig(fig, 340), use_container_width=True,
                          key="live_timeline")

        vol = (
            df.groupby(bins)[["upload_bytes", "download_bytes"]]
            .sum().div(1024).reset_index()
        )
        vol = vol.melt(id_vars="time", var_name="direction", value_name="KB")

        fig = px.area(
            vol, x="time", y="KB", color="direction",
            title="Network bandwidth utilisation",
            color_discrete_map={
                "upload_bytes": "#a78bfa",
                "download_bytes": "#38d9ff",
            },
        )
        right.plotly_chart(style_fig(fig, 340), use_container_width=True,
                           key="live_volume")

        # LOWER INTELLIGENCE PANELS
        st.markdown("### NETWORK VISIBILITY / DESTINATION MAP")
        left, right = st.columns([1.15, 1])

        prog = (
            df.groupby("program")["upload_bytes"].sum()
            .div(1024).sort_values(ascending=True)
            .tail(8).reset_index(name="Uploaded KB")
        )

        fig = px.bar(
            prog, x="Uploaded KB", y="program", orientation="h",
            title="Top programs by upload activity",
            color_discrete_sequence=["#38d9ff"],
        )
        left.plotly_chart(style_fig(fig, 370), use_container_width=True,
                          key="live_programs")

        right.plotly_chart(
            network_graph(df), use_container_width=True,
            key="live_graph",
        )

        # RECENT ACTIVITY FEED
        st.markdown("### RECENT NETWORK ACTIVITY / EVENT STREAM")
        recent = df.sort_values("time", ascending=False).head(12).copy()

        recent["time"] = recent["time"].dt.strftime("%H:%M:%S")
        recent_view = recent[
            ["time", "risk", "program", "target", "dst_port",
             "predicted", "confidence"]
        ].rename(columns={
            "time": "TIME",
            "risk": "RISK",
            "program": "PROGRAM",
            "target": "DESTINATION",
            "dst_port": "PORT",
            "predicted": "ML CLASSIFICATION",
            "confidence": "CONFIDENCE",
        })

        st.dataframe(recent_view, use_container_width=True, hide_index=True)

        st.caption(
            "Traffic volume: {} uploaded Â· {} downloaded. "
            "Risk scores are ML estimates, not proof of data leakage."
            .format(fmt_bytes(total_upload), fmt_bytes(total_download))
        )

    live_view()


# ---------------------------------------------------------------- Alerts
elif page == "Threat Intelligence":
    page_header("02 / INCIDENT RESPONSE", "Threat Intelligence",
                "Review unusual flows, inspect the evidence behind each risk score, and generate an incident report.")
    st.button("Refresh", key="refresh_alerts")
    adf = load_flows(minutes)
    alerts = adf[adf["risk"] != "Low"].copy() if not adf.empty else adf
    if not adf.empty:
        risk_counts = adf["risk"].value_counts()
        q1, q2, q3, q4 = st.columns(4)
        q1.markdown(card("FLOWS REVIEWED", f"{len(adf):,}", f"Last {minutes} minutes"), unsafe_allow_html=True)
        q2.markdown(card("HIGH RISK", int(risk_counts.get("High", 0)), "Priority review", "#ff4560"), unsafe_allow_html=True)
        q3.markdown(card("MEDIUM RISK", int(risk_counts.get("Medium", 0)), "Unusual behavior", "#ffb547"), unsafe_allow_html=True)
        q4.markdown(card("LOW RISK", int(risk_counts.get("Low", 0)), "No current risk flag", "#c8ff00"), unsafe_allow_html=True)
    if adf.empty or alerts.empty:
        st.success("No Medium or High alerts in this time window.")
    else:
        alerts["rank"] = alerts["risk"].map({"High": 0, "Medium": 1})
        alerts = alerts.sort_values(["rank", "time"], ascending=[True, False])
        st.caption(f"{len(alerts)} alerts in the last {minutes} minutes (High first, newest first)")
        for r in alerts.head(30).itertuples():
            color = RISK_COLORS[r.risk]
            if r.predicted == "Benign":
                title = "Unusual for this PC (attack classifier says normal)"
            else:
                title = f"{r.predicted} ({r.confidence:.0%} confidence)"
            st.markdown(
                f'<div class="np-alert" style="border-color:{color}">'
                f'<b style="color:{color}">{r.risk}</b> &nbsp; {html.escape(title)}'
                f'<div class="meta">{r.time:%H:%M:%S} &middot; {html.escape(r.program)} &rarr; '
                f"{html.escape(str(r.target))}:{int(r.dst_port)} &middot; {html.escape(r.reason)}</div></div>",
                unsafe_allow_html=True,
            )
        st.subheader("Incident investigation")
        ids = list(alerts.head(100).index)
        pick = st.selectbox(
            "Alert", ids,
            format_func=lambda i: f"{alerts.loc[i, 'time']:%H:%M:%S} {alerts.loc[i, 'risk']} - "
                                  f"{alerts.loc[i, 'program']} -> {alerts.loc[i, 'target']}",
        )
        if st.button("Explain with AI", key="explain_alert"):
            row = alerts.loc[pick]
            feats = pd.Series(json.loads(row["features"]))
            ev = build_evidence(feats, row)
            devs = top_deviations(feats, load_stats())
            ev["most_unusual_features"] = "; ".join(
                f"{d['feature']} is {d['direction']} than usual" for d in devs
            )
            with st.spinner("Writing explanation..."):
                out = explain(ev)
            st.write(out["text"])
            st.caption(f"Source: {out['source']}. Only the evidence below was used; no IP addresses "
                       "or server names are sent.")
            with st.expander("Most unusual features"):
                st.dataframe(pd.DataFrame(devs))
            with st.expander("Evidence used"):
                st.json(ev)
    if not adf.empty:
        st.download_button("Download incident report (Markdown)", make_report(adf, minutes),
                           file_name="netpulse_report.md")

# ---------------------------------------------------------------- Programs
elif page == "Program Intelligence":
    page_header("03 / APPLICATION VISIBILITY", "Program Intelligence",
                "Understand which applications communicate, which destinations they contact, and how much data they upload or download.")
    pdf = load_flows(minutes)
    if pdf.empty:
        st.info("No traffic recorded in this window.")
    else:
        score = (
            pdf.groupby("program")
            .agg(flows=("risk", "size"), destinations=("target", "nunique"),
                 up=("upload_bytes", "sum"), down=("download_bytes", "sum"),
                 alerts=("risk", lambda s: int((s != "Low").sum())))
            .reset_index()
        )
        score["upload_share"] = (score["up"] / (score["up"] + score["down"]).clip(lower=1)).round(2)
        score = score.sort_values("up", ascending=False)
        p1, p2, p3, p4 = st.columns(4)
        p1.markdown(card("ACTIVE PROGRAMS", score["program"].nunique(), "Observed in selected window"), unsafe_allow_html=True)
        p2.markdown(card("DESTINATIONS", int(pdf["target"].nunique()), "Unique remote endpoints"), unsafe_allow_html=True)
        p3.markdown(card("TOTAL UPLOAD", fmt_bytes(pdf["upload_bytes"].sum()), "Observed upload volume", "#00aaff"), unsafe_allow_html=True)
        p4.markdown(card("TOTAL DOWNLOAD", fmt_bytes(pdf["download_bytes"].sum()), "Observed download volume", "#c8ff00"), unsafe_allow_html=True)
        score["uploaded"] = score["up"].map(fmt_bytes)
        score["downloaded"] = score["down"].map(fmt_bytes)
        st.subheader("Application activity scorecard")
        st.caption("Upload share = uploaded / (uploaded + downloaded). Browsers usually download far "
                   "more than they upload; a high share is worth a look, not proof of a problem.")
        st.dataframe(score[["program", "flows", "destinations", "uploaded", "downloaded",
                            "upload_share", "alerts"]])

# ---------------------------------------------------------------- Background
elif page == "Background Behavior":
    page_header("04 / REPEATING CONNECTIONS", "Background Behavior",
                "Surface regularly repeating outbound connections that may deserve review. Repetition alone is not proof of a leak.")
    st.write(
        "Finds destinations contacted at **regular intervals**. Many normal services do this "
        "(updates, sync, telemetry), so this is a prompt to check, never proof of a leak."
    )
    window = st.selectbox("Look back", [30, 60, 180], index=1, key="bg_window",
                          format_func=lambda m: f"Last {m} min")
    bdf = load_flows(window)
    if bdf.empty:
        st.info("No traffic recorded in this window.")
    else:
        beacons = find_beacons(bdf.rename(columns={"dst_port": "Destination Port"}))
        trusted = load_trusted()
        if not beacons.empty:
            beacons = beacons[~beacons["target"].isin(trusted)].reset_index(drop=True)
        if beacons.empty:
            st.success("No untrusted regular repeating connections found.")
        else:
            def program_for(row):
                m = bdf[((bdf["target"] == row["target"]) & (bdf["dst_port"] == row["Destination Port"])
                         & (bdf["process"] != ""))]
                return m["process"].mode().iat[0] if len(m) else "(unknown)"

            beacons.insert(1, "program", beacons.apply(program_for, axis=1))
            st.warning(f"{len(beacons)} destination(s) contacted at regular intervals.")
            st.dataframe(beacons)
            pick = st.selectbox(
                "Destination to explain", list(beacons.index), key="bg_pick",
                format_func=lambda i: f"{beacons.loc[i, 'program']} -> {beacons.loc[i, 'target']} "
                                      f"({beacons.loc[i, 'connections']} connections)",
            )
            if st.button("Explain this pattern"):
                ev = beacon_evidence(beacons.loc[pick])
                with st.spinner("Writing explanation..."):
                    out = explain_beacon(ev)
                st.write(out["text"])
                st.caption(f"Source: {out['source']}. No IP address or host name was sent.")
            to_trust = st.multiselect("Mark as expected (trusted)", list(beacons["target"]))
            if st.button("Trust selected") and to_trust:
                save_trusted(sorted(set(load_trusted()) | set(to_trust)))
                st.rerun()
    if load_trusted():
        st.caption(f"{len(load_trusted())} trusted destination(s) are hidden from this list.")
        if st.button("Clear trusted list"):
            save_trusted([])
            st.rerun()

# ---------------------------------------------------------------- Privacy
elif page == "Privacy Auditor":
    page_header("05 / DATA EXPOSURE REVIEW", "Privacy Auditor",
                "Scan application logs for sensitive values, inspect masked findings, and export a safer redacted copy.")
    st.caption("Everything here stays on your computer. Findings show masked previews only.")
    sample = ROOT / "data" / "sample_logs" / "app.log"
    default = sample.read_text(encoding="utf-8") if sample.exists() else ""
    up = st.file_uploader("Upload a log file (.log or .txt)", type=["log", "txt"])
    text = up.getvalue().decode("utf-8", errors="replace") if up else default
    text = st.text_area("Log text to scan", text, height=200)
    if st.button("Scan log"):
        st.session_state.privacy = redact_text(text)
    privacy = st.session_state.get("privacy")
    if privacy is not None:
        redacted, findings = privacy
        st.metric("Overall privacy risk", privacy_risk(findings))
        if findings:
            st.dataframe(pd.DataFrame(
                [{"line": f.line, "type": f.kind, "severity": f.severity, "masked preview": f.preview}
                 for f in findings]))
        st.subheader("Redacted log (safe to share)")
        st.code(redacted)
        st.download_button("Download redacted log", redacted, file_name="redacted.log")
        if st.button("Explain with AI", key="explain_priv"):
            with st.spinner("Writing explanation..."):
                out = explain_privacy(findings)
            st.write(out["text"])
            st.caption(f"Source: {out['source']}. Only item types and counts were used.")

# ---------------------------------------------------------------- About
elif page == "System Architecture":
    page_header("06 / UNDER THE HOOD", "System Architecture",
                "A transparent view of the capture pipeline, machine-learning components, privacy workflow, and known limitations.")
    st.subheader("How NetPulse works")
    st.markdown(
        "1. **Capture**: live traffic is grouped into flows (NFStream), with the program that owns each connection.\n"
        "2. **Classify**: a Random Forest recognizes known attack patterns from packet-size, timing and flag statistics.\n"
        "3. **Spot the unusual**: an Isolation Forest learned from *your* normal traffic flags what does not fit.\n"
        "4. **Watch timing**: a beacon detector finds regular repeating connections to outside servers.\n"
        "5. **Explain**: Gemini describes findings in plain English, using redacted evidence only.\n"
        "6. **Audit logs**: a rule-based scanner finds personal data in application logs and redacts it."
    )
    st.subheader("Honest limits")
    st.markdown(
        "- Encrypted contents are never visible: NetPulse can say *which program, where to, how much, how regularly*, not *what*.\n"
        "- Models were trained on 2017 lab data; a personal baseline reduces false alarms but is not a guarantee.\n"
        "- Weak spots measured on test data: Botnet and Infiltration detection.\n"
        "- Regular timing is also normal for many system services."
    )
    csv = ROOT / "reports" / "model_comparison.csv"
    if csv.exists():
        st.subheader("Model comparison (test set)")
        st.dataframe(pd.read_csv(csv))
    img = ROOT / "reports" / "risk_levels.png"
    if img.exists():
        st.image(str(img))
