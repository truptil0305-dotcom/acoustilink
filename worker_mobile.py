"""
AcoustiLink — WORKER PERSONAL PHONE LIVE DISPLAY
Run on Laptop 2 (Acoustic Receiver Gateway):
    streamlit run worker_mobile.py --server.address 0.0.0.0 --server.port 8504

Workers & Judges scan the QR code on Laptop 2 to open this mobile-optimized screen on their
personal phones. Auto-refreshes every 2 seconds with zero manual clicks!
"""

import pandas as pd
import streamlit as st

from acoustilink.live_feed import (
    DEFAULT_LIVE_FEED_PATH,
    acknowledge_latest_alert,
    load_live_alerts,
)

st.set_page_config(
    page_title="AcoustiLink | Worker Mobile Alerts",
    page_icon="📱",
    layout="centered",
    initial_sidebar_state="collapsed",
)

MOBILE_CSS = """
<style>
    .stApp { background-color: #0b0f17; color: #e2e8f0; }
    .block-container { padding-top: 0.7rem; padding-bottom: 1.4rem; max-width: 540px; }
    .mob-hdr {
        display: flex; justify-content: space-between; align-items: center;
        background: #111824; border: 1px solid #1f2a3d; border-radius: 8px;
        padding: 10px 14px; margin-bottom: 10px;
    }
    .mob-brand { font-weight: 800; letter-spacing: 0.12em; color: #f8fafc; font-size: 1.0rem; }
    .mob-live { color: #22c55e; font-size: 0.75rem; font-family: monospace; font-weight: 700; }
    .alarm-box {
        border-radius: 10px; padding: 16px; margin-bottom: 12px; text-align: center;
    }
    .alarm-crit {
        background: linear-gradient(135deg, rgba(239,68,68,0.22), rgba(153,27,27,0.35));
        border: 2px solid #ef4444;
    }
    .alarm-ok {
        background: linear-gradient(135deg, rgba(34,197,94,0.16), rgba(21,128,61,0.25));
        border: 2px solid #22c55e;
    }
    .alarm-wait {
        background: #111824; border: 1px dashed #38bdf8;
    }
    .alarm-title { font-size: 1.25rem; font-weight: 800; letter-spacing: 0.05em; margin-bottom: 4px; }
    .alarm-sub { font-size: 0.88rem; color: #cbd5e1; }
    .mob-grid {
        display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 12px;
    }
    .mob-card {
        background: #111824; border: 1px solid #1f2a3d; border-radius: 8px; padding: 12px;
    }
    .mob-k { font-size: 0.72rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.06em; }
    .mob-v { font-size: 1.55rem; font-weight: 800; font-family: ui-monospace, monospace; margin-top: 2px; }
    .mob-meta { font-size: 0.74rem; color: #64748b; margin-top: 2px; }
    .c-green { color: #22c55e; } .c-cyan { color: #38bdf8; } .c-amber { color: #f59e0b; } .c-red { color: #ef4444; }
</style>
"""
st.markdown(MOBILE_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="mob-hdr">
        <div class="mob-brand">📡 ACOUSTILINK MOBILE</div>
        <div class="mob-live">● LIVE SYNC (2s)</div>
    </div>
    """,
    unsafe_allow_html=True,
)

worker_name = st.text_input("Worker Name / ID (for floor acknowledgement)", value="Worker-01", label_visibility="collapsed")


@st.fragment(run_every="2s")
def render_live_worker_feed() -> None:
    data = load_live_alerts(DEFAULT_LIVE_FEED_PATH)
    latest = data.get("latest")
    history = data.get("history", [])

    if not latest:
        st.markdown(
            """
            <div class="alarm-box alarm-wait">
                <div class="alarm-title c-cyan">📡 LISTENING FOR ACOUSTIC ALERTS</div>
                <div class="alarm-sub">Waiting for Laptop 2 (Acoustic Gateway) to decode the next sound frame...</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    is_ok = latest["success"]
    is_crit = latest["high_priority"] or (not is_ok)

    if not is_ok:
        box_cls, title_cls = "alarm-crit", "c-red"
        banner_title = "⚠️ CORRUPTED FRAME REJECTED (CRC FAIL)"
        banner_sub = f"Mode: {latest['mode_name']} · Auto-retry requested"
    elif is_crit:
        box_cls, title_cls = "alarm-crit", "c-red"
        banner_title = f"🚨 CRITICAL ALERT — {latest['machine_id']} ({latest['error_code']})"
        banner_sub = f"{latest['status_text']} · {latest['room_label']}"
    else:
        box_cls, title_cls = "alarm-ok", "c-green"
        banner_title = f"✅ NOMINAL — {latest['machine_id']} ({latest['error_code']})"
        banner_sub = f"{latest['status_text']} · {latest['room_label']}"

    st.markdown(
        f"""
        <div class="alarm-box {box_cls}">
            <div class="alarm-title {title_cls}">{banner_title}</div>
            <div class="alarm-sub">{banner_sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    temp_str = f"{latest['temperature_c']:.1f} °C" if latest["temperature_c"] is not None else "--"
    temp_cls = "c-red" if (latest["temperature_c"] or 0) >= 80 else "c-cyan"
    sec_str = "AES-128-GCM" if latest["encrypted"] else "CRC-16 + RS"

    st.markdown(
        f"""
        <div class="mob-grid">
            <div class="mob-card">
                <div class="mob-k">Decoded Temperature</div>
                <div class="mob-v {temp_cls}">{temp_str}</div>
                <div class="mob-meta">Machine {latest['machine_id']}</div>
            </div>
            <div class="mob-card">
                <div class="mob-k">Error / Status Code</div>
                <div class="mob-v {'c-red' if is_crit else 'c-green'}">{latest['error_code']}</div>
                <div class="mob-meta">{latest['status_text']}</div>
            </div>
            <div class="mob-card">
                <div class="mob-k">Acoustic Link Mode</div>
                <div class="mob-v c-amber" style="font-size:1.05rem;">{latest['mode_name']}</div>
                <div class="mob-meta">SNR: {latest['est_snr_db']:.1f} dB · RS Fixed: {latest['rs_corrected_bytes']}B</div>
            </div>
            <div class="mob-card">
                <div class="mob-k">Verification</div>
                <div class="mob-v {'c-green' if is_ok else 'c-red'}" style="font-size:1.15rem;">{'CRC PASS' if is_ok else 'CRC FAIL'}</div>
                <div class="mob-meta">{sec_str} · ACK: {latest['ack_sent']}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.code(f"[{latest['timestamp_utc']}] {latest['text']}", language=None)

    if latest.get("worker_acked"):
        st.success(f"✓ Acknowledged on floor by {latest.get('worker_ack_by', 'Worker')}")
    else:
        if st.button("✓ Acknowledge Alert on My Phone", type="primary", use_container_width=True):
            acknowledge_latest_alert(worker_name=worker_name.strip() or "Worker-01")
            st.rerun()

    if len(history) > 1:
        st.markdown("#### Recent Acoustic Alerts")
        hist_df = pd.DataFrame(
            [
                {
                    "Time": h["timestamp_utc"].split(" ")[1],
                    "Machine": h["machine_id"],
                    "Temp": f"{h['temperature_c']:.1f}°C" if h["temperature_c"] is not None else "--",
                    "Code": h["error_code"],
                    "Mode": h["mode_name"],
                    "Status": "✅" if h["success"] else "❌",
                }
                for h in history[:12]
            ]
        )
        st.dataframe(hist_df, use_container_width=True, hide_index=True)


render_live_worker_feed()
