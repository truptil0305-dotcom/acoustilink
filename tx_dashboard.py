"""
AcoustiLink — DEDICATED TRANSMITTER DASHBOARD (Laptop 1 / Sender)
Run: streamlit run tx_dashboard.py --server.port 8501
Focused solely on: Room Noise Sensing -> Random Forest XAI Mode Choice -> Live Speaker / Closed-Loop ACK Send.
"""

import time

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from acoustilink.ack import detect_ack_or_nack, run_simulated_closed_loop
from acoustilink.audio_io import audio_hardware_status, play_waveform, record_audio
from acoustilink.channel import (
    NOISE_SCENARIOS,
    SCENARIO_DEFAULT_NOISE_RMS,
    ChannelConfig,
    simulate_channel,
)
from acoustilink.config import (
    INDUSTRIAL_STATUS_CODES,
    MODE_LADDER,
    MODES_BY_ID,
    SAMPLE_RATE,
    TX_RMS_TARGET,
)
from acoustilink.controller import SelfHealingLadder
from acoustilink.modem import encode_message
from acoustilink.noise import extract_noise_features
from acoustilink.protocol import IndustrialTelemetry
from acoustilink.ui_theme import (
    ACCENT_AMBER,
    ACCENT_CYAN,
    ACCENT_GREEN,
    audio_to_wav_bytes,
    inject_theme,
    load_ml_controller,
    make_arc_gauge,
    plot_noise_psd,
    plot_spectrogram_dark,
    render_kpi_card,
    render_topbar,
    style_dark_fig,
)

st.set_page_config(page_title="AcoustiLink TX | Sender Console", page_icon="📤", layout="wide")
inject_theme()

ml_ctrl = load_ml_controller()
if ml_ctrl is None:
    st.error("Model not found. Run `python train_model.py` first.")
    st.stop()

if "tx_ladder" not in st.session_state:
    st.session_state.tx_ladder = SelfHealingLadder()
if "tx_history" not in st.session_state:
    st.session_state.tx_history = []

hw = audio_hardware_status()

with st.sidebar:
    st.markdown("### 📤 Sender Settings (Laptop 1)")
    tx_mode_src = st.radio("Audio Output", ["Live Speaker + Mic ACK", "Simulated Channel (No Speaker)"])
    use_live = tx_mode_src.startswith("Live")
    if use_live and not hw["available"]:
        st.warning(hw["reason"])

    distance_m = st.slider("Target Distance (m)", 0.5, 12.0, 2.0, 0.5)
    sim_scenario = st.selectbox("Sim Noise (when Simulated)", NOISE_SCENARIOS, index=3)
    manual_mode = st.selectbox(
        "Mode Control",
        [-1] + [m.mode_id for m in MODE_LADDER],
        format_func=lambda x: "🤖 Auto — Random Forest ML" if x == -1 else f"Manual M{x}: {MODES_BY_ID[x].name}",
    )
    st.divider()
    encrypt_on = st.toggle("AES-128-GCM Encryption", value=True)
    high_priority = st.toggle("CRITICAL Priority", value=False)
    wait_for_ack = st.toggle("Two-Way Acoustic ACK + Auto-Retry", value=True)
    max_retries = st.slider("Max Retries", 1, 3, 2)

last = st.session_state.get("tx_last")
active_mode_str = last["mode"].name if last else "AUTO (ML)"

render_topbar(
    subtitle="TRANSMITTER CONSOLE (LAPTOP 1)",
    status_text=f"● TX READY | {'LIVE SPEAKER' if use_live else 'SIMULATED'} | RMS {TX_RMS_TARGET:.2f}",
    pills=[
        ("ROLE", "SENDER / TX"),
        ("MODE", active_mode_str),
        ("DISTANCE", f"{distance_m:.1f} m"),
        ("CRYPTO", "AES-128-GCM" if encrypt_on else "OFF"),
        ("ACK LOOP", "ENABLED" if wait_for_ack else "ONE-WAY"),
    ],
)

# Payload Builder Row
c_form, c_btn = st.columns([2.4, 1.0])
with c_form:
    p_kind = st.radio("Payload Type", ["Compact Telemetry (6B)", "Custom Text"], horizontal=True)
    if p_kind.startswith("Compact"):
        p1, p2, p3, p4 = st.columns(4)
        dev_id = p1.number_input("Machine ID", 1, 99, 1)
        temp_c = p2.number_input("Temp (°C)", -20.0, 200.0, 65.4, 0.5)
        st_code = p3.selectbox(
            "Status",
            list(INDUSTRIAL_STATUS_CODES.keys()),
            index=1,
            format_func=lambda k: f"{k}: {INDUSTRIAL_STATUS_CODES[k]}",
        )
        err_code = p4.number_input("Error Code", 0, 99, 4)
        telemetry = IndustrialTelemetry(int(dev_id), float(temp_c), int(st_code), int(err_code), int(high_priority))
        msg_text = ""
        st.caption(f"Packed 6B record → `{telemetry.to_human_text()}`")
    else:
        telemetry = None
        msg_text = st.text_input("Custom Message", value="HELLO IEEE 2026 — ACOUSTILINK", max_chars=100)

with c_btn:
    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    send_btn = st.button("🔊 SENSE NOISE & TRANSMIT", type="primary", use_container_width=True)
    burst_jam_sim = st.checkbox("Simulate Burst Jam on Att 1", value=True) if not use_live else False

if send_btn:
    if use_live:
        if not hw["available"]:
            st.error("No live speaker/mic available on this machine. Switch Audio Output to Simulated Channel.")
        else:
            with st.spinner("1/3 Sensing room noise for 1.0s..."):
                ambient = record_audio(1.0, fs=SAMPLE_RATE)
            prof = extract_noise_features(ambient)
            dec = ml_ctrl.select_mode(prof, distance_m=distance_m, high_priority=high_priority)
            start_id = dec.mode.mode_id if manual_mode == -1 else manual_mode

            ladder = SelfHealingLadder(current_mode_id=start_id)
            ack_status = "ONE-WAY"
            attempts_used = 0
            tx = None
            for att in range(1, (max_retries + 2) if wait_for_ack else 2):
                attempts_used = att
                cur_mode = MODES_BY_ID[ladder.current_mode_id]
                tx = encode_message(
                    message=msg_text, telemetry=telemetry, mode=cur_mode, encrypt=encrypt_on, high_priority=high_priority
                )
                with st.spinner(f"2/3 Playing {cur_mode.name} ({tx.duration_sec:.2f}s) — Attempt {att}..."):
                    play_waveform(tx.waveform, fs=SAMPLE_RATE, blocking=True)
                if not wait_for_ack:
                    break
                with st.spinner(f"3/3 Listening 3.5s for orthogonal ACK chirp (Attempt {att})..."):
                    fb_raw = record_audio(3.5, fs=SAMPLE_RATE)
                fb = detect_ack_or_nack(fb_raw)
                ack_status = fb.status
                ladder.record_outcome(fb.status == "ACK")
                if fb.status == "ACK":
                    break
                time.sleep(0.6)

            assert tx is not None
            st.session_state.tx_last = {
                "prof": prof,
                "dec": dec,
                "mode": tx.mode,
                "tx": tx,
                "ack_status": ack_status,
                "attempts": attempts_used,
            }
            st.session_state.tx_history.insert(
                0,
                {
                    "Mode": tx.mode.name,
                    "Airtime (s)": round(tx.duration_sec, 2),
                    "Attempts": attempts_used,
                    "Feedback": ack_status,
                    "RMS Noise (dB)": round(prof.rms_db, 1),
                    "Payload": telemetry.to_human_text() if telemetry else msg_text,
                },
            )
    else:
        cfg = ChannelConfig(
            scenario=sim_scenario,
            distance_m=distance_m,
            noise_rms=SCENARIO_DEFAULT_NOISE_RMS.get(sim_scenario, 0.22),
            echo_strength=0.30,
        )
        _, ambient, _ = simulate_channel(np.zeros(2400, dtype=np.float32), cfg)
        prof = extract_noise_features(ambient)
        dec = ml_ctrl.select_mode(prof, distance_m=distance_m, high_priority=high_priority)
        start_id = dec.mode.mode_id if manual_mode == -1 else manual_mode
        cl = run_simulated_closed_loop(
            channel_cfg=cfg,
            ml_controller=ml_ctrl,
            telemetry=telemetry,
            message=msg_text,
            start_mode_id=start_id,
            encrypt=encrypt_on,
            high_priority=high_priority,
            max_retries=max_retries if wait_for_ack else 0,
            force_first_attempt_burst_jam=burst_jam_sim,
        )
        st.session_state.tx_last = {
            "prof": prof,
            "dec": dec,
            "mode": MODES_BY_ID[cl.attempts[-1].mode_id],
            "tx": cl.last_tx,
            "ack_status": "ACK" if cl.acknowledged else cl.attempts[-1].feedback_heard.status,
            "attempts": cl.total_attempts,
            "closed_loop": cl,
        }
        st.session_state.tx_history.insert(
            0,
            {
                "Mode": cl.final_mode_name,
                "Airtime (s)": cl.total_airtime_sec,
                "Attempts": cl.total_attempts,
                "Feedback": "ACK" if cl.acknowledged else "FAIL",
                "RMS Noise (dB)": round(prof.rms_db, 1),
                "Payload": cl.decoded_text or "(failed)",
            },
        )

if "tx_last" in st.session_state:
    tl = st.session_state.tx_last
    dec = tl["dec"]
    prof = tl["prof"]
    tx = tl["tx"]

    # KPI & Gauge Row
    g1, g2, g3, g4, g5 = st.columns(5)
    with g1:
        ok = tl["ack_status"] in ("ACK", "ONE-WAY")
        render_kpi_card(
            "TX Status",
            "ACK OK" if tl["ack_status"] == "ACK" else ("SENT" if tl["ack_status"] == "ONE-WAY" else tl["ack_status"]),
            f"Attempts: {tl['attempts']} | {tl['mode'].name}",
            dot="green" if ok else "red",
            val_cls="val-green" if ok else "val-red",
            tall=True,
        )
    with g2:
        conf = max(dec.probabilities.values()) * 100.0
        st.plotly_chart(make_arc_gauge("AI Confidence", conf, 0, 100, "%", ACCENT_AMBER), use_container_width=True, config={"displayModeBar": False})
    with g3:
        st.plotly_chart(make_arc_gauge("Room Noise", prof.rms_db, -50, 0, "dB", ACCENT_CYAN, danger_threshold=-14), use_container_width=True, config={"displayModeBar": False})
    with g4:
        render_kpi_card("Frame Airtime", f"{tx.duration_sec:.2f} s", f"{tx.raw_payload_bytes}B raw -> {tx.fec_payload_bytes}B FEC", dot="cyan", tall=True)
    with g5:
        render_kpi_card("ML Latency", f"{dec.inference_time_ms:.1f} ms", "Local Random Forest", dot="green", val_cls="val-green", tall=True)

    st.info(f"**Explainable AI Decision:** {dec.rationale}")
    st.audio(audio_to_wav_bytes(tx.waveform), format="audio/wav")

    v1, v2 = st.columns(2)
    with v1:
        st.plotly_chart(plot_noise_psd(prof.freqs, prof.psd_db, "Sensed Room Noise Spectrum (1s Capture)"), use_container_width=True)
    with v2:
        st.plotly_chart(plot_spectrogram_dark(tx.waveform, f"Transmitted Frame Spectrogram ({tl['mode'].name})"), use_container_width=True)

    # Local XAI Driving Bands
    x1, x2 = st.columns(2)
    with x1:
        band_df = pd.DataFrame({"Band": list(prof.band_db.keys()), "dB": list(prof.band_db.values())})
        fig_b = px.bar(band_df, x="Band", y="dB", color="dB", color_continuous_scale=["#38bdf8", "#f59e0b", "#ef4444"])
        style_dark_fig(fig_b, height=270, title="12-Band Ambient Noise Equalizer")
        fig_b.update_layout(xaxis_tickangle=-35)
        st.plotly_chart(fig_b, use_container_width=True)
    with x2:
        drv = pd.DataFrame([{"Feature": l, "Weight (%)": round(w * 100, 1), "Value": round(v, 2)} for l, w, v in dec.top_drivers])
        st.markdown("#### Top Local XAI Drivers")
        st.dataframe(drv, use_container_width=True, hide_index=True)

if st.session_state.tx_history:
    st.markdown('<div class="section-hdr">▾ Transmission History</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(st.session_state.tx_history[:15]), use_container_width=True, hide_index=True)
