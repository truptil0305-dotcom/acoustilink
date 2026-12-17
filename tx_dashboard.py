"""
AcoustiLink — AUTOMATIC TRANSMITTER CONSOLE (Laptop 1 / Sender)
Run: streamlit run tx_dashboard.py --server.port 8501
No manual temperature/status typing: automatically reads live machine/laptop sensors,
senses room noise, lets Random Forest choose the acoustic band/mode, and broadcasts over sound!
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
from acoustilink.sensors import sample_live_sensor
from acoustilink.ui_theme import (
    ACCENT_AMBER,
    ACCENT_CYAN,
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

st.set_page_config(page_title="AcoustiLink TX | Auto Sensor Sender", page_icon="📤", layout="wide")
inject_theme()

ml_ctrl = load_ml_controller()
if ml_ctrl is None:
    st.error("Model not found. Run `python train_model.py` first.")
    st.stop()

if "tx_step" not in st.session_state:
    st.session_state.tx_step = 0
if "tx_history" not in st.session_state:
    st.session_state.tx_history = []

hw = audio_hardware_status()

with st.sidebar:
    st.markdown("### 📤 Auto-Sender Settings (Laptop 1)")
    tx_mode_src = st.radio("Audio Output", ["Live Speaker + Mic ACK", "Simulated Channel (No Speaker)"])
    use_live = tx_mode_src.startswith("Live")
    if use_live and not hw["available"]:
        st.warning(hw["reason"])

    sensor_source = st.selectbox(
        "Automatic Sensor Source",
        ["industrial_auto", "host_system"],
        format_func=lambda s: "🤖 Live CNC-M01 Sensor Feed (Auto)" if s == "industrial_auto" else "💻 Real Laptop CPU/Thermal Sensor",
    )
    auto_stream = st.toggle("🟢 Hands-Free Auto-Broadcast Loop", value=False)
    stream_interval = st.slider("Auto-Broadcast Interval (s)", 3, 15, 5)

    st.divider()
    distance_m = st.slider("Target Distance (m)", 0.5, 12.0, 2.0, 0.5)
    sim_scenario = st.selectbox("Sim Room Noise (if Simulated)", NOISE_SCENARIOS, index=3)
    manual_mode = st.selectbox(
        "AI Mode Control",
        [-1] + [m.mode_id for m in MODE_LADDER],
        format_func=lambda x: "🤖 Auto — Random Forest ML" if x == -1 else f"Manual M{x}: {MODES_BY_ID[x].name}",
    )
    encrypt_on = st.toggle("AES-128-GCM Encryption", value=True)
    wait_for_ack = st.toggle("Two-Way Acoustic ACK + Auto-Retry", value=True)
    max_retries = st.slider("Max Retries", 1, 3, 2)

last = st.session_state.get("tx_last")
active_mode_str = last["mode"].name if last else "AUTO (ML)"

render_topbar(
    subtitle="AUTOMATIC SENSOR TRANSMITTER (LAPTOP 1)",
    status_text=f"● {'AUTO-STREAMING' if auto_stream else 'TX READY'} | {'LIVE SPEAKER' if use_live else 'SIMULATED'} | RMS {TX_RMS_TARGET:.2f}",
    pills=[
        ("ROLE", "AUTO SENDER / TX"),
        ("SENSOR", "CNC-M01 AUTO" if sensor_source == "industrial_auto" else "HOST CPU/TEMP"),
        ("MODE", active_mode_str),
        ("CRYPTO", "AES-128-GCM" if encrypt_on else "OFF"),
        ("ACK LOOP", "ENABLED" if wait_for_ack else "ONE-WAY"),
    ],
)

# Action Strip (No manual temperature/error/status input boxes!)
a1, a2 = st.columns([1.8, 1.2])
with a1:
    send_once_btn = st.button("🔊 SAMPLE LIVE SENSOR & BROADCAST NOW", type="primary", use_container_width=True)
with a2:
    burst_jam_sim = st.checkbox("Inject Burst Jam on Attempt 1 (Sim)", value=True) if not use_live else False

# Optional collapsed override ONLY if a judge asks to test a custom typed text message
with st.expander("✍️ Optional: Judge Custom Text Test (Leave Empty for Automatic Sensor Telemetry)", expanded=False):
    custom_judge_text = st.text_input("Custom Message Override", value="", placeholder="Leave blank to send automatic live sensor telemetry...")


def _execute_transmission() -> None:
    st.session_state.tx_step += 1
    reading = sample_live_sensor(source=sensor_source, step=st.session_state.tx_step)
    use_custom = bool(custom_judge_text.strip())
    telemetry = None if use_custom else reading.telemetry
    msg_text = custom_judge_text.strip() if use_custom else ""
    high_priority = bool(telemetry.priority) if telemetry is not None else False

    if use_live:
        if not hw["available"]:
            st.error("No live speaker/mic available on this machine. Switch Audio Output to Simulated Channel.")
            return
        with st.spinner("1/3 Sensing room noise (1.0s)..."):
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
            time.sleep(0.5)

        assert tx is not None
        st.session_state.tx_last = {
            "reading": reading,
            "prof": prof,
            "dec": dec,
            "mode": tx.mode,
            "tx": tx,
            "ack_status": ack_status,
            "attempts": attempts_used,
            "sent_text": msg_text if use_custom else reading.telemetry.to_human_text(),
        }
        st.session_state.tx_history.insert(
            0,
            {
                "Sensor": reading.source_name if not use_custom else "Judge Custom Text",
                "Mode": tx.mode.name,
                "Airtime (s)": round(tx.duration_sec, 2),
                "Attempts": attempts_used,
                "Feedback": ack_status,
                "Transmitted Telemetry": msg_text if use_custom else reading.telemetry.to_human_text(),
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
            "reading": reading,
            "prof": prof,
            "dec": dec,
            "mode": MODES_BY_ID[cl.attempts[-1].mode_id],
            "tx": cl.last_tx,
            "ack_status": "ACK" if cl.acknowledged else cl.attempts[-1].feedback_heard.status,
            "attempts": cl.total_attempts,
            "sent_text": cl.decoded_text or (msg_text if use_custom else reading.telemetry.to_human_text()),
        }
        st.session_state.tx_history.insert(
            0,
            {
                "Sensor": reading.source_name if not use_custom else "Judge Custom Text",
                "Mode": cl.final_mode_name,
                "Airtime (s)": cl.total_airtime_sec,
                "Attempts": cl.total_attempts,
                "Feedback": "ACK" if cl.acknowledged else "FAIL",
                "Transmitted Telemetry": st.session_state.tx_last["sent_text"],
            },
        )


if send_once_btn or auto_stream:
    _execute_transmission()

if "tx_last" in st.session_state:
    tl = st.session_state.tx_last
    dec = tl["dec"]
    prof = tl["prof"]
    tx = tl["tx"]
    rd = tl["reading"]
    telem = rd.telemetry
    status_name = INDUSTRIAL_STATUS_CODES.get(telem.status_code, "Unknown")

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
        st.plotly_chart(make_arc_gauge("Auto Sensor Temp", telem.temperature_c, 0, 120, "°C", ACCENT_CYAN, danger_threshold=80), use_container_width=True, config={"displayModeBar": False})
    with g3:
        conf = max(dec.probabilities.values()) * 100.0
        st.plotly_chart(make_arc_gauge("AI Confidence", conf, 0, 100, "%", ACCENT_AMBER), use_container_width=True, config={"displayModeBar": False})
    with g4:
        render_kpi_card(
            "Auto-Detected Alert",
            f"E{telem.error_code:02d}",
            f"{status_name} ({rd.extra_metric_label}: {rd.extra_metric_value})",
            dot="red" if telem.priority else "green",
            val_cls="val-red" if telem.priority else "val-green",
            tall=True,
        )
    with g5:
        render_kpi_card("Frame Airtime", f"{tx.duration_sec:.2f} s", f"{tx.raw_payload_bytes}B raw -> {tx.fec_payload_bytes}B FEC", dot="cyan", tall=True)

    st.info(f"**Explainable AI Decision:** {dec.rationale}  |  **Auto-Packed Frame:** `{tl['sent_text']}`")
    st.audio(audio_to_wav_bytes(tx.waveform), format="audio/wav")

    v1, v2 = st.columns(2)
    with v1:
        st.plotly_chart(plot_noise_psd(prof.freqs, prof.psd_db, "Sensed Room Noise Spectrum (1s Capture)"), use_container_width=True)
    with v2:
        st.plotly_chart(plot_spectrogram_dark(tx.waveform, f"Transmitted Sound Spectrogram ({tl['mode'].name})"), use_container_width=True)

    x1, x2 = st.columns(2)
    with x1:
        band_df = pd.DataFrame({"Band": list(prof.band_db.keys()), "dB": list(prof.band_db.values())})
        fig_b = px.bar(band_df, x="Band", y="dB", color="dB", color_continuous_scale=["#38bdf8", "#f59e0b", "#ef4444"])
        style_dark_fig(fig_b, height=260, title="12-Band Ambient Noise Equalizer")
        fig_b.update_layout(xaxis_tickangle=-35)
        st.plotly_chart(fig_b, use_container_width=True)
    with x2:
        drv = pd.DataFrame([{"Feature": l, "Weight (%)": round(w * 100, 1), "Value": round(v, 2)} for l, w, v in dec.top_drivers])
        st.markdown("#### Top Local XAI Drivers")
        st.dataframe(drv, use_container_width=True, hide_index=True)

if st.session_state.tx_history:
    st.markdown('<div class="section-hdr">▾ Automatic Broadcast Log</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(st.session_state.tx_history[:15]), use_container_width=True, hide_index=True)

if auto_stream:
    time.sleep(stream_interval)
    st.rerun()
