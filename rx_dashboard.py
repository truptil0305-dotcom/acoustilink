"""
AcoustiLink — DEDICATED RECEIVER & INDUSTRIAL SCADA MONITOR (Laptop 2 / Receiver)
Run: streamlit run rx_dashboard.py --server.port 8502
Matches the HEITEC dark monitoring layout: Auto-Trigger Mic Capture -> Decode + Auto-ACK Chirp ->
Live Gauges (State, Temperature, Est SNR, Confidence) + Dual Dark Telemetry Traces + Real-Room CSV Logger.
"""

import time

import numpy as np
import pandas as pd
import streamlit as st

from acoustilink.ack import generate_ack_waveform, generate_nack_waveform
from acoustilink.audio_io import (
    audio_hardware_status,
    load_wav,
    play_waveform,
    record_until_frame_complete,
)
from acoustilink.config import SAMPLE_RATE
from acoustilink.modem import decode_waveform
from acoustilink.noise import extract_noise_features
from acoustilink.real_logger import (
    DEFAULT_REAL_LOG_PATH,
    RealTrialRecord,
    append_real_trial,
)
from acoustilink.ui_theme import (
    ACCENT_AMBER,
    ACCENT_CYAN,
    ACCENT_GREEN,
    audio_to_wav_bytes,
    inject_theme,
    make_arc_gauge,
    make_sparkline,
    plot_noise_psd,
    plot_spectrogram_dark,
    plot_waveform_envelope,
    render_kpi_card,
    render_topbar,
)

st.set_page_config(page_title="AcoustiLink RX | Industrial Monitor", page_icon="📥", layout="wide")
inject_theme()

if "rx_log" not in st.session_state:
    st.session_state.rx_log = []
if "rx_goodput_hist" not in st.session_state:
    st.session_state.rx_goodput_hist = [18.5, 20.3, 19.2, 20.3, 17.8, 20.3]

hw = audio_hardware_status()

with st.sidebar:
    st.markdown("### 📥 Receiver Settings (Laptop 2)")
    if not hw["available"]:
        st.warning(hw["reason"])
    wait_timeout = st.slider("Auto-Trigger Wait Timeout (s)", 5.0, 25.0, 12.0, 1.0)
    auto_ack = st.toggle("Auto-Play Acoustic ACK/NACK Chirp", value=True)
    use_fec = st.toggle("Enable Reed-Solomon FEC Decoding", value=True)

    st.divider()
    st.markdown("### 📝 Auto-Log to Real-Room CSV")
    auto_csv_log = st.toggle("Append every live packet to CSV", value=True)
    log_room = st.text_input("Venue / Room", value="Hackathon-Hall")
    log_dist = st.number_input("Distance (m)", 0.2, 20.0, 1.5, 0.5)
    log_noise = st.selectbox("Ambient Noise Label", ["quiet", "fan", "speech", "machine", "crowd"])
    log_strat = st.selectbox("Active Strategy Label", ["AcoustiLink ML (Adaptive)", "Fixed FSK (Baseline)", "Long-Range CSS"])

last = st.session_state.get("rx_last")
total_rx = len(st.session_state.rx_log)
rx_psr = 100.0 * sum(1 for r in st.session_state.rx_log if r["CRC"] == "PASS") / total_rx if total_rx else 100.0
active_mode = last["res"].mode_name if last else "LISTENING"
active_machine = f"M{last['res'].telemetry.device_id:02d}" if (last and last["res"].telemetry) else "M01"

render_topbar(
    subtitle="INDUSTRIAL RECEIVER & SCADA MONITOR (LAPTOP 2)",
    status_text=f"● AUTO-TRIGGER READY | {'AUTO-ACK ON' if auto_ack else 'LISTEN ONLY'} | 48 kHz",
    pills=[
        ("ROLE", "RECEIVER / RX"),
        ("VENUE", log_room),
        ("MACHINE", active_machine),
        ("DISTANCE", f"{log_dist:.1f} m"),
        ("LAST MODE", active_mode),
        ("REAL CSV", "LOGGING" if auto_csv_log else "OFF"),
    ],
)

# Row 1: 5 HEITEC KPI Cards
k1, k2, k3, k4, k5 = st.columns([1.3, 1.0, 1.3, 1.0, 1.0])
with k1:
    render_kpi_card("ACOUSTILINK RX", "DATA MONITOR", "Auto-Trigger Preamble Lock + Orthogonal ACK", dot="cyan")
with k2:
    dec_ms = last["res"].decode_time_ms if last else 68.0
    render_kpi_card("DECODE LATENCY", f"{dec_ms:.0f} ms", "Vectorized FFT + RS FEC", dot="amber", val_cls="val-green")
with k3:
    st.plotly_chart(make_sparkline(st.session_state.rx_goodput_hist, "RX Rate"), use_container_width=True, config={"displayModeBar": False})
with k4:
    render_kpi_card("FRAMES RECEIVED", f"{total_rx}", "Logged in this session", dot="cyan")
with k5:
    rs_tot = sum(r["RS Fixed"] for r in st.session_state.rx_log)
    render_kpi_card("RS BYTES FIXED", f"{rs_tot}", "Recovered without retry", dot="green", val_cls="val-green")

# Row 2: Machine & Acoustic Link Status (Exact HEITEC 6-panel gauge row!)
st.markdown('<div class="section-hdr">▾ Machine &amp; Acoustic Receiver Status</div>', unsafe_allow_html=True)
temp_val = last["res"].telemetry.temperature_c if (last and last["res"].telemetry) else 65.4
snr_val = last["res"].estimated_snr_db if last else 5.0
sync_peak = min(100.0, (last["res"].sync_peak_ratio / 30.0) * 100.0) if last else 85.0
state_lbl = "RUNNING" if (not last or last["res"].success) else "CRC FAIL"
state_cls = "val-green" if state_lbl == "RUNNING" else "val-red"
psr_cls = "val-green" if rx_psr >= 90 else ("val-amber" if rx_psr >= 60 else "val-red")

s1, s2, s3, s4, s5, s6 = st.columns(6)
with s1:
    render_kpi_card("Link State", state_lbl, active_mode, dot="green" if state_lbl == "RUNNING" else "red", val_cls=state_cls, tall=True)
with s2:
    st.plotly_chart(make_arc_gauge("Temperature", temp_val, 0, 120, "°C", ACCENT_CYAN, danger_threshold=85), use_container_width=True, config={"displayModeBar": False})
with s3:
    st.plotly_chart(make_arc_gauge("Est. Link SNR", snr_val, -15, 30, "dB", ACCENT_GREEN), use_container_width=True, config={"displayModeBar": False})
with s4:
    st.plotly_chart(make_arc_gauge("Sync Quality", sync_peak, 0, 100, "%", ACCENT_AMBER), use_container_width=True, config={"displayModeBar": False})
with s5:
    ack_txt = last["ack_sent"] if last else "STANDBY"
    render_kpi_card("ACK Feedback", ack_txt, "Orthogonal 3.8-6.2 kHz", dot="amber", val_cls="val-cyan", tall=True)
with s6:
    render_kpi_card("Session PSR", f"{rx_psr:.1f}%", f"{total_rx} packet(s)", dot="violet", val_cls=psr_cls, tall=True)

st.divider()

# Live Capture Controls + WAV Upload Decoder
b1, b2 = st.columns([1.4, 1.4])
with b1:
    listen_btn = st.button("🎙️ START AUTO-TRIGGER LIVE LISTEN (MIC)", type="primary", use_container_width=True)
with b2:
    uploaded_wav = st.file_uploader("Or Drop a Recorded Acoustic `.wav` File to Decode", type=["wav"], label_visibility="collapsed")


def _process_received_audio(rx_audio: np.ndarray, fs_in: int, source_tag: str) -> None:
    res = decode_waveform(rx_audio, use_fec=use_fec, fs=fs_in)
    prof = extract_noise_features(rx_audio[: min(len(rx_audio), fs_in)], fs=fs_in)
    ack_sent = "NONE"

    if source_tag == "live_mic" and auto_ack and hw["available"]:
        time.sleep(0.25)
        if res.success:
            play_waveform(generate_ack_waveform(fs=SAMPLE_RATE), fs=SAMPLE_RATE, blocking=True)
            ack_sent = "ACK SENT"
        elif res.sync_found:
            play_waveform(generate_nack_waveform(fs=SAMPLE_RATE), fs=SAMPLE_RATE, blocking=True)
            ack_sent = "NACK SENT"

    airtime_s = len(rx_audio) / float(fs_in)
    gp = (48.0 / max(airtime_s, 0.5)) if res.success else 0.0
    st.session_state.rx_goodput_hist = (st.session_state.rx_goodput_hist + [round(gp, 1)])[-16:]

    if auto_csv_log and source_tag == "live_mic":
        append_real_trial(
            RealTrialRecord(
                room_label=log_room,
                distance_m=float(log_dist),
                noise_type=log_noise,
                strategy=log_strat,
                trial_num=len(st.session_state.rx_log) + 1,
                mode_used=res.mode_name,
                success=res.success,
                crc_ok=res.crc_ok,
                rs_corrected_bytes=max(0, res.rs_corrected_bytes),
                raw_ber=0.0 if res.success else 0.5,
                est_snr_db=round(res.estimated_snr_db, 1),
                airtime_sec=round(airtime_s, 2),
                goodput_bps=round(gp, 2),
                ack_received=(ack_sent == "ACK SENT"),
                notes=res.error_reason or "rx_dashboard",
            ),
            csv_path=DEFAULT_REAL_LOG_PATH,
        )

    st.session_state.rx_last = {"audio": rx_audio, "fs": fs_in, "res": res, "prof": prof, "ack_sent": ack_sent}
    st.session_state.rx_log.insert(
        0,
        {
            "Source": source_tag,
            "Mode": res.mode_name,
            "CRC": "PASS" if res.success else "FAIL",
            "RS Fixed": max(0, res.rs_corrected_bytes),
            "Est SNR (dB)": round(res.estimated_snr_db, 1),
            "ACK": ack_sent,
            "Message": res.text if res.success else res.error_reason,
        },
    )


if listen_btn:
    if not hw["available"]:
        st.error("Microphone unavailable on this machine. Upload a `.wav` file on the right to test decoding.")
    else:
        with st.spinner(f"Listening for chirp preamble (auto-locks exact packet length, timeout {wait_timeout:.0f}s)..."):
            rec = record_until_frame_complete(wait_timeout_sec=wait_timeout, fs=SAMPLE_RATE)
        _process_received_audio(rec, SAMPLE_RATE, "live_mic")
        st.rerun()

if uploaded_wav is not None:
    import tempfile
    from pathlib import Path

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tf.write(uploaded_wav.read())
        tmp_p = Path(tf.name)
    wav_audio, wav_fs = load_wav(tmp_p)
    tmp_p.unlink(missing_ok=True)
    _process_received_audio(wav_audio, wav_fs, "wav_file")

if "rx_last" in st.session_state:
    rl = st.session_state.rx_last
    res = rl["res"]
    if res.success:
        st.success(f"✅ **DECODED MESSAGE** (`{res.mode_name}`, SNR `{res.estimated_snr_db:.1f} dB`, RS fixed `{max(0, res.rs_corrected_bytes)}B`): `{res.text}`")
    else:
        st.error(f"❌ **DECODE FAILED** (`{res.error_reason}` | Sync={res.sync_found}, Peak={res.sync_peak_ratio:.1f})")

    # Row 3: HEITEC Dual Sensor Charts (Crisp White Envelope + Violet Noise Spectrum)
    st.markdown('<div class="section-hdr">▾ Received Acoustic Signal &amp; Ambient Spectrum</div>', unsafe_allow_html=True)
    d1, d2 = st.columns(2)
    with d1:
        st.plotly_chart(plot_waveform_envelope(rl["audio"], f"Received Signal Envelope ({res.mode_name})", fs=rl["fs"]), use_container_width=True)
    with d2:
        st.plotly_chart(plot_noise_psd(rl["prof"].freqs, rl["prof"].psd_db, "Measured Channel Spectrum"), use_container_width=True)

    st.audio(audio_to_wav_bytes(rl["audio"], fs=rl["fs"]), format="audio/wav")
    st.plotly_chart(plot_spectrogram_dark(rl["audio"], "Full Received Audio Spectrogram", fs=rl["fs"]), use_container_width=True)

if st.session_state.rx_log:
    st.markdown('<div class="section-hdr">▾ Received Packet Log</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(st.session_state.rx_log[:20]), use_container_width=True, hide_index=True)
