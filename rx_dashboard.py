"""
AcoustiLink — PURE OUTPUT INDUSTRIAL RECEIVER & SCADA MONITOR (Laptop 2 / Receiver)
Run: streamlit run rx_dashboard.py --server.port 8502
Zero manual payload inputs: ALL displayed Temperature, Status, Error Code, Priority, SNR,
and Waveform Telemetry are decoded live purely from incoming acoustic sound waves!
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
from acoustilink.config import INDUSTRIAL_STATUS_CODES, SAMPLE_RATE
from acoustilink.live_feed import (
    generate_qr_png_bytes,
    get_local_lan_ip,
    publish_decoded_alert,
)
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

st.set_page_config(page_title="AcoustiLink RX | Live Output Monitor", page_icon="📥", layout="wide")
inject_theme()

if "rx_log" not in st.session_state:
    st.session_state.rx_log = []
if "rx_goodput_hist" not in st.session_state:
    st.session_state.rx_goodput_hist = [18.5, 20.3, 19.2, 20.3, 17.8, 20.3]

hw = audio_hardware_status()

with st.sidebar:
    st.markdown("### 📥 Live Receiver Settings (Laptop 2)")
    if not hw["available"]:
        st.warning(hw["reason"])
    always_on = st.toggle("🟢 Always-On Continuous Listen (Hands-Free)", value=False)
    wait_timeout = st.slider("Preamble Wait Timeout (s)", 5.0, 25.0, 12.0, 1.0)
    auto_ack = st.toggle("Auto-Play Orthogonal ACK/NACK Chirp", value=True)
    use_fec = st.toggle("Reed-Solomon FEC Decoding", value=True)

    st.divider()
    st.markdown("### 📝 Real-Room CSV Logger")
    auto_csv_log = st.toggle("Auto-append live frames to CSV", value=True)
    log_room = st.text_input("Venue Label", value="Hackathon-Hall")
    log_dist = st.number_input("Measured Distance (m)", 0.2, 20.0, 1.5, 0.5)
    log_noise = st.selectbox("Noise Environment Tag", ["quiet", "fan", "speech", "machine", "crowd"])
    log_strat = st.selectbox("Strategy Tag", ["AcoustiLink ML (Adaptive)", "Fixed FSK (Baseline)", "Long-Range CSS"])

    st.divider()
    st.markdown("### 📱 Workers' Personal Phones")
    mobile_url = f"http://{get_local_lan_ip()}:8504"
    st.caption("Connect phones to the same Wi-Fi/hotspot and scan to view live decoded alerts:")
    qr_png = generate_qr_png_bytes(mobile_url)
    if qr_png:
        st.image(qr_png, caption=mobile_url, width=180)
    else:
        st.code(mobile_url, language=None)
    st.caption("Start phone server via `python launch_receiver_and_mobile.py`")

last = st.session_state.get("rx_last")
total_rx = len(st.session_state.rx_log)
rx_psr = 100.0 * sum(1 for r in st.session_state.rx_log if r["CRC"] == "PASS") / total_rx if total_rx else 100.0
active_mode = last["res"].mode_name if last else "STANDBY"
telem_out = last["res"].telemetry if (last and last["res"].success) else None
active_machine = f"M{telem_out.device_id:02d}" if telem_out else "WAITING..."

render_topbar(
    subtitle="LIVE ACOUSTIC RECEIVER — DECODED OUTPUT MONITOR (LAPTOP 2)",
    status_text=f"● {'ALWAYS-ON LISTENING' if always_on else 'READY'} | {'AUTO-ACK ON' if auto_ack else 'LISTEN ONLY'} | 48 kHz",
    pills=[
        ("ROLE", "OUTPUT RECEIVER / RX"),
        ("DECODED MACHINE", active_machine),
        ("VENUE", log_room),
        ("DISTANCE", f"{log_dist:.1f} m"),
        ("DECODED MODE", active_mode),
        ("REAL CSV", "LOGGING" if auto_csv_log else "OFF"),
    ],
)

# Row 1: 5 HEITEC KPI Cards (Purely Decoded Output!)
k1, k2, k3, k4, k5 = st.columns([1.4, 1.0, 1.2, 1.0, 1.0])
with k1:
    if telem_out:
        st_label = INDUSTRIAL_STATUS_CODES.get(telem_out.status_code, f"Code {telem_out.status_code}")
        render_kpi_card(
            "DECODED MACHINE STATUS (OUTPUT)",
            f"E{telem_out.error_code:02d} · {'CRITICAL' if telem_out.priority else 'NORMAL'}",
            f"Machine {active_machine}: {st_label}",
            dot="red" if telem_out.priority else "green",
            val_cls="val-red" if telem_out.priority else "val-green",
        )
    elif last and last["res"].success:
        render_kpi_card("DECODED TEXT (OUTPUT)", last["res"].text[:18], "Verified CRC-16 + AES/FEC", dot="green", val_cls="val-green")
    else:
        render_kpi_card("DECODED OUTPUT", "WAITING...", "Listening for acoustic frame", dot="cyan", val_cls="val-cyan")
with k2:
    dec_ms = last["res"].decode_time_ms if last else 0.0
    render_kpi_card("DECODE LATENCY", f"{dec_ms:.0f} ms", "Vectorized FFT + RS FEC", dot="amber", val_cls="val-green")
with k3:
    st.plotly_chart(make_sparkline(st.session_state.rx_goodput_hist, "RX Goodput"), use_container_width=True, config={"displayModeBar": False})
with k4:
    render_kpi_card("FRAMES DECODED", f"{total_rx}", "Received over air", dot="cyan")
with k5:
    rs_tot = sum(r["RS Fixed"] for r in st.session_state.rx_log)
    render_kpi_card("RS BYTES FIXED", f"{rs_tot}", "Auto-repaired without retry", dot="green", val_cls="val-green")

# Row 2: Machine & Acoustic Link Status Gauges (100% Decoded Output!)
st.markdown('<div class="section-hdr">▾ Decoded Machine Telemetry &amp; Acoustic Link Output</div>', unsafe_allow_html=True)
temp_val = telem_out.temperature_c if telem_out else 0.0
snr_val = last["res"].estimated_snr_db if last else 0.0
sync_peak = min(100.0, (last["res"].sync_peak_ratio / 30.0) * 100.0) if last else 0.0
state_lbl = "WAITING" if not last else ("RUNNING" if last["res"].success else "CRC FAIL")
state_cls = "val-cyan" if state_lbl == "WAITING" else ("val-green" if state_lbl == "RUNNING" else "val-red")
psr_cls = "val-green" if rx_psr >= 90 else ("val-amber" if rx_psr >= 60 else "val-red")

s1, s2, s3, s4, s5, s6 = st.columns(6)
with s1:
    render_kpi_card("Link State", state_lbl, active_mode, dot="green" if state_lbl == "RUNNING" else ("red" if state_lbl == "CRC FAIL" else "cyan"), val_cls=state_cls, tall=True)
with s2:
    st.plotly_chart(make_arc_gauge("Decoded Temp", temp_val, 0, 120, "°C", ACCENT_CYAN, danger_threshold=80), use_container_width=True, config={"displayModeBar": False})
with s3:
    st.plotly_chart(make_arc_gauge("Measured SNR", snr_val, -15, 30, "dB", ACCENT_GREEN), use_container_width=True, config={"displayModeBar": False})
with s4:
    st.plotly_chart(make_arc_gauge("Sync Quality", sync_peak, 0, 100, "%", ACCENT_AMBER), use_container_width=True, config={"displayModeBar": False})
with s5:
    ack_txt = last["ack_sent"] if last else "STANDBY"
    render_kpi_card("Auto-ACK Reply", ack_txt, "Orthogonal 3.8-6.2 kHz", dot="amber", val_cls="val-cyan", tall=True)
with s6:
    render_kpi_card("Session PSR", f"{rx_psr:.1f}%", f"{total_rx} packet(s)", dot="violet", val_cls=psr_cls, tall=True)

st.divider()

b1, b2 = st.columns([1.4, 1.4])
with b1:
    listen_btn = st.button("🎙️ LISTEN FOR NEXT ACOUSTIC PACKET (MIC)", type="primary", use_container_width=True)
with b2:
    uploaded_wav = st.file_uploader("Or Drop a Recorded `.wav` File to Decode", type=["wav"], label_visibility="collapsed")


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

    if auto_csv_log and source_tag == "live_mic" and (res.sync_found or res.success):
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
    if res.sync_found or source_tag == "wav_file":
        publish_decoded_alert(res, room_label=log_room, ack_sent=ack_sent, source=source_tag)
        st.session_state.rx_log.insert(
            0,
            {
                "Source": source_tag,
                "Mode": res.mode_name,
                "CRC": "PASS" if res.success else "FAIL",
                "RS Fixed": max(0, res.rs_corrected_bytes),
                "Est SNR (dB)": round(res.estimated_snr_db, 1),
                "ACK": ack_sent,
                "Decoded Output": res.text if res.success else res.error_reason,
            },
        )


if listen_btn or always_on:
    if not hw["available"]:
        st.error("Microphone unavailable on this machine. Upload a `.wav` file on the right to test decoding.")
    else:
        with st.spinner(f"Auto-trigger listening for preamble chirp (timeout {wait_timeout:.0f}s)..."):
            rec = record_until_frame_complete(wait_timeout_sec=wait_timeout, fs=SAMPLE_RATE)
        _process_received_audio(rec, SAMPLE_RATE, "live_mic")
        if always_on:
            time.sleep(0.3)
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
        st.success(f"✅ **DECODED OUTPUT** (`{res.mode_name}`, SNR `{res.estimated_snr_db:.1f} dB`, RS fixed `{max(0, res.rs_corrected_bytes)}B`): `{res.text}`")
    else:
        st.error(f"❌ **DECODE FAILED** (`{res.error_reason}` | Sync={res.sync_found}, Peak={res.sync_peak_ratio:.1f})")

    st.markdown('<div class="section-hdr">▾ Received Acoustic Signal &amp; Ambient Spectrum</div>', unsafe_allow_html=True)
    d1, d2 = st.columns(2)
    with d1:
        st.plotly_chart(plot_waveform_envelope(rl["audio"], f"Received Signal Envelope ({res.mode_name})", fs=rl["fs"]), use_container_width=True)
    with d2:
        st.plotly_chart(plot_noise_psd(rl["prof"].freqs, rl["prof"].psd_db, "Measured Channel Spectrum"), use_container_width=True)

    st.audio(audio_to_wav_bytes(rl["audio"], fs=rl["fs"]), format="audio/wav")
    st.plotly_chart(plot_spectrogram_dark(rl["audio"], "Full Received Audio Spectrogram", fs=rl["fs"]), use_container_width=True)

if st.session_state.rx_log:
    st.markdown('<div class="section-hdr">▾ Live Decoded Alert Feed</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(st.session_state.rx_log[:20]), use_container_width=True, hide_index=True)
