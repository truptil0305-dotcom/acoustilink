"""
AcoustiLink Interactive Streamlit Dashboard
Live Channel Health, Break-and-Recover Side-by-Side Demo, Explainable AI (XAI),
One-Click Head-to-Head Benchmark, and Range-vs-Reliability Analytics.
"""

import io
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.io import wavfile
from scipy.signal import spectrogram
import streamlit as st

from acoustilink.audio_io import audio_hardware_status, play_waveform, record_audio
from acoustilink.benchmark import (
    compute_usable_range,
    run_noise_benchmark,
    run_range_benchmark,
)
from acoustilink.channel import (
    NOISE_DESCRIPTIONS,
    NOISE_SCENARIOS,
    SCENARIO_DEFAULT_NOISE_RMS,
    ChannelConfig,
    simulate_channel,
)
from acoustilink.config import (
    FIXED_BASELINE_MODE_ID,
    INDUSTRIAL_STATUS_CODES,
    MODE_LADDER,
    MODES_BY_ID,
    SAMPLE_RATE,
)
from acoustilink.controller import (
    DEFAULT_MODEL_PATH,
    AdaptiveMLController,
    SelfHealingLadder,
)
from acoustilink.modem import decode_waveform, encode_message
from acoustilink.noise import extract_noise_features
from acoustilink.protocol import IndustrialTelemetry

st.set_page_config(
    page_title="AcoustiLink | Adaptive AI Acoustic Data Link",
    page_icon="📡",
    layout="wide",
)


def _audio_to_wav_bytes(audio: np.ndarray, fs: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    clipped = np.clip(np.asarray(audio, dtype=np.float64), -1.0, 1.0)
    wavfile.write(buf, fs, (clipped * 32767.0).astype(np.int16))
    return buf.getvalue()


@st.cache_resource
def load_ml_controller() -> Optional[AdaptiveMLController]:
    if DEFAULT_MODEL_PATH.exists():
        return AdaptiveMLController.load(DEFAULT_MODEL_PATH)
    return None


def plot_spectrogram(audio: np.ndarray, title: str, fs: int = SAMPLE_RATE) -> go.Figure:
    x = np.asarray(audio, dtype=np.float64)
    # Cap spectrogram display length to 8s for snappy rendering
    max_len = int(8.0 * fs)
    if len(x) > max_len:
        x = x[:max_len]
    f, t, sxx = spectrogram(x, fs=fs, nperseg=1024, noverlap=768)
    mask = f <= 8000.0
    sxx_db = 10.0 * np.log10(np.maximum(sxx[mask, :], 1e-12))
    fig = go.Figure(
        data=go.Heatmap(
            z=sxx_db,
            x=np.round(t, 3),
            y=np.round(f[mask] / 1000.0, 2),
            colorscale="Turbo",
            colorbar=dict(title="dB"),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Time (s)",
        yaxis_title="Frequency (kHz)",
        height=310,
        margin=dict(l=40, r=20, t=42, b=36),
    )
    return fig


def main() -> None:
    st.title("📡 AcoustiLink: Noise-Aware, Self-Adapting Acoustic Data Link")
    st.caption(
        "Infrastructure-free, hardware-free offline communication using commodity speakers & microphones — "
        "powered by Continuous-Phase FSK, Acoustic Chirp Spread Spectrum (CSS), Reed-Solomon FEC, AES-128-GCM, "
        "and an Explainable Random Forest Link Controller."
    )

    ml_ctrl = load_ml_controller()
    if ml_ctrl is None:
        st.error(
            f"Trained Random Forest model not found at `{DEFAULT_MODEL_PATH}`. "
            "Run `python train_model.py` first to generate the dataset and train the controller."
        )
        st.stop()

    if "ladder" not in st.session_state:
        st.session_state.ladder = SelfHealingLadder()
    if "packet_log" not in st.session_state:
        st.session_state.packet_log = []

    hw_status = audio_hardware_status()

    # Sidebar: Environment & Protocol Controls
    with st.sidebar:
        st.header("Environment & Channel")
        op_mode = st.radio(
            "Operating Mode",
            ["Digital Twin Simulator (Instant Demo)", "Live Hardware (Speaker / Mic)"],
            index=0,
        )
        if op_mode.startswith("Live") and not hw_status["available"]:
            st.warning(hw_status["reason"])

        scenario = st.selectbox(
            "Room / Noise Profile",
            NOISE_SCENARIOS,
            index=NOISE_SCENARIOS.index("machine"),
            format_func=lambda s: f"{s} — {NOISE_DESCRIPTIONS[s].split('(')[0].strip()}",
        )
        st.caption(NOISE_DESCRIPTIONS[scenario])

        distance_m = st.slider("Link Distance (m)", min_value=0.5, max_value=12.0, value=2.5, step=0.5)
        default_nrms = SCENARIO_DEFAULT_NOISE_RMS.get(scenario, 0.20)
        noise_rms = st.slider("Ambient Noise Level (RMS)", min_value=0.005, max_value=0.45, value=float(default_nrms), step=0.01)
        echo_strength = st.slider("Room Multipath Echo", min_value=0.0, max_value=0.65, value=0.30, step=0.05)

        st.divider()
        st.header("Security & Payload")
        payload_type = st.radio("Payload Format", ["Compact Industrial Telemetry (6B)", "Free-Form UTF-8 Text"])
        encrypt_on = st.toggle("AES-128-GCM Encryption + Auth", value=False)
        high_priority = st.toggle("CRITICAL Priority Flag", value=False)
        enable_self_heal = st.toggle("Self-Healing Automatic Retry", value=True)

        st.divider()
        meta = ml_ctrl.metadata
        if meta:
            st.metric("RF Session-Split Accuracy", f"{meta.get('session_split_accuracy', 0)*100:.1f}%")
            unseen = meta.get("unseen_mixed_eval", {})
            if unseen:
                st.metric(
                    "Unseen Mixed Noise PSR",
                    f"{unseen.get('ml_controller_psr_pct', 0):.1f}%",
                    delta=f"+{unseen.get('ml_controller_psr_pct', 0) - unseen.get('fixed_fsk_psr_pct', 0):.1f}% vs Fixed FSK",
                )

    tabs = st.tabs(
        [
            "🚀 Live Break & Recover Demo",
            "🧠 Explainable AI & Mode Ladder",
            "📊 One-Click Noise Benchmark",
            "📏 Range vs. Reliability Chart",
            "📘 Protocol & Judge Q&A",
        ]
    )

    # -------------------------------------------------------------------------
    # TAB 1: LIVE BREAK & RECOVER DEMO
    # -------------------------------------------------------------------------
    with tabs[0]:
        col_msg, col_info = st.columns([2, 1])
        with col_msg:
            if payload_type.startswith("Compact"):
                c1, c2, c3, c4 = st.columns(4)
                dev_id = c1.number_input("Machine ID", min_value=1, max_value=99, value=1)
                temp_c = c2.number_input("Temp (°C)", min_value=-20.0, max_value=200.0, value=65.4, step=0.5)
                stat_code = c3.selectbox(
                    "Status",
                    list(INDUSTRIAL_STATUS_CODES.keys()),
                    index=1,
                    format_func=lambda k: f"{k}: {INDUSTRIAL_STATUS_CODES[k]}",
                )
                err_code = c4.number_input("Error Code", min_value=0, max_value=99, value=4)
                telemetry = IndustrialTelemetry(
                    device_id=int(dev_id),
                    temperature_c=float(temp_c),
                    status_code=int(stat_code),
                    error_code=int(err_code),
                    priority=int(high_priority),
                )
                human_preview = telemetry.to_human_text()
                message_text = ""
                st.info(
                    f"**Compact Binary Payload:** `{len(telemetry.pack())} bytes` vs "
                    f"`{len(human_preview.encode('utf-8'))} bytes` plain text "
                    f"(**{(1 - len(telemetry.pack()) / len(human_preview.encode('utf-8')))*100:.1f}% airtime saved!**) → `{human_preview}`"
                )
            else:
                telemetry = None
                message_text = st.text_input(
                    "Message to Transmit",
                    value="M01, 65.4C, maintenance required, E04",
                    max_chars=120,
                )

        with col_info:
            st.markdown("#### Quick Demo Actions")
            run_head_to_head = st.button(
                "⚡ Transmit Head-to-Head (Fixed FSK vs AcoustiLink)",
                type="primary",
                use_container_width=True,
            )
            if op_mode.startswith("Live") and hw_status["available"]:
                live_tx_btn = st.button("🔊 Play AcoustiLink Frame on Speaker", use_container_width=True)
                live_rx_btn = st.button("🎙️ Record & Decode from Mic (6s)", use_container_width=True)
            else:
                live_tx_btn = False
                live_rx_btn = False

        if live_tx_btn:
            ambient = record_audio(1.0)
            dec, prof = ml_ctrl.select_mode_from_audio(ambient, distance_m=distance_m, high_priority=high_priority)
            tx = encode_message(
                message=message_text,
                telemetry=telemetry,
                mode=dec.mode,
                encrypt=encrypt_on,
                high_priority=high_priority,
            )
            st.success(f"Playing {dec.mode.name} ({tx.duration_sec:.2f}s) — {dec.rationale}")
            play_waveform(tx.waveform)

        if live_rx_btn:
            with st.spinner("Recording 6 seconds from microphone..."):
                rec = record_audio(6.0)
            res = decode_waveform(rec)
            if res.success:
                st.success(f"Decoded ({res.mode_name}, SNR {res.estimated_snr_db:.1f} dB): `{res.text}`")
            else:
                st.error(f"Decode failed: {res.error_reason}")

        if run_head_to_head:
            cfg = ChannelConfig(
                scenario=scenario,
                distance_m=distance_m,
                noise_rms=noise_rms,
                echo_strength=echo_strength,
            )
            rng = np.random.default_rng()

            # 1. Sense ambient noise
            _, ambient_1s, _ = simulate_channel(np.zeros(int(0.05 * SAMPLE_RATE), dtype=np.float32), cfg, rng=rng)
            noise_prof = extract_noise_features(ambient_1s)
            decision = ml_ctrl.select_mode(noise_prof, distance_m=distance_m, high_priority=high_priority)

            # 2. Run Fixed FSK Baseline (same message, same RMS power, same channel!)
            tx_fixed = encode_message(
                message=message_text,
                telemetry=telemetry,
                mode=MODES_BY_ID[FIXED_BASELINE_MODE_ID],
                encrypt=encrypt_on,
                high_priority=high_priority,
                use_fec=False,
            )
            rx_fixed, _, snr_fixed = simulate_channel(tx_fixed.waveform, cfg, rng=rng)
            res_fixed = decode_waveform(rx_fixed, use_fec=False, ground_truth_bits=tx_fixed.payload_bits)

            # 3. Run AcoustiLink ML Adaptive (with optional Self-Healing retry)
            chosen_mode = decision.mode
            tx_ai = encode_message(
                message=message_text,
                telemetry=telemetry,
                mode=chosen_mode,
                encrypt=encrypt_on,
                high_priority=high_priority,
                use_fec=True,
            )
            rx_ai, _, snr_ai = simulate_channel(tx_ai.waveform, cfg, rng=rng)
            res_ai = decode_waveform(rx_ai, use_fec=True, ground_truth_bits=tx_ai.payload_bits)
            total_ai_time = tx_ai.duration_sec
            retry_note = ""

            ladder: SelfHealingLadder = st.session_state.ladder
            ladder.sync_with_ml(chosen_mode.mode_id)
            next_mode, ladder_note = ladder.record_outcome(res_ai.success, snr_db=res_ai.estimated_snr_db)

            if not res_ai.success and enable_self_heal:
                retry_mode = MODES_BY_ID[min(5, max(chosen_mode.mode_id + 1, 4))]
                tx_ai = encode_message(
                    message=message_text,
                    telemetry=telemetry,
                    mode=retry_mode,
                    encrypt=encrypt_on,
                    high_priority=high_priority,
                    use_fec=True,
                )
                rx_ai, _, snr_ai = simulate_channel(tx_ai.waveform, cfg, rng=rng)
                res_ai = decode_waveform(rx_ai, use_fec=True, ground_truth_bits=tx_ai.payload_bits)
                total_ai_time += tx_ai.duration_sec
                _, ladder_note = ladder.record_outcome(res_ai.success, snr_db=res_ai.estimated_snr_db)
                retry_note = f"Auto-retried in {retry_mode.name}!"
                chosen_mode = retry_mode

            st.session_state.last_run = {
                "noise_prof": noise_prof,
                "decision": decision,
                "tx_fixed": tx_fixed,
                "rx_fixed": rx_fixed,
                "res_fixed": res_fixed,
                "snr_fixed": snr_fixed,
                "tx_ai": tx_ai,
                "rx_ai": rx_ai,
                "res_ai": res_ai,
                "snr_ai": snr_ai,
                "chosen_mode": chosen_mode,
                "total_ai_time": total_ai_time,
                "retry_note": retry_note,
                "ladder_note": ladder_note,
                "scenario": scenario,
                "distance_m": distance_m,
            }
            st.session_state.packet_log.insert(
                0,
                {
                    "Scenario": scenario,
                    "Dist (m)": distance_m,
                    "Fixed FSK": "PASS" if res_fixed.success else "FAIL",
                    "Fixed BER": f"{(res_fixed.raw_ber or 0):.4f}",
                    "AcoustiLink": "PASS" if res_ai.success else "FAIL",
                    "AI Mode": chosen_mode.name,
                    "RS Fixed": max(0, res_ai.rs_corrected_bytes),
                    "Est SNR (dB)": f"{res_ai.estimated_snr_db:.1f}",
                    "Goodput (bps)": f"{(tx_ai.useful_bits / total_ai_time) if res_ai.success else 0.0:.1f}",
                },
            )
            st.session_state.packet_log = st.session_state.packet_log[:20]

        if "last_run" in st.session_state:
            lr = st.session_state.last_run
            left, right = st.columns(2)

            with left:
                st.subheader("A. Conventional Fixed FSK (Baseline)")
                rf = lr["res_fixed"]
                if rf.success:
                    st.success(f"✅ CRC PASS — Decoded: `{rf.text}`")
                else:
                    st.error(f"❌ CRC FAIL — {rf.error_reason}")
                m1, m2, m3 = st.columns(3)
                m1.metric("Raw BER", f"{(rf.raw_ber or 0)*100:.2f}%")
                m2.metric("True SNR", f"{lr['snr_fixed']:.1f} dB")
                m3.metric("Airtime", f"{lr['tx_fixed'].duration_sec:.2f} s")
                st.caption("Listen to received Fixed FSK audio in room noise:")
                st.audio(_audio_to_wav_bytes(lr["rx_fixed"]), format="audio/wav")
                st.plotly_chart(
                    plot_spectrogram(lr["rx_fixed"], "Received Spectrogram — Fixed FSK (1.5/2.5 kHz)"),
                    use_container_width=True,
                )

            with right:
                st.subheader(f"B. AcoustiLink ML ({lr['chosen_mode'].name})")
                ra = lr["res_ai"]
                if ra.success:
                    extra = f" | {lr['retry_note']}" if lr["retry_note"] else ""
                    st.success(f"✅ CRC PASS{extra} — Decoded: `{ra.text}`")
                else:
                    st.error(f"❌ FAIL — {ra.error_reason}")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Raw BER", f"{(ra.raw_ber or 0)*100:.2f}%")
                m2.metric("RS Fixed", f"{max(0, ra.rs_corrected_bytes)} B")
                m3.metric("Est SNR", f"{ra.estimated_snr_db:.1f} dB")
                m4.metric("ML Latency", f"{lr['decision'].inference_time_ms:.2f} ms")
                st.caption(f"AI Rationale: {lr['decision'].rationale}")
                st.audio(_audio_to_wav_bytes(lr["rx_ai"]), format="audio/wav")
                st.plotly_chart(
                    plot_spectrogram(lr["rx_ai"], f"Received Spectrogram — AcoustiLink ({lr['chosen_mode'].short_label})"),
                    use_container_width=True,
                )

            if st.session_state.packet_log:
                st.subheader("Live Packet Log")
                st.dataframe(pd.DataFrame(st.session_state.packet_log), use_container_width=True, hide_index=True)

    # -------------------------------------------------------------------------
    # TAB 2: EXPLAINABLE AI & MODE LADDER
    # -------------------------------------------------------------------------
    with tabs[1]:
        st.subheader("Explainable AI (XAI): Why Did AcoustiLink Pick That Band & Speed?")
        if "last_run" in st.session_state:
            lr = st.session_state.last_run
            prof = lr["noise_prof"]
            dec = lr["decision"]

            c1, c2 = st.columns(2)
            with c1:
                band_df = pd.DataFrame(
                    {"Frequency Band": list(prof.band_db.keys()), "Noise Power (dB)": list(prof.band_db.values())}
                )
                fig_bands = px.bar(
                    band_df,
                    x="Frequency Band",
                    y="Noise Power (dB)",
                    title=f"Measured 12-Band Room Noise Spectrum ({lr['scenario']})",
                    color="Noise Power (dB)",
                    color_continuous_scale="YlOrRd",
                )
                fig_bands.update_layout(height=340, xaxis_tickangle=-35)
                st.plotly_chart(fig_bands, use_container_width=True)

            with c2:
                prob_df = pd.DataFrame(
                    {"Mode": list(dec.probabilities.keys()), "Confidence (%)": [p * 100 for p in dec.probabilities.values()]}
                )
                fig_prob = px.bar(
                    prob_df,
                    x="Mode",
                    y="Confidence (%)",
                    title="Random Forest Mode Confidence",
                    color="Confidence (%)",
                    color_continuous_scale="Teal",
                )
                fig_prob.update_layout(height=340, yaxis_range=[0, 105])
                st.plotly_chart(fig_prob, use_container_width=True)

            st.markdown("#### Top Local Decision Drivers (This Transmission)")
            drv_df = pd.DataFrame(
                [
                    {"Feature": lbl, "Local Attribution (%)": round(w * 100, 1), "Measured Value": round(val, 2)}
                    for lbl, w, val in dec.top_drivers
                ]
            )
            st.dataframe(drv_df, use_container_width=True, hide_index=True)
        else:
            st.info("Click **Transmit Head-to-Head** on Tab 1 to inspect live room noise and local XAI explanations.")

        st.divider()
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("#### Global Random Forest Feature Importance")
            imp = ml_ctrl.global_feature_importance()[:10]
            imp_df = pd.DataFrame({"Feature": [k for k, _ in imp], "Importance (%)": [v * 100 for _, v in imp]})
            fig_imp = px.bar(imp_df, x="Importance (%)", y="Feature", orientation="h", height=360)
            fig_imp.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_imp, use_container_width=True)

        with g2:
            st.markdown("#### Self-Healing Mode Ladder History")
            hist = st.session_state.ladder.history
            if hist:
                st.dataframe(pd.DataFrame(hist[::-1]), use_container_width=True, hide_index=True)
            else:
                st.caption("No ladder transitions recorded yet. Run transmissions on Tab 1 to watch automatic step-down and recovery.")

    # -------------------------------------------------------------------------
    # TAB 3: ONE-CLICK NOISE BENCHMARK
    # -------------------------------------------------------------------------
    with tabs[2]:
        st.subheader("One-Click Reproducible Head-to-Head Benchmark")
        st.caption(
            "Tests Fixed FSK (Raw), Fixed FSK (+RS FEC), Hand-Written Rule Table, and AcoustiLink ML "
            "under identical power, message payload, echo, and noise realizations — including completely UNSEEN mixed noise."
        )
        b1, b2, b3 = st.columns([1, 1, 2])
        b_trials = b1.slider("Trials per condition", min_value=5, max_value=25, value=10, step=5)
        b_dist = b2.slider("Benchmark Distance (m)", min_value=1.0, max_value=5.0, value=2.5, step=0.5)
        run_bench_btn = b3.button("▶ Run Live Noise Benchmark", type="primary", use_container_width=True)

        if run_bench_btn:
            with st.spinner(f"Running {b_trials * len(NOISE_SCENARIOS) * 4} matched-power acoustic trials..."):
                bench_df = run_noise_benchmark(
                    ml_ctrl,
                    scenarios=NOISE_SCENARIOS,
                    trials_per_cell=b_trials,
                    distance_m=b_dist,
                )
            st.session_state.bench_df = bench_df

        if "bench_df" in st.session_state:
            bdf = st.session_state.bench_df
            fig_psr = px.bar(
                bdf,
                x="Scenario",
                y="PSR (%)",
                color="Strategy",
                barmode="group",
                error_y="PSR SE (%)",
                title=f"Packet Success Rate (%) Across Noise Environments (Distance = {b_dist} m, ±1 SE)",
                height=400,
            )
            fig_psr.update_layout(yaxis_range=[0, 108])
            st.plotly_chart(fig_psr, use_container_width=True)

            fig_gp = px.bar(
                bdf,
                x="Scenario",
                y="Goodput (bps)",
                color="Strategy",
                barmode="group",
                title="Measured Useful Goodput (bps, accounting for airtime & retries)",
                height=360,
            )
            st.plotly_chart(fig_gp, use_container_width=True)

            st.dataframe(bdf, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇ Download Benchmark CSV",
                data=bdf.to_csv(index=False),
                file_name="acoustilink_noise_benchmark.csv",
                mime="text/csv",
            )

    # -------------------------------------------------------------------------
    # TAB 4: RANGE VS RELIABILITY CHART
    # -------------------------------------------------------------------------
    with tabs[3]:
        st.subheader("Headline Range vs. Reliability Experiment")
        st.caption(
            "Demonstrates how AcoustiLink's mode ladder and pure-software Acoustic Chirp Spread Spectrum + 3x soft combining "
            "extend usable acoustic distance well past conventional Fixed FSK (simulated at -6 dB/doubling path loss)."
        )
        r1, r2, r3 = st.columns([1, 1, 2])
        r_scenario = r1.selectbox("Background Noise", ["quiet", "fan", "speech", "machine"], index=1)
        r_trials = r2.slider("Packets per distance", min_value=5, max_value=20, value=8, step=1)
        run_range_btn = r3.button("▶ Run Distance Benchmark (1m → 12m)", type="primary", use_container_width=True)

        if run_range_btn:
            n_rms = 0.018 if r_scenario == "quiet" else 0.08
            with st.spinner("Running distance sweep from 1m to 12m..."):
                rdf = run_range_benchmark(
                    ml_ctrl,
                    distances_m=[1.0, 2.0, 3.0, 5.0, 8.0, 12.0],
                    scenario=r_scenario,
                    noise_rms=n_rms,
                    trials_per_cell=r_trials,
                )
            st.session_state.range_df = rdf

        if "range_df" in st.session_state:
            rdf = st.session_state.range_df
            usable = compute_usable_range(rdf, threshold_psr=90.0)
            cols = st.columns(len(usable))
            for col, (strat, dist_val) in zip(cols, usable.items()):
                col.metric(f"Usable Range (≥90% PSR)", f"{dist_val:.1f} m", help=strat)
                col.caption(strat)

            fig_range = px.line(
                rdf,
                x="Distance (m)",
                y="PSR (%)",
                color="Strategy",
                markers=True,
                error_y="PSR SE (%)",
                title=f"Packet Success Rate vs. Distance ({r_scenario} background, ±1 SE)",
                height=420,
            )
            fig_range.add_hline(y=90.0, line_dash="dash", line_color="red", annotation_text="90% Usable Threshold")
            fig_range.update_layout(yaxis_range=[-5, 108])
            st.plotly_chart(fig_range, use_container_width=True)
            st.dataframe(rdf, use_container_width=True, hide_index=True)

    # -------------------------------------------------------------------------
    # TAB 5: PROTOCOL & JUDGE Q&A
    # -------------------------------------------------------------------------
    with tabs[4]:
        st.subheader("Adaptive Mode Ladder Specification")
        ladder_df = pd.DataFrame(
            [
                {
                    "ID": m.mode_id,
                    "Mode": m.name,
                    "Modulation": m.modulation.upper(),
                    "Band (Hz)": f"{int(m.f0)}-{int(m.f1)}",
                    "Symbol (ms)": int(m.bit_duration * 1000),
                    "Repeats": m.repeats,
                    "RS Parity (B)": m.rs_nsym,
                    "Raw Rate (bps)": round(m.raw_bps, 1),
                    "Role": m.description,
                }
                for m in MODE_LADDER
            ]
        )
        st.dataframe(ladder_df, use_container_width=True, hide_index=True)

        st.markdown(
            """
### Acoustic Frame Structure
`[150ms Chirp Preamble] -> [20ms Guard] -> [3B Robust CSS Header (Mode + Flags + Len + CRC-8)] -> [20ms Guard] -> [Reed-Solomon FEC + optional AES-128-GCM + Src/Dst + Payload + CRC-16]`

### Honest Scope & Judge Q&A Cheat Sheet
- **Why not Bluetooth / Wi-Fi / QR codes?** Sound requires zero radio hardware, zero pairing, zero network credentials, and no line-of-sight — and physically stays inside the room (proximity-bound security).
- **Why only a few metres instead of kilometres?** Acoustic waves attenuate ~6 dB per doubling of distance in air. Short room-level range is a *feature* for onboarding and secure facilities; for km-scale links, the same ML link-adaptation controller transfers directly to LoRa radios (future work).
- **Why Random Forest instead of an if-else table?** We evaluate both head-to-head on held-out **mixed unseen noise** (speech + fan + machine whine) where rigid thresholds break down.
- **Privacy by design:** Ambient noise sensing keeps only 12 aggregate FFT band energies — no speech audio is ever saved or transmitted.
"""
        )


if __name__ == "__main__":
    main()
