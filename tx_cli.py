"""CLI Transmitter for AcoustiLink (live speaker playback, WAV export, or simulated end-to-end test)."""

import argparse
from pathlib import Path

from acoustilink.audio_io import play_waveform, record_audio, save_wav
from acoustilink.channel import (
    SCENARIO_DEFAULT_NOISE_RMS,
    ChannelConfig,
    simulate_channel,
)
from acoustilink.config import MODES_BY_ID, SAMPLE_RATE
from acoustilink.controller import DEFAULT_MODEL_PATH, AdaptiveMLController
from acoustilink.modem import decode_waveform, encode_message
from acoustilink.protocol import IndustrialTelemetry


def main() -> None:
    parser = argparse.ArgumentParser(description="AcoustiLink Transmitter CLI")
    parser.add_argument("--message", type=str, default="M01, 65.4C, maintenance required, E04")
    parser.add_argument("--compact", action="store_true", help="Send 6-byte compact industrial telemetry record")
    parser.add_argument("--encrypt", action="store_true", help="Encrypt payload with AES-128-GCM")
    parser.add_argument("--priority", action="store_true", help="Mark as CRITICAL priority")
    parser.add_argument("--mode", type=int, default=-1, help="Manual mode ID (0..5), or -1 for ML auto-select")
    parser.add_argument("--distance", type=float, default=2.0, help="Estimated distance (m)")
    parser.add_argument("--scenario", type=str, default="machine", help="Simulated noise scenario (when --sim)")
    parser.add_argument("--sim", action="store_true", help="Run full simulated room round-trip (no speaker needed)")
    parser.add_argument("--out-wav", type=Path, default=None, help="Save transmitted audio to WAV file")
    args = parser.parse_args()

    telemetry = (
        IndustrialTelemetry(device_id=1, temperature_c=65.4, status_code=1, error_code=4, priority=int(args.priority))
        if args.compact
        else None
    )

    if args.mode >= 0:
        chosen_mode = MODES_BY_ID[args.mode]
        print(f"[TX] Manual mode: {chosen_mode.name} ({chosen_mode.short_label})")
    else:
        ctrl = AdaptiveMLController.load(DEFAULT_MODEL_PATH)
        if args.sim:
            cfg_probe = ChannelConfig(
                scenario=args.scenario,
                distance_m=args.distance,
                noise_rms=SCENARIO_DEFAULT_NOISE_RMS.get(args.scenario, 0.20),
            )
            _, ambient, _ = simulate_channel(
                __import__("numpy").zeros(int(0.05 * SAMPLE_RATE), dtype="float32"), cfg_probe
            )
        else:
            print("[TX] Sensing ambient room noise for 1.0 second...")
            ambient = record_audio(1.0, fs=SAMPLE_RATE)
        decision, _ = ctrl.select_mode_from_audio(ambient, distance_m=args.distance, high_priority=args.priority)
        chosen_mode = decision.mode
        print(f"[TX] {decision.rationale} (inference: {decision.inference_time_ms:.2f} ms)")

    tx = encode_message(
        message=args.message,
        telemetry=telemetry,
        mode=chosen_mode,
        encrypt=args.encrypt,
        high_priority=args.priority,
    )
    print(
        f"[TX] Encoded {tx.raw_payload_bytes}B raw -> {tx.fec_payload_bytes}B FEC | "
        f"Airtime: {tx.duration_sec:.2f}s | Mode: {chosen_mode.name}"
    )

    if args.out_wav:
        save_wav(args.out_wav, tx.waveform, fs=SAMPLE_RATE)
        print(f"[TX] Saved waveform to {args.out_wav}")

    if args.sim:
        cfg = ChannelConfig(
            scenario=args.scenario,
            distance_m=args.distance,
            noise_rms=SCENARIO_DEFAULT_NOISE_RMS.get(args.scenario, 0.20),
            echo_strength=0.30,
        )
        rx, _, true_snr = simulate_channel(tx.waveform, cfg)
        res = decode_waveform(rx, ground_truth_bits=tx.payload_bits)
        print(
            f"[SIM RX] Success={res.success} | CRC={res.crc_ok} | RS Fixed={res.rs_corrected_bytes}B | "
            f"True SNR={true_snr:.1f} dB | Est SNR={res.estimated_snr_db:.1f} dB | "
            f"BER={res.raw_ber:.4f} | Decode={res.decode_time_ms:.1f} ms"
        )
        if res.success:
            print(f"[SIM RX] Decoded Message: {res.text}")
        else:
            print(f"[SIM RX] Failure Reason: {res.error_reason}")
    elif not args.out_wav:
        print("[TX] Playing acoustic frame through speaker...")
        play_waveform(tx.waveform, fs=SAMPLE_RATE)
        print("[TX] Transmission complete.")


if __name__ == "__main__":
    main()
