"""
Laptop 1 (Sender): Closed-Loop Two-Way Acoustic ACK & Automatic Self-Healing Retry CLI.
Plays frame -> listens on mic for Laptop 2's acoustic ACK chirp -> if NACK/timeout, steps down
the mode ladder and automatically retransmits!
"""

import argparse
import time

import numpy as np

from acoustilink.ack import (
    detect_ack_or_nack,
    run_simulated_closed_loop,
)
from acoustilink.audio_io import play_waveform, record_audio
from acoustilink.channel import SCENARIO_DEFAULT_NOISE_RMS, ChannelConfig
from acoustilink.config import MODES_BY_ID, SAMPLE_RATE
from acoustilink.controller import (
    DEFAULT_MODEL_PATH,
    AdaptiveMLController,
    SelfHealingLadder,
)
from acoustilink.modem import encode_message
from acoustilink.protocol import IndustrialTelemetry


def main() -> None:
    parser = argparse.ArgumentParser(description="AcoustiLink Closed-Loop Sender with Two-Way Acoustic ACK & Auto-Retry")
    parser.add_argument("--message", type=str, default="M01, 65.4C, maintenance required, E04")
    parser.add_argument("--compact", action="store_true", help="Send 6-byte compact industrial telemetry record")
    parser.add_argument("--encrypt", action="store_true", help="Encrypt payload with AES-128-GCM")
    parser.add_argument("--priority", action="store_true", help="Mark as CRITICAL priority")
    parser.add_argument("--mode", type=int, default=-1, help="Start mode ID (0..5), or -1 for ML auto-select")
    parser.add_argument("--distance", type=float, default=2.0, help="Estimated distance (m)")
    parser.add_argument("--max-retries", type=int, default=3, help="Maximum automatic retries on NACK/timeout")
    parser.add_argument("--ack-wait", type=float, default=3.5, help="Seconds to listen for acoustic ACK chirp")
    parser.add_argument("--sim", action="store_true", help="Simulate full two-way TX->RX->ACK loop without hardware")
    parser.add_argument("--scenario", type=str, default="machine", help="Noise scenario (for --sim)")
    parser.add_argument("--burst-jam", action="store_true", help="Inject sudden noise burst on attempt 1 (for --sim)")
    args = parser.parse_args()

    telemetry = (
        IndustrialTelemetry(device_id=1, temperature_c=65.4, status_code=1, error_code=4, priority=int(args.priority))
        if args.compact
        else None
    )
    ctrl = AdaptiveMLController.load(DEFAULT_MODEL_PATH) if DEFAULT_MODEL_PATH.exists() else None

    if args.sim:
        cfg = ChannelConfig(
            scenario=args.scenario,
            distance_m=args.distance,
            noise_rms=SCENARIO_DEFAULT_NOISE_RMS.get(args.scenario, 0.22),
            echo_strength=0.30,
        )
        res = run_simulated_closed_loop(
            channel_cfg=cfg,
            ml_controller=ctrl,
            telemetry=telemetry,
            message=args.message,
            start_mode_id=args.mode if args.mode >= 0 else None,
            encrypt=args.encrypt,
            high_priority=args.priority,
            max_retries=args.max_retries,
            force_first_attempt_burst_jam=args.burst_jam,
        )
        for att in res.attempts:
            print(
                f"[Attempt {att.attempt_num}] Mode={att.mode_name} ({att.airtime_sec:.2f}s) | "
                f"RX CRC={att.rx_decode.crc_ok} | RX Sent={att.feedback_sent} | "
                f"TX Heard={att.feedback_heard.status} (ACK peak={att.feedback_heard.ack_peak_ratio}, "
                f"NACK peak={att.feedback_heard.nack_peak_ratio}) | {att.ladder_action}"
            )
        print(
            f"\n[CLOSED-LOOP RESULT] Delivered={res.delivered} | Acknowledged={res.acknowledged} | "
            f"Attempts={res.total_attempts} | Goodput={res.goodput_bps:.2f} bps | Msg={res.decoded_text}"
        )
        return

    # Live two-laptop closed-loop mode
    if args.mode >= 0:
        start_id = args.mode
        print(f"[TX] Starting in manual mode: {MODES_BY_ID[start_id].name}")
    else:
        assert ctrl is not None, "Trained model not found. Run train_model.py first."
        print("[TX] Sensing room noise for 1.0 second...")
        ambient = record_audio(1.0, fs=SAMPLE_RATE)
        dec, _ = ctrl.select_mode_from_audio(ambient, distance_m=args.distance, high_priority=args.priority)
        start_id = dec.mode.mode_id
        print(f"[TX] {dec.rationale}")

    ladder = SelfHealingLadder(current_mode_id=start_id)
    for attempt in range(1, args.max_retries + 2):
        mode = MODES_BY_ID[ladder.current_mode_id]
        tx = encode_message(
            message=args.message,
            telemetry=telemetry,
            mode=mode,
            encrypt=args.encrypt,
            high_priority=args.priority,
            use_fec=True,
        )
        print(f"\n[TX Attempt {attempt}] Playing {mode.name} ({tx.duration_sec:.2f}s)...")
        play_waveform(tx.waveform, fs=SAMPLE_RATE, blocking=True)

        print(f"[TX Attempt {attempt}] Listening {args.ack_wait:.1f}s for acoustic ACK/NACK chirp from Receiver...")
        fb_audio = record_audio(args.ack_wait, fs=SAMPLE_RATE)
        fb = detect_ack_or_nack(fb_audio, fs=SAMPLE_RATE)
        _, note = ladder.record_outcome(fb.status == "ACK")
        print(
            f"[TX Attempt {attempt}] Feedback={fb.status} "
            f"(ACK peak={fb.ack_peak_ratio}, NACK peak={fb.nack_peak_ratio}) -> {note}"
        )
        if fb.status == "ACK":
            print("\n✅ [TX] CONFIRMED: Acoustic ACK received! Message delivered cleanly.")
            return
        if attempt <= args.max_retries:
            print("[TX] Self-healing: stepping down mode ladder and retransmitting in 0.8s...")
            time.sleep(0.8)

    print("\n❌ [TX] Max retries exhausted without receiving acoustic ACK.")


if __name__ == "__main__":
    main()
