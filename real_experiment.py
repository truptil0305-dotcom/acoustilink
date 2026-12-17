"""
Real-Room Over-the-Air Hardware Experiment Runner & Automated CSV Logger.

Usage on TWO LAPTOPS at your hackathon table:
  # Laptop 2 (Receiver + Automated CSV Logger) — start FIRST:
  python real_experiment.py --role rx --room "Hall-A" --distance 2.0 --noise speech --strategy acoustilink_ml --trials 10 --with-ack

  # Laptop 1 (Sender) — start 1 second later:
  python real_experiment.py --role tx --distance 2.0 --strategy acoustilink_ml --trials 10 --with-ack

  # Single-laptop live speaker->mic loopback test:
  python real_experiment.py --role loopback --room "Desk" --distance 0.3 --noise quiet --strategy acoustilink_ml --trials 5

  # Print summary table & export slide PNG from logged real measurements:
  python real_experiment.py --role summary
"""

import argparse
from pathlib import Path
import time

import numpy as np

from acoustilink.ack import (
    detect_ack_or_nack,
    generate_ack_waveform,
    generate_nack_waveform,
)
from acoustilink.audio_io import (
    play_and_record,
    play_waveform,
    record_audio,
    record_until_frame_complete,
)
from acoustilink.config import FIXED_BASELINE_MODE_ID, MODES_BY_ID, SAMPLE_RATE
from acoustilink.controller import (
    DEFAULT_MODEL_PATH,
    AdaptiveMLController,
    SelfHealingLadder,
)
from acoustilink.modem import decode_waveform, encode_message
from acoustilink.protocol import IndustrialTelemetry
from acoustilink.real_logger import (
    DEFAULT_REAL_LOG_PATH,
    RealTrialRecord,
    append_real_trial,
    load_real_results,
    plot_real_room_summary,
    summarize_real_results,
)

STRATEGY_LABELS = {
    "fixed_fsk": "Fixed FSK (Baseline)",
    "acoustilink_ml": "AcoustiLink ML (Adaptive)",
    "long_range_css": "Long-Range CSS",
}


def _make_probe_telemetry(trial_num: int) -> IndustrialTelemetry:
    return IndustrialTelemetry(
        device_id=1,
        temperature_c=65.0 + (trial_num % 10) * 0.1,
        status_code=1,
        error_code=4,
        priority=0,
    )


def _select_tx_mode(strategy: str, distance_m: float, ctrl: AdaptiveMLController | None):
    if strategy == "fixed_fsk":
        return MODES_BY_ID[FIXED_BASELINE_MODE_ID], False
    if strategy == "long_range_css":
        return MODES_BY_ID[5], True
    assert ctrl is not None, "Trained model required for acoustilink_ml. Run train_model.py first."
    print("  [TX] Sensing room noise (1.0s)...")
    ambient = record_audio(1.0, fs=SAMPLE_RATE)
    dec, _ = ctrl.select_mode_from_audio(ambient, distance_m=distance_m)
    print(f"  [TX] {dec.rationale}")
    return dec.mode, True


def run_tx_batch(args: argparse.Namespace) -> None:
    ctrl = AdaptiveMLController.load(DEFAULT_MODEL_PATH) if DEFAULT_MODEL_PATH.exists() else None
    print(f"[REAL-EXP TX] Sending {args.trials} real trials | Strategy={args.strategy} | Dist={args.distance}m")

    for i in range(1, args.trials + 1):
        telem = _make_probe_telemetry(i)
        mode, use_fec = _select_tx_mode(args.strategy, args.distance, ctrl)
        ladder = SelfHealingLadder(current_mode_id=mode.mode_id)
        max_attempts = (1 + args.max_retries) if (args.with_ack and args.strategy == "acoustilink_ml") else 1

        for attempt in range(1, max_attempts + 1):
            cur_mode = MODES_BY_ID[ladder.current_mode_id]
            tx = encode_message(telemetry=telem, mode=cur_mode, encrypt=args.encrypt, use_fec=use_fec)
            print(f"[TX Trial {i}/{args.trials} | Att {attempt}] Playing {cur_mode.name} ({tx.duration_sec:.2f}s)...")
            play_waveform(tx.waveform, fs=SAMPLE_RATE, blocking=True)

            if args.with_ack:
                fb_audio = record_audio(args.ack_wait, fs=SAMPLE_RATE)
                fb = detect_ack_or_nack(fb_audio, fs=SAMPLE_RATE)
                print(f"  [TX Trial {i}] Feedback={fb.status} (ACK={fb.ack_peak_ratio}, NACK={fb.nack_peak_ratio})")
                if fb.status == "ACK":
                    break
                ladder.record_outcome(False)
                time.sleep(0.5)
            else:
                break

        time.sleep(args.gap)
    print("[REAL-EXP TX] Batch complete.")


def run_rx_batch(args: argparse.Namespace) -> None:
    label = STRATEGY_LABELS.get(args.strategy, args.strategy)
    ack_wave = generate_ack_waveform(fs=SAMPLE_RATE)
    nack_wave = generate_nack_waveform(fs=SAMPLE_RATE)
    use_fec = args.strategy != "fixed_fsk"

    print(
        f"[REAL-EXP RX] Logging {args.trials} trials to {args.csv} | "
        f"Room={args.room} | Dist={args.distance}m | Noise={args.noise} | Strategy={label}"
    )

    for i in range(1, args.trials + 1):
        expected_telem = _make_probe_telemetry(i)
        print(f"\n[RX Trial {i}/{args.trials}] Auto-trigger listening (timeout {args.listen_sec:.1f}s)...")
        rec = record_until_frame_complete(wait_timeout_sec=args.listen_sec, fs=SAMPLE_RATE)
        res = decode_waveform(rec, use_fec=use_fec)

        exact_ok = res.success and (res.telemetry == expected_telem or res.text == expected_telem.to_human_text())
        ack_sent = False
        if args.with_ack:
            time.sleep(0.30)
            if exact_ok:
                play_waveform(ack_wave, fs=SAMPLE_RATE, blocking=True)
                ack_sent = True
            elif res.sync_found:
                play_waveform(nack_wave, fs=SAMPLE_RATE, blocking=True)

        # Estimate airtime from mode if decoded, else nominal window
        if res.mode_id is not None:
            tx_ref = encode_message(
                telemetry=expected_telem,
                mode=MODES_BY_ID[res.mode_id],
                encrypt=args.encrypt,
                use_fec=use_fec,
            )
            airtime = tx_ref.duration_sec
            useful_bits = tx_ref.useful_bits
        else:
            airtime = args.listen_sec
            useful_bits = 48

        goodput = (useful_bits / airtime) if exact_ok else 0.0
        rec_obj = RealTrialRecord(
            room_label=args.room,
            distance_m=args.distance,
            noise_type=args.noise,
            strategy=label,
            trial_num=i,
            mode_used=res.mode_name,
            success=exact_ok,
            crc_ok=res.crc_ok,
            rs_corrected_bytes=max(0, res.rs_corrected_bytes),
            raw_ber=0.0 if exact_ok else 0.5,
            est_snr_db=round(res.estimated_snr_db, 1),
            airtime_sec=round(airtime, 2),
            goodput_bps=round(goodput, 2),
            retries=0,
            ack_received=ack_sent,
            notes=res.error_reason,
        )
        append_real_trial(rec_obj, csv_path=args.csv)
        status_icon = "✅ PASS" if exact_ok else f"❌ FAIL ({res.error_reason})"
        print(
            f"  [RX Trial {i}] {status_icon} | Mode={res.mode_name} | "
            f"SNR={res.estimated_snr_db:.1f} dB | RS Fixed={max(0, res.rs_corrected_bytes)}B"
        )

    print_summary(args.csv, args.out_png)


def run_loopback_batch(args: argparse.Namespace) -> None:
    """Single-laptop live speaker->mic loopback test that logs real hardware numbers automatically."""
    ctrl = AdaptiveMLController.load(DEFAULT_MODEL_PATH) if DEFAULT_MODEL_PATH.exists() else None
    label = STRATEGY_LABELS.get(args.strategy, args.strategy)
    print(f"[REAL-EXP LOOPBACK] Running {args.trials} live play+record trials -> {args.csv}")

    for i in range(1, args.trials + 1):
        telem = _make_probe_telemetry(i)
        mode, use_fec = _select_tx_mode(args.strategy, args.distance, ctrl)
        tx = encode_message(telemetry=telem, mode=mode, encrypt=args.encrypt, use_fec=use_fec)
        rec = play_and_record(tx.waveform, extra_tail_sec=0.5, fs=SAMPLE_RATE)
        res = decode_waveform(rec, use_fec=use_fec, ground_truth_bits=tx.payload_bits)
        exact_ok = res.success and (res.telemetry == telem)
        goodput = (tx.useful_bits / tx.duration_sec) if exact_ok else 0.0

        append_real_trial(
            RealTrialRecord(
                room_label=args.room,
                distance_m=args.distance,
                noise_type=args.noise,
                strategy=label,
                trial_num=i,
                mode_used=mode.name,
                success=exact_ok,
                crc_ok=res.crc_ok,
                rs_corrected_bytes=max(0, res.rs_corrected_bytes),
                raw_ber=round(res.raw_ber if res.raw_ber is not None else (0.0 if exact_ok else 0.5), 4),
                est_snr_db=round(res.estimated_snr_db, 1),
                airtime_sec=round(tx.duration_sec, 2),
                goodput_bps=round(goodput, 2),
                ack_received=False,
                notes="loopback" if exact_ok else res.error_reason,
            ),
            csv_path=args.csv,
        )
        print(
            f"[Loopback {i}/{args.trials}] {'✅ PASS' if exact_ok else '❌ FAIL'} | "
            f"Mode={mode.name} | BER={res.raw_ber} | SNR={res.estimated_snr_db:.1f} dB"
        )
        time.sleep(0.5)

    print_summary(args.csv, args.out_png)


def print_summary(csv_path: Path, out_png: Path) -> None:
    df = load_real_results(csv_path)
    if df.empty:
        print(f"[REAL-EXP SUMMARY] No trials logged yet at {csv_path}.")
        return
    summary = summarize_real_results(df)
    print("\n=== REAL-ROOM HARDWARE RESULTS SUMMARY ===")
    print(summary.to_string(index=False))
    saved = plot_real_room_summary(summary, out_png=out_png)
    if saved:
        print(f"\nExported slide chart to {saved}")


def main() -> None:
    parser = argparse.ArgumentParser(description="AcoustiLink Real-Room Over-the-Air Experiment Logger")
    parser.add_argument("--role", choices=["tx", "rx", "loopback", "summary"], required=True)
    parser.add_argument("--room", type=str, default="Hackathon-Hall")
    parser.add_argument("--distance", type=float, default=1.5)
    parser.add_argument("--noise", type=str, default="quiet", help="e.g. quiet, fan, speech, machine, crowd")
    parser.add_argument("--strategy", choices=["fixed_fsk", "acoustilink_ml", "long_range_css"], default="acoustilink_ml")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--listen-sec", type=float, default=8.0, help="RX capture window per trial (s)")
    parser.add_argument("--gap", type=float, default=2.0, help="TX pause between trials (s)")
    parser.add_argument("--with-ack", action="store_true", help="Enable two-way acoustic ACK/NACK feedback")
    parser.add_argument("--ack-wait", type=float, default=2.4)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--encrypt", action="store_true")
    parser.add_argument("--csv", type=Path, default=DEFAULT_REAL_LOG_PATH)
    parser.add_argument("--out-png", type=Path, default=Path("data/real_room_comparison.png"))
    args = parser.parse_args()

    if args.role == "tx":
        run_tx_batch(args)
    elif args.role == "rx":
        run_rx_batch(args)
    elif args.role == "loopback":
        run_loopback_batch(args)
    else:
        print_summary(args.csv, args.out_png)


if __name__ == "__main__":
    main()
