"""
Laptop 2 (Receiver): Two-Way Acoustic ACK/NACK Receiver CLI.
Listens on microphone -> decodes incoming frame -> verifies CRC-16 & AES-128-GCM ->
automatically plays an acoustic ACK chirp (if CRC PASS) or NACK chirp (if CRC FAIL) back to Laptop 1!
"""

import argparse
import time

from acoustilink.ack import generate_ack_waveform, generate_nack_waveform
from acoustilink.audio_io import play_waveform, record_until_frame_complete
from acoustilink.config import SAMPLE_RATE
from acoustilink.live_feed import publish_decoded_alert
from acoustilink.modem import decode_waveform


def main() -> None:
    parser = argparse.ArgumentParser(description="AcoustiLink Auto-Trigger Receiver with Two-Way Acoustic ACK/NACK")
    parser.add_argument("--wait-timeout", type=float, default=12.0, help="Max seconds to wait for incoming preamble per round")
    parser.add_argument("--rounds", type=int, default=4, help="Max rounds to listen (handles automatic retries)")
    parser.add_argument("--turnaround", type=float, default=0.25, help="Delay before playing ACK/NACK chirp (s)")
    parser.add_argument("--stop-on-success", action="store_true", help="Exit once a clean packet is ACKed")
    args = parser.parse_args()

    ack_wave = generate_ack_waveform(fs=SAMPLE_RATE)
    nack_wave = generate_nack_waveform(fs=SAMPLE_RATE)

    print(
        f"[RX-ACK] Auto-trigger ready! Waiting for preamble up to {args.wait_timeout:.0f}s "
        f"({args.rounds} round(s); exact frame duration locked automatically)..."
    )
    for r in range(1, args.rounds + 1):
        print(f"\n[RX-ACK Round {r}/{args.rounds}] Listening for incoming chirp preamble...")
        rec = record_until_frame_complete(wait_timeout_sec=args.wait_timeout, fs=SAMPLE_RATE)
        res = decode_waveform(rec, fs=SAMPLE_RATE)
        print(
            f"[RX-ACK Round {r}] Sync={res.sync_found} (peak={res.sync_peak_ratio:.1f}) | "
            f"Mode={res.mode_name} | CRC={res.crc_ok} | RS Fixed={res.rs_corrected_bytes}B | "
            f"Est SNR={res.estimated_snr_db:.1f} dB"
        )

        if res.success:
            print(f"✅ [RX-ACK] DECODED MESSAGE: {res.text}")
            publish_decoded_alert(res, room_label="Live Gateway", ack_sent="ACK SENT", source="reliable_rx")
            time.sleep(args.turnaround)
            print("[RX-ACK] Playing orthogonal acoustic ACK chirp back to Sender...")
            play_waveform(ack_wave, fs=SAMPLE_RATE, blocking=True)
            if args.stop_on_success:
                return
        elif res.sync_found:
            print(f"❌ [RX-ACK] Frame corrupted ({res.error_reason}). Playing acoustic NACK chirp...")
            publish_decoded_alert(res, room_label="Live Gateway", ack_sent="NACK SENT", source="reliable_rx")
            time.sleep(args.turnaround)
            play_waveform(nack_wave, fs=SAMPLE_RATE, blocking=True)
        else:
            print("[RX-ACK] Wait timeout expired — no preamble heard.")


if __name__ == "__main__":
    main()
