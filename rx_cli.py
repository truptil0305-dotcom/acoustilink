"""CLI Receiver for AcoustiLink (live microphone capture or WAV file decoding)."""

import argparse
from pathlib import Path

from acoustilink.audio_io import load_wav, record_audio
from acoustilink.config import SAMPLE_RATE
from acoustilink.live_feed import publish_decoded_alert
from acoustilink.modem import decode_waveform


def main() -> None:
    parser = argparse.ArgumentParser(description="AcoustiLink Receiver CLI")
    parser.add_argument("--wav", type=Path, default=None, help="Decode from a recorded WAV file instead of live mic")
    parser.add_argument("--duration", type=float, default=8.0, help="Recording window duration in seconds (live mic)")
    args = parser.parse_args()

    if args.wav:
        rx, fs = load_wav(args.wav)
        print(f"[RX] Loaded {args.wav} ({len(rx)/fs:.2f}s @ {fs} Hz)")
    else:
        print(f"[RX] Listening on microphone for {args.duration:.1f}s...")
        rx = record_audio(args.duration, fs=SAMPLE_RATE)
        fs = SAMPLE_RATE

    res = decode_waveform(rx, fs=fs)
    if res.sync_found or res.success:
        publish_decoded_alert(res, room_label="CLI Receiver", ack_sent="NONE", source="rx_cli")
    print(
        f"[RX] Sync={res.sync_found} (peak={res.sync_peak_ratio:.1f}) | "
        f"Header={res.header_ok} ({res.mode_name}) | CRC={res.crc_ok} | "
        f"RS Fixed={res.rs_corrected_bytes}B | Est SNR={res.estimated_snr_db:.1f} dB | "
        f"Time={res.decode_time_ms:.1f} ms"
    )
    if res.success:
        flags = []
        if res.encrypted:
            flags.append("AES-128-GCM")
        if res.compact_telemetry:
            flags.append("COMPACT-6B")
        if res.high_priority:
            flags.append("CRITICAL")
        flag_str = f" [{' | '.join(flags)}]" if flags else ""
        print(f"[RX] Message (Src={res.src_addr} -> Dst={res.dst_addr}){flag_str}:")
        print(f"     {res.text}")
    else:
        print(f"[RX] Failed: {res.error_reason}")


if __name__ == "__main__":
    main()
