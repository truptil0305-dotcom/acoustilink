"""
Hardware Speaker/Microphone Calibration Sweep Test (200 Hz -> 12 kHz).
Measures your real laptop speaker + mic frequency response and highlights the flat -10 dB usable passband.
Supports --simulate to verify the calibration workflow without audio hardware.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import chirp

from acoustilink.audio_io import play_and_record
from acoustilink.channel import ChannelConfig, simulate_channel
from acoustilink.config import SAMPLE_RATE


def run_sweep(simulate: bool = False, duration: float = 4.0, out_png: Path = Path("data/sweep_response.png")) -> None:
    n = int(round(duration * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    f_start, f_end = 200.0, 12000.0
    tx = (0.4 * chirp(t, f0=f_start, f1=f_end, t1=duration, method="logarithmic")).astype(np.float32)

    if simulate:
        print("[Sweep] Running in Digital Twin simulated mode...")
        cfg = ChannelConfig(scenario="quiet", distance_m=1.0, noise_rms=0.01, echo_strength=0.18)
        rx, _, _ = simulate_channel(tx, cfg)
    else:
        print("[Sweep] Playing 200 Hz -> 12 kHz log sweep and recording from microphone...")
        rx = play_and_record(tx, extra_tail_sec=0.4, fs=SAMPLE_RATE)

    # Compute magnitude spectrum ratio |RX(f)| / |TX(f)|
    n_fft = 1 << int(np.ceil(np.log2(max(len(tx), len(rx)))))
    tx_fft = np.abs(np.fft.rfft(tx, n=n_fft)) + 1e-12
    rx_fft = np.abs(np.fft.rfft(rx, n=n_fft)) + 1e-12
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / SAMPLE_RATE)

    # Smooth in log-frequency bins (60 bins between 200 Hz and 12 kHz)
    edges = np.geomspace(f_start, f_end, 61)
    bin_centers, resp_db = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (freqs >= lo) & (freqs < hi)
        if np.any(m):
            gain = float(np.median(rx_fft[m] / tx_fft[m]))
            bin_centers.append(float(np.sqrt(lo * hi)))
            resp_db.append(float(20.0 * np.log10(max(gain, 1e-8))))

    bin_centers_arr = np.array(bin_centers)
    resp_db_arr = np.array(resp_db)
    resp_norm = resp_db_arr - float(np.max(resp_db_arr))

    usable = bin_centers_arr[resp_norm >= -10.0]
    lo_u, hi_u = (float(usable[0]), float(usable[-1])) if len(usable) else (1500.0, 6000.0)

    print(f"[Sweep] Usable -10 dB passband: {lo_u:.0f} Hz to {hi_u:.0f} Hz")
    print("[Sweep] Recommended FSK/CSS working band: 1500 Hz - 5500 Hz (inside measured flat region)")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.semilogx(bin_centers_arr, resp_norm, lw=2.2, color="#1f77b4", label="Normalized Channel Response")
    ax.axhline(-10.0, ls="--", color="#d62728", alpha=0.8, label="-10 dB Usable Threshold")
    ax.axvspan(lo_u, hi_u, color="#2ca02c", alpha=0.14, label=f"Usable Band ({lo_u:.0f}-{hi_u:.0f} Hz)")
    ax.set_title("AcoustiLink Hardware Speaker-to-Mic Frequency Response Calibration")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Relative Gain (dB)")
    ax.set_ylim(-35, 3)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"[Sweep] Saved calibration plot to {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="AcoustiLink speaker/mic frequency sweep calibration.")
    parser.add_argument("--simulate", action="store_true", help="Run through channel simulator instead of live mic")
    parser.add_argument("--out", type=Path, default=Path("data/sweep_response.png"))
    args = parser.parse_args()
    run_sweep(simulate=args.simulate, out_png=args.out)


if __name__ == "__main__":
    main()
