"""
Run complete reproducible head-to-head AcoustiLink benchmarks and export CSVs + slide-ready PNG charts.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from acoustilink.benchmark import (
    compute_usable_range,
    run_noise_benchmark,
    run_range_benchmark,
)
from acoustilink.controller import DEFAULT_MODEL_PATH, AdaptiveMLController


def main() -> None:
    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)
    ctrl = AdaptiveMLController.load(DEFAULT_MODEL_PATH)

    print("[Benchmark 1/2] Running Noise-Environment Head-to-Head Benchmark (10 trials/cell)...")
    noise_df = run_noise_benchmark(ctrl, trials_per_cell=10, distance_m=2.5, seed=2026)
    noise_csv = out_dir / "noise_benchmark.csv"
    noise_df.to_csv(noise_csv, index=False)
    print(noise_df.to_string(index=False))

    # Plot Noise Benchmark PSR
    fig, ax = plt.subplots(figsize=(11, 4.8))
    scenarios = list(noise_df["Scenario"].unique())
    strategies = list(noise_df["Strategy"].unique())
    x = np.arange(len(scenarios))
    w = 0.19
    for idx, strat in enumerate(strategies):
        sub = noise_df[noise_df["Strategy"] == strat].set_index("Scenario").loc[scenarios]
        ax.bar(
            x + (idx - 1.5) * w,
            sub["PSR (%)"],
            width=w,
            yerr=sub["PSR SE (%)"],
            capsize=3,
            label=strat,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=20, ha="right")
    ax.set_ylabel("Packet Success Rate (%)")
    ax.set_ylim(0, 110)
    ax.set_title("AcoustiLink Head-to-Head Reliability Across Noise Environments (2.5 m, ±1 SE)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_dir / "noise_benchmark.png", dpi=160)
    plt.close(fig)

    print("\n[Benchmark 2/2] Running Headline Range-vs-Reliability Benchmark (1m -> 12m, fan noise)...")
    range_df = run_range_benchmark(
        ctrl,
        distances_m=[1.0, 2.0, 3.0, 5.0, 8.0, 12.0],
        scenario="fan",
        noise_rms=0.08,
        trials_per_cell=8,
        seed=4040,
    )
    range_csv = out_dir / "range_benchmark.csv"
    range_df.to_csv(range_csv, index=False)
    print(range_df.to_string(index=False))

    usable = compute_usable_range(range_df, threshold_psr=90.0)
    print("\nUsable Range (>= 90% Packet Success Rate):")
    for strat, dist in usable.items():
        print(f"  - {strat}: {dist:.1f} m")

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for strat in range_df["Strategy"].unique():
        sub = range_df[range_df["Strategy"] == strat]
        ax.errorbar(
            sub["Distance (m)"],
            sub["PSR (%)"],
            yerr=sub["PSR SE (%)"],
            marker="o",
            lw=2.2,
            capsize=4,
            label=strat,
        )
    ax.axhline(90.0, ls="--", color="#d62728", alpha=0.8, label="90% Usable Threshold")
    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("Packet Success Rate (%)")
    ax.set_ylim(-5, 108)
    ax.set_title("Headline Range vs. Reliability (Fan Noise Background, ±1 SE)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "range_benchmark.png", dpi=160)
    plt.close(fig)

    print(f"\nSaved CSVs and PNG plots to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
