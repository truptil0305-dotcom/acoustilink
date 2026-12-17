"""Real-Room Hardware Experiment Logger, Statistical Aggregator, and Slide Chart Exporter."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_REAL_LOG_PATH = Path(__file__).resolve().parent.parent / "data" / "real_room_results.csv"

REAL_LOG_COLUMNS: List[str] = [
    "timestamp_utc",
    "room_label",
    "distance_m",
    "noise_type",
    "strategy",
    "trial_num",
    "mode_used",
    "success",
    "crc_ok",
    "rs_corrected_bytes",
    "raw_ber",
    "est_snr_db",
    "airtime_sec",
    "goodput_bps",
    "retries",
    "ack_received",
    "notes",
]


@dataclass
class RealTrialRecord:
    """One real over-the-air hardware measurement recorded between two laptops (or loopback)."""
    room_label: str
    distance_m: float
    noise_type: str
    strategy: str            # "Fixed FSK (Baseline)", "AcoustiLink ML (Adaptive)", "Long-Range CSS"
    trial_num: int
    mode_used: str
    success: bool
    crc_ok: bool
    rs_corrected_bytes: int
    raw_ber: float
    est_snr_db: float
    airtime_sec: float
    goodput_bps: float
    retries: int = 0
    ack_received: bool = False
    notes: str = ""
    timestamp_utc: str = ""

    def to_dict(self) -> Dict:
        d = asdict(self)
        if not d["timestamp_utc"]:
            d["timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return d


def append_real_trial(record: RealTrialRecord, csv_path: Path = DEFAULT_REAL_LOG_PATH) -> Path:
    """Append a single real-room measurement to CSV (creating header if new)."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    row_df = pd.DataFrame([record.to_dict()], columns=REAL_LOG_COLUMNS)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    row_df.to_csv(csv_path, mode="a", header=write_header, index=False)
    return csv_path


def load_real_results(csv_path: Path = DEFAULT_REAL_LOG_PATH) -> pd.DataFrame:
    """Load real-room hardware results CSV into a typed DataFrame (empty if missing)."""
    csv_path = Path(csv_path)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return pd.DataFrame(columns=REAL_LOG_COLUMNS)
    df = pd.read_csv(csv_path)
    for col in ("success", "crc_ok", "ack_received"):
        if col in df.columns:
            df[col] = df[col].astype(bool)
    return df


def summarize_real_results(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate real-room hardware trials into PSR (%) +/- 1 SE, Mean BER, Goodput, and ACK %."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "Noise Type",
                "Distance (m)",
                "Strategy",
                "Trials",
                "PSR (%)",
                "PSR SE (%)",
                "Mean BER",
                "Goodput (bps)",
                "Mean SNR (dB)",
                "ACK Rate (%)",
            ]
        )

    rows: List[Dict] = []
    for (noise_type, dist_m, strat), grp in df.groupby(["noise_type", "distance_m", "strategy"]):
        n = len(grp)
        succ = grp["success"].astype(float).to_numpy()
        ack = grp["ack_received"].astype(float).to_numpy() if "ack_received" in grp else np.zeros(n)
        psr = float(np.mean(succ) * 100.0)
        psr_se = float(np.std(succ, ddof=1) / np.sqrt(n) * 100.0) if n > 1 else 0.0
        rows.append(
            {
                "Noise Type": str(noise_type),
                "Distance (m)": float(dist_m),
                "Strategy": str(strat),
                "Trials": int(n),
                "PSR (%)": round(psr, 1),
                "PSR SE (%)": round(psr_se, 1),
                "Mean BER": round(float(grp["raw_ber"].mean()), 4),
                "Goodput (bps)": round(float(grp["goodput_bps"].mean()), 2),
                "Mean SNR (dB)": round(float(grp["est_snr_db"].mean()), 1),
                "ACK Rate (%)": round(float(np.mean(ack) * 100.0), 1),
            }
        )
    return pd.DataFrame(rows).sort_values(["Noise Type", "Distance (m)", "Strategy"]).reset_index(drop=True)


def plot_real_room_summary(
    summary_df: pd.DataFrame,
    out_png: Path = Path("data/real_room_comparison.png"),
) -> Optional[Path]:
    """Export a slide-ready bar chart of real over-the-air Packet Success Rate (+/- 1 SE)."""
    if summary_df.empty:
        return None
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    summary_df = summary_df.copy()
    summary_df["Condition"] = summary_df["Noise Type"] + " @ " + summary_df["Distance (m)"].astype(str) + "m"
    conditions = list(summary_df["Condition"].unique())
    strategies = list(summary_df["Strategy"].unique())

    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(conditions))
    w = 0.8 / max(len(strategies), 1)
    for idx, strat in enumerate(strategies):
        sub = summary_df[summary_df["Strategy"] == strat].set_index("Condition")
        vals = [float(sub.loc[c, "PSR (%)"]) if c in sub.index else 0.0 for c in conditions]
        errs = [float(sub.loc[c, "PSR SE (%)"]) if c in sub.index else 0.0 for c in conditions]
        offset = (idx - (len(strategies) - 1) / 2.0) * w
        ax.bar(x + offset, vals, width=w, yerr=errs, capsize=3, label=strat)

    ax.set_xticks(x)
    ax.set_xticklabels(conditions, rotation=20, ha="right")
    ax.set_ylabel("Measured Packet Success Rate (%)")
    ax.set_ylim(0, 112)
    ax.set_title("AcoustiLink Real-Room Over-the-Air Hardware Results (±1 SE)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    return out_png
