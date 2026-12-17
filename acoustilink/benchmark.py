"""Reproducible head-to-head benchmark engine: Fixed FSK vs Rule Table vs AcoustiLink ML vs Long-Range CSS."""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .channel import (
    NOISE_SCENARIOS,
    SCENARIO_DEFAULT_NOISE_RMS,
    ChannelConfig,
    simulate_channel,
)
from .config import FIXED_BASELINE_MODE_ID, MODES_BY_ID, SAMPLE_RATE, LinkMode
from .controller import AdaptiveMLController, RuleTableController
from .modem import decode_waveform, encode_message
from .noise import extract_noise_features
from .protocol import IndustrialTelemetry


@dataclass
class TrialOutcome:
    """Result of a single acoustic link transmission trial."""
    success: bool
    raw_ber: float
    goodput_bps: float
    airtime_sec: float
    retries: int
    mode_used: str
    rs_corrected: int
    true_snr_db: float
    est_snr_db: float


def run_single_trial(
    strategy: str,
    channel_cfg: ChannelConfig,
    ml_controller: Optional[AdaptiveMLController] = None,
    rule_controller: Optional[RuleTableController] = None,
    telemetry: Optional[IndustrialTelemetry] = None,
    message: str = "M01,65C,MAINT,E04",
    use_compact: bool = True,
    encrypt: bool = False,
    max_retries: int = 1,
    rng: Optional[np.random.Generator] = None,
) -> TrialOutcome:
    """
    Execute one end-to-end acoustic packet attempt under identical channel & power conditions.
    Strategies:
      - 'fixed_fsk_raw' : Fixed FSK (1.5/2.5 kHz, 100 bps), no FEC, no adaptation
      - 'fixed_fsk_fec' : Fixed FSK (1.5/2.5 kHz, 100 bps) + RS FEC, no adaptation
      - 'rule_table'    : Hand-written rule table + RS FEC
      - 'acoustilink_ml': Random Forest adaptive controller + RS FEC + self-healing retry
      - 'long_range_css': Dedicated Mode 5 Ultra-Long-Range CSS+Repetition + RS FEC
    """
    if rng is None:
        rng = np.random.default_rng()
    if telemetry is None and use_compact:
        telemetry = IndustrialTelemetry(device_id=1, temperature_c=65.4, status_code=1, error_code=4, priority=0)

    # 1. Sense ambient noise (1 second clip from the same channel environment)
    dummy = np.zeros(int(0.1 * SAMPLE_RATE), dtype=np.float32)
    _, ambient_1s, _ = simulate_channel(dummy, channel_cfg, rng=rng)
    noise_prof = extract_noise_features(ambient_1s)

    use_fec = strategy != "fixed_fsk_raw"
    allow_retry = strategy == "acoustilink_ml"

    # 2. Pick transmission mode according to strategy
    if strategy in ("fixed_fsk_raw", "fixed_fsk_fec"):
        mode: LinkMode = MODES_BY_ID[FIXED_BASELINE_MODE_ID]
    elif strategy == "rule_table":
        rc = rule_controller or RuleTableController()
        mode = rc.select_mode(noise_prof, distance_hint_m=channel_cfg.distance_m).mode
    elif strategy == "acoustilink_ml":
        if ml_controller is None or not ml_controller.is_trained:
            raise RuntimeError("Trained AdaptiveMLController required for acoustilink_ml benchmark.")
        mode = ml_controller.select_mode(noise_prof, distance_m=channel_cfg.distance_m).mode
    elif strategy == "long_range_css":
        mode = MODES_BY_ID[5]
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    total_airtime = 0.0
    retries_used = 0
    last_res = None
    last_snr = 0.0
    last_tx = None

    attempts = (1 + max_retries) if allow_retry else 1
    current_mode_id = mode.mode_id

    for attempt in range(attempts):
        cur_mode = MODES_BY_ID[current_mode_id]
        tx = encode_message(
            message="" if use_compact else message,
            telemetry=telemetry if use_compact else None,
            mode=cur_mode,
            encrypt=encrypt,
            use_fec=use_fec,
        )
        rx, _, true_snr = simulate_channel(tx.waveform, channel_cfg, rng=rng)
        res = decode_waveform(rx, use_fec=use_fec, ground_truth_bits=tx.payload_bits)

        total_airtime += tx.duration_sec
        last_res = res
        last_snr = true_snr
        last_tx = tx

        if res.success:
            break
        if attempt + 1 < attempts:
            retries_used += 1
            # Self-healing step-down: jump toward CSS on failure
            current_mode_id = min(5, max(current_mode_id + 1, 4))

    assert last_res is not None and last_tx is not None
    goodput = (last_tx.useful_bits / total_airtime) if (last_res.success and total_airtime > 0) else 0.0
    return TrialOutcome(
        success=last_res.success,
        raw_ber=last_res.raw_ber if last_res.raw_ber is not None else (0.0 if last_res.success else 0.5),
        goodput_bps=goodput,
        airtime_sec=total_airtime,
        retries=retries_used,
        mode_used=MODES_BY_ID[current_mode_id].name,
        rs_corrected=max(0, last_res.rs_corrected_bytes),
        true_snr_db=last_snr,
        est_snr_db=last_res.estimated_snr_db,
    )


def run_noise_benchmark(
    ml_controller: AdaptiveMLController,
    scenarios: Optional[List[str]] = None,
    trials_per_cell: int = 12,
    distance_m: float = 2.0,
    seed: int = 2026,
) -> pd.DataFrame:
    """
    Compare Fixed FSK (raw), Fixed FSK (+FEC), Rule Table, and AcoustiLink ML across noise types.
    Returns a clean summary DataFrame with PSR %, BER, Goodput (bps), and standard errors.
    """
    scenarios = scenarios or NOISE_SCENARIOS
    strategies = [
        ("fixed_fsk_raw", "Fixed FSK (No FEC)"),
        ("fixed_fsk_fec", "Fixed FSK (+RS FEC)"),
        ("rule_table", "Rule Table (If-Else)"),
        ("acoustilink_ml", "AcoustiLink ML (Adaptive)"),
    ]
    rule_ctrl = RuleTableController()
    rows: List[Dict] = []

    for s_idx, scenario in enumerate(scenarios):
        noise_rms = SCENARIO_DEFAULT_NOISE_RMS.get(scenario, 0.20)
        echo = 0.15 if scenario == "quiet" else 0.32
        cfg = ChannelConfig(
            scenario=scenario,
            distance_m=distance_m,
            noise_rms=noise_rms,
            echo_strength=echo,
        )

        for strat_key, strat_label in strategies:
            rng = np.random.default_rng(seed + s_idx * 100)
            outcomes = [
                run_single_trial(
                    strategy=strat_key,
                    channel_cfg=cfg,
                    ml_controller=ml_controller,
                    rule_controller=rule_ctrl,
                    rng=rng,
                )
                for _ in range(trials_per_cell)
            ]
            successes = np.array([1.0 if o.success else 0.0 for o in outcomes])
            bers = np.array([o.raw_ber for o in outcomes])
            goodputs = np.array([o.goodput_bps for o in outcomes])
            snrs = np.array([o.true_snr_db for o in outcomes])

            psr = float(np.mean(successes) * 100.0)
            psr_se = float(np.std(successes, ddof=1) / np.sqrt(len(successes)) * 100.0) if len(successes) > 1 else 0.0
            mode_counts = pd.Series([o.mode_used for o in outcomes]).value_counts()
            top_mode = str(mode_counts.index[0])

            rows.append(
                {
                    "Scenario": scenario,
                    "Strategy": strat_label,
                    "StrategyKey": strat_key,
                    "Trials": trials_per_cell,
                    "PSR (%)": round(psr, 1),
                    "PSR SE (%)": round(psr_se, 1),
                    "Mean BER": round(float(np.mean(bers)), 4),
                    "Goodput (bps)": round(float(np.mean(goodputs)), 2),
                    "Mean SNR (dB)": round(float(np.mean(snrs)), 1),
                    "Primary Mode": top_mode,
                }
            )

    return pd.DataFrame(rows)


def run_range_benchmark(
    ml_controller: AdaptiveMLController,
    distances_m: Optional[List[float]] = None,
    scenario: str = "fan",
    noise_rms: float = 0.07,
    trials_per_cell: int = 10,
    seed: int = 4040,
) -> pd.DataFrame:
    """
    Headline Range-vs-Reliability experiment across increasing distances (1m to 12m).
    Compares Fixed FSK, AcoustiLink ML Adaptive, and Dedicated Long-Range CSS+Repetition.
    """
    distances_m = distances_m or [1.0, 2.0, 3.0, 5.0, 8.0, 12.0]
    strategies = [
        ("fixed_fsk_raw", "Fixed FSK (Baseline)"),
        ("acoustilink_ml", "AcoustiLink ML (Adaptive)"),
        ("long_range_css", "AcoustiLink Long-Range CSS"),
    ]
    rows: List[Dict] = []

    for d_idx, dist in enumerate(distances_m):
        cfg = ChannelConfig(
            scenario=scenario,
            distance_m=dist,
            noise_rms=noise_rms,
            echo_strength=min(0.45, 0.15 + 0.03 * dist),
        )
        for strat_key, strat_label in strategies:
            rng = np.random.default_rng(seed + d_idx * 100)
            outcomes = [
                run_single_trial(
                    strategy=strat_key,
                    channel_cfg=cfg,
                    ml_controller=ml_controller,
                    rng=rng,
                )
                for _ in range(trials_per_cell)
            ]
            successes = np.array([1.0 if o.success else 0.0 for o in outcomes])
            goodputs = np.array([o.goodput_bps for o in outcomes])
            snrs = np.array([o.true_snr_db for o in outcomes])

            rows.append(
                {
                    "Distance (m)": dist,
                    "Strategy": strat_label,
                    "StrategyKey": strat_key,
                    "PSR (%)": round(float(np.mean(successes) * 100.0), 1),
                    "PSR SE (%)": round(
                        float(np.std(successes, ddof=1) / np.sqrt(len(successes)) * 100.0)
                        if len(successes) > 1
                        else 0.0,
                        1,
                    ),
                    "Goodput (bps)": round(float(np.mean(goodputs)), 2),
                    "Mean SNR (dB)": round(float(np.mean(snrs)), 1),
                }
            )

    return pd.DataFrame(rows)


def compute_usable_range(range_df: pd.DataFrame, threshold_psr: float = 90.0) -> Dict[str, float]:
    """Return farthest distance (m) at which each strategy achieves >= threshold_psr %."""
    usable: Dict[str, float] = {}
    for strat, group in range_df.groupby("Strategy"):
        passing = group[group["PSR (%)"] >= threshold_psr]
        usable[str(strat)] = float(passing["Distance (m)"].max()) if not passing.empty else 0.0
    return usable
