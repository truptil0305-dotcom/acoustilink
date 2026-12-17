"""Two-Way Acoustic ACK/NACK Chirp Signaling & Closed-Loop Auto-Retry Engine."""

from dataclasses import dataclass
import time
from typing import List, Optional, Tuple

import numpy as np
from scipy.signal import fftconvolve

from .channel import ChannelConfig, simulate_channel
from .config import MODES_BY_ID, SAMPLE_RATE, TX_RMS_TARGET, LinkMode
from .controller import AdaptiveMLController, SelfHealingLadder
from .modem import (
    DecodeResult,
    EncodedTransmission,
    _normalize_rms,
    decode_waveform,
    encode_message,
    generate_chirp_complex,
)
from .noise import extract_noise_features
from .protocol import IndustrialTelemetry

# Distinct high-band orthogonal chirp pairs (far from forward 1200->6000 Hz preamble)
ACK_F_LOW: float = 3800.0
ACK_F_HIGH: float = 6200.0
ACK_HALF_DURATION: float = 0.10  # 2 x 100 ms = 200 ms total (+26.8 dB processing gain)


def _generate_v_chirp_complex(inverted: bool = False, fs: int = SAMPLE_RATE) -> np.ndarray:
    """
    Generate a 200 ms orthogonal complex analytic feedback signature:
      inverted=False (ACK) : double UP-chirp   (3800->6200 Hz, 3800->6200 Hz)
      inverted=True  (NACK): double DOWN-chirp (6200->3800 Hz, 6200->3800 Hz)
    Using pure up vs pure down chirps eliminates the 50% cross-correlation sidelobe.
    """
    if not inverted:
        c = generate_chirp_complex(ACK_F_LOW, ACK_F_HIGH, ACK_HALF_DURATION, fs=fs, taper=True)
    else:
        c = generate_chirp_complex(ACK_F_HIGH, ACK_F_LOW, ACK_HALF_DURATION, fs=fs, taper=True)
    return np.concatenate([c, c])


def generate_ack_waveform(fs: int = SAMPLE_RATE) -> np.ndarray:
    """Generate real-valued acoustic ACK V-chirp with small silence padding."""
    sig = _normalize_rms(np.real(_generate_v_chirp_complex(inverted=False, fs=fs)), TX_RMS_TARGET)
    pad = np.zeros(int(round(0.04 * fs)), dtype=np.float32)
    return np.concatenate([pad, sig, pad])


def generate_nack_waveform(fs: int = SAMPLE_RATE) -> np.ndarray:
    """Generate real-valued acoustic NACK inverted-V-chirp with small silence padding."""
    sig = _normalize_rms(np.real(_generate_v_chirp_complex(inverted=True, fs=fs)), TX_RMS_TARGET)
    pad = np.zeros(int(round(0.04 * fs)), dtype=np.float32)
    return np.concatenate([pad, sig, pad])


@dataclass
class AckDetectResult:
    """Outcome of listening for a return acoustic ACK/NACK tone."""
    status: str              # "ACK", "NACK", or "TIMEOUT"
    ack_peak_ratio: float
    nack_peak_ratio: float
    detect_time_ms: float


def _normalized_peak_ratio(rx: np.ndarray, tpl: np.ndarray) -> float:
    n_tpl = len(tpl)
    if len(rx) < n_tpl + 8:
        return 0.0
    corr = np.abs(fftconvolve(rx, np.conj(tpl[::-1]), mode="valid"))
    energy = np.maximum(fftconvolve(rx * rx, np.ones(n_tpl, dtype=np.float64), mode="valid"), 1e-12)
    tpl_energy = float(np.sum(np.abs(tpl) ** 2))
    norm_corr = corr / np.sqrt(energy * tpl_energy)
    peak = float(np.max(norm_corr))
    med = float(np.median(norm_corr)) + 1e-12
    return peak / med


def detect_ack_or_nack(
    rx: np.ndarray,
    fs: int = SAMPLE_RATE,
    min_peak_ratio: float = 4.2,
) -> AckDetectResult:
    """
    Detect whether a recorded feedback window contains an ACK chirp, NACK chirp, or silence/TIMEOUT.
    Uses normalized FFT matched filtering for robustness against room noise and volume changes.
    """
    t0 = time.perf_counter()
    rx64 = np.asarray(rx, dtype=np.float64).ravel()
    ack_tpl = _generate_v_chirp_complex(inverted=False, fs=fs)
    nack_tpl = _generate_v_chirp_complex(inverted=True, fs=fs)

    ack_ratio = _normalized_peak_ratio(rx64, ack_tpl)
    nack_ratio = _normalized_peak_ratio(rx64, nack_tpl)

    if ack_ratio >= min_peak_ratio and ack_ratio > nack_ratio * 1.15:
        status = "ACK"
    elif nack_ratio >= min_peak_ratio and nack_ratio > ack_ratio * 1.15:
        status = "NACK"
    else:
        status = "TIMEOUT"

    return AckDetectResult(
        status=status,
        ack_peak_ratio=round(ack_ratio, 2),
        nack_peak_ratio=round(nack_ratio, 2),
        detect_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


@dataclass
class ClosedLoopAttempt:
    """Diagnostics for a single TX -> RX -> ACK/NACK attempt inside a closed-loop session."""
    attempt_num: int
    mode_name: str
    mode_id: int
    airtime_sec: float
    rx_decode: DecodeResult
    feedback_sent: str       # "ACK", "NACK", or "NONE"
    feedback_heard: AckDetectResult
    ladder_action: str


@dataclass
class ClosedLoopResult:
    """Full result of a closed-loop two-way acoustic ACK/auto-retry transmission."""
    delivered: bool
    acknowledged: bool
    total_attempts: int
    total_airtime_sec: float
    goodput_bps: float
    final_mode_name: str
    decoded_text: str
    attempts: List[ClosedLoopAttempt]
    last_tx: Optional[EncodedTransmission]
    last_rx_wave: Optional[np.ndarray]


def run_simulated_closed_loop(
    channel_cfg: ChannelConfig,
    ml_controller: Optional[AdaptiveMLController] = None,
    telemetry: Optional[IndustrialTelemetry] = None,
    message: str = "",
    start_mode_id: Optional[int] = None,
    encrypt: bool = False,
    high_priority: bool = False,
    max_retries: int = 3,
    force_first_attempt_burst_jam: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> ClosedLoopResult:
    """
    Simulate a complete two-way closed-loop acoustic exchange:
      TX senses noise -> picks mode -> transmits frame -> RX decodes ->
      RX sends acoustic ACK (if CRC OK) or NACK (if CRC fail) ->
      TX listens for ACK/NACK -> if NACK/TIMEOUT, SelfHealingLadder steps down and retries!
    """
    if rng is None:
        rng = np.random.default_rng()

    # 1. Initial mode selection
    if start_mode_id is not None:
        init_mode_id = start_mode_id
    elif ml_controller is not None and ml_controller.is_trained:
        _, amb, _ = simulate_channel(np.zeros(int(0.05 * SAMPLE_RATE), dtype=np.float32), channel_cfg, rng=rng)
        prof = extract_noise_features(amb)
        init_mode_id = ml_controller.select_mode(
            prof, distance_m=channel_cfg.distance_m, high_priority=high_priority
        ).mode.mode_id
    else:
        init_mode_id = 0

    ladder = SelfHealingLadder(current_mode_id=init_mode_id)
    attempts: List[ClosedLoopAttempt] = []
    total_airtime = 0.0
    delivered = False
    acknowledged = False
    final_text = ""
    last_tx: Optional[EncodedTransmission] = None
    last_rx: Optional[np.ndarray] = None

    for attempt_idx in range(1, max_retries + 2):
        cur_mode: LinkMode = MODES_BY_ID[ladder.current_mode_id]
        tx = encode_message(
            message=message,
            telemetry=telemetry,
            mode=cur_mode,
            encrypt=encrypt,
            high_priority=high_priority,
            use_fec=True,
        )

        # Forward channel (optionally inject a sudden loud burst jam on attempt 1 to demonstrate self-healing!)
        fwd_cfg = ChannelConfig(
            scenario=channel_cfg.scenario,
            distance_m=channel_cfg.distance_m,
            noise_rms=channel_cfg.noise_rms * (4.5 if (force_first_attempt_burst_jam and attempt_idx == 1) else 1.0),
            echo_strength=channel_cfg.echo_strength,
            apply_hardware_filter=channel_cfg.apply_hardware_filter,
        )
        rx_wave, _, _ = simulate_channel(tx.waveform, fwd_cfg, rng=rng)
        dec = decode_waveform(rx_wave, use_fec=True, ground_truth_bits=tx.payload_bits)

        total_airtime += tx.duration_sec
        last_tx = tx
        last_rx = rx_wave

        # Return acoustic ACK/NACK channel (RX -> TX)
        if dec.success:
            delivered = True
            final_text = dec.text
            fb_sent = "ACK"
            fb_wave = generate_ack_waveform()
        elif dec.sync_found:
            fb_sent = "NACK"
            fb_wave = generate_nack_waveform()
        else:
            fb_sent = "NONE"
            fb_wave = np.zeros(int(0.4 * SAMPLE_RATE), dtype=np.float32)

        fb_rx, _, _ = simulate_channel(fb_wave, channel_cfg, rng=rng)
        fb_res = detect_ack_or_nack(fb_rx)
        total_airtime += len(fb_wave) / SAMPLE_RATE

        ack_ok = fb_res.status == "ACK"
        _, ladder_note = ladder.record_outcome(ack_ok, snr_db=dec.estimated_snr_db)

        attempts.append(
            ClosedLoopAttempt(
                attempt_num=attempt_idx,
                mode_name=cur_mode.name,
                mode_id=cur_mode.mode_id,
                airtime_sec=round(tx.duration_sec, 2),
                rx_decode=dec,
                feedback_sent=fb_sent,
                feedback_heard=fb_res,
                ladder_action=ladder_note,
            )
        )

        if ack_ok:
            acknowledged = True
            break

    useful_bits = last_tx.useful_bits if last_tx is not None else 0
    goodput = (useful_bits / total_airtime) if (delivered and total_airtime > 0) else 0.0
    return ClosedLoopResult(
        delivered=delivered,
        acknowledged=acknowledged,
        total_attempts=len(attempts),
        total_airtime_sec=round(total_airtime, 2),
        goodput_bps=round(goodput, 2),
        final_mode_name=attempts[-1].mode_name if attempts else "NONE",
        decoded_text=final_text,
        attempts=attempts,
        last_tx=last_tx,
        last_rx_wave=last_rx,
    )
