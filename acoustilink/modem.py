"""Core Acoustic Modem DSP Engine: Continuous-Phase FSK, Chirp Spread Spectrum, and Preamble Sync."""

from dataclasses import dataclass
import time
from typing import Optional, Tuple

import numpy as np
from scipy.signal import fftconvolve

from .config import (
    DEFAULT_AES_KEY,
    GUARD_DURATION,
    HEADER_BIT_DURATION,
    HEADER_BITS,
    HEADER_F0,
    HEADER_F1,
    MODES_BY_ID,
    PREAMBLE_DURATION,
    PREAMBLE_F0,
    PREAMBLE_F1,
    SAMPLE_RATE,
    TX_RMS_TARGET,
    LinkMode,
)
from .protocol import (
    FrameHeader,
    IndustrialTelemetry,
    ParsedPacket,
    bits_to_bytes,
    build_packet,
    bytes_to_bits,
    parse_packet,
)


def _hann_taper(n: int, edge_frac: float = 0.08) -> np.ndarray:
    """Generate a smooth Tukey-like taper window to eliminate speaker switching clicks."""
    w = np.ones(n, dtype=np.float64)
    edge = max(1, int(n * edge_frac))
    if 2 * edge < n:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(edge) / edge))
        w[:edge] = ramp
        w[-edge:] = ramp[::-1]
    return w


def _normalize_rms(sig: np.ndarray, target_rms: float = TX_RMS_TARGET) -> np.ndarray:
    """Normalize waveform to exact target RMS power for fair matched-power comparisons."""
    rms = float(np.sqrt(np.mean(sig ** 2)))
    if rms < 1e-12:
        return sig.astype(np.float32)
    out = sig * (target_rms / rms)
    # Soft-protect DAC headroom against accidental clipping
    peak = float(np.max(np.abs(out)))
    if peak > 0.98:
        out = out * (0.98 / peak)
    return out.astype(np.float32)


def generate_chirp_complex(
    f0: float,
    f1: float,
    duration: float,
    fs: int = SAMPLE_RATE,
    taper: bool = True,
) -> np.ndarray:
    """Generate a complex analytic linear chirp exp(j * phi(t)) from f0 to f1."""
    n = int(round(fs * duration))
    t = np.arange(n, dtype=np.float64) / fs
    k = (f1 - f0) / duration
    phase = 2.0 * np.pi * (f0 * t + 0.5 * k * t * t)
    chirp = np.exp(1j * phase)
    if taper:
        chirp = chirp * _hann_taper(n, edge_frac=0.06)
    return chirp


def generate_preamble(fs: int = SAMPLE_RATE) -> np.ndarray:
    """Generate real-valued wideband linear chirp preamble normalized to TX_RMS_TARGET."""
    c = np.real(generate_chirp_complex(PREAMBLE_F0, PREAMBLE_F1, PREAMBLE_DURATION, fs=fs))
    return _normalize_rms(c, TX_RMS_TARGET)


def modulate_fsk(
    bits: np.ndarray,
    f0: float,
    f1: float,
    bit_duration: float,
    repeats: int = 1,
    fs: int = SAMPLE_RATE,
) -> np.ndarray:
    """Continuous-phase Binary FSK modulator with optional symbol repetition."""
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    if repeats > 1:
        bits = np.tile(bits, repeats)
    n_sym = int(round(fs * bit_duration))
    total_n = len(bits) * n_sym
    freqs = np.repeat(np.where(bits == 1, f1, f0), n_sym).astype(np.float64)
    # Continuous phase accumulation eliminates abrupt clicks between bits
    phase = 2.0 * np.pi * np.cumsum(freqs) / fs
    sig = np.sin(phase)
    # Taper very start and end of burst
    sig *= _hann_taper(total_n, edge_frac=min(0.05, 64.0 / max(total_n, 1)))
    return _normalize_rms(sig, TX_RMS_TARGET)


def demodulate_fsk(
    rx: np.ndarray,
    num_bits: int,
    f0: float,
    f1: float,
    bit_duration: float,
    repeats: int = 1,
    fs: int = SAMPLE_RATE,
) -> Tuple[np.ndarray, float]:
    """
    Vectorized non-coherent quadrature energy FSK demodulator with soft combining across repeats.
    Returns (hard_bits, mean_confidence_margin).
    """
    if num_bits <= 0:
        return np.zeros(0, dtype=np.uint8), 0.0
    n_sym = int(round(fs * bit_duration))
    total_syms = num_bits * repeats
    needed = total_syms * n_sym
    if len(rx) < needed:
        rx = np.pad(rx, (0, needed - len(rx)))

    t = np.arange(n_sym, dtype=np.float64) / fs
    trim = max(0, int(n_sym * 0.05))
    if n_sym - 2 * trim < 8:
        trim = 0
    t_use = t[trim : n_sym - trim]
    ref0 = np.exp(-2j * np.pi * f0 * t_use)
    ref1 = np.exp(-2j * np.pi * f1 * t_use)

    frames = rx[:needed].reshape(repeats, num_bits, n_sym)[:, :, trim : n_sym - trim]
    e0 = np.abs(frames @ ref0)
    e1 = np.abs(frames @ ref1)
    denom = e0 + e1 + 1e-12
    scores = np.sum((e1 - e0) / denom, axis=0)
    mean_conf = float(np.mean(np.abs(e1 - e0) / denom))
    return (scores >= 0.0).astype(np.uint8), mean_conf


def modulate_css(
    bits: np.ndarray,
    f0: float,
    f1: float,
    bit_duration: float,
    repeats: int = 1,
    fs: int = SAMPLE_RATE,
) -> np.ndarray:
    """
    LoRa-inspired Chirp Spread Spectrum (CSS) modulator:
      bit 1 -> up-chirp (f0 -> f1)
      bit 0 -> down-chirp (f1 -> f0)
    Provides 10*log10(B * T * repeats) dB processing gain against noise & narrowband interference.
    """
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    if repeats > 1:
        bits = np.tile(bits, repeats)
    up = np.real(generate_chirp_complex(f0, f1, bit_duration, fs=fs, taper=True))
    down = np.real(generate_chirp_complex(f1, f0, bit_duration, fs=fs, taper=True))
    if len(bits) == 0:
        return np.zeros(0, dtype=np.float32)
    mat = np.where(bits[:, None] == 1, up[None, :], down[None, :])
    return _normalize_rms(mat.ravel(), TX_RMS_TARGET)


def demodulate_css(
    rx: np.ndarray,
    num_bits: int,
    f0: float,
    f1: float,
    bit_duration: float,
    repeats: int = 1,
    fs: int = SAMPLE_RATE,
    jitter_samples: int = 4,
) -> Tuple[np.ndarray, float]:
    """
    Vectorized non-coherent quadrature matched-filter CSS demodulator with soft combining and jitter tolerance.
    """
    if num_bits <= 0:
        return np.zeros(0, dtype=np.uint8), 0.0
    n_sym = int(round(fs * bit_duration))
    total_syms = num_bits * repeats
    needed = total_syms * n_sym

    up_tpl = np.conj(generate_chirp_complex(f0, f1, bit_duration, fs=fs, taper=True))
    down_tpl = np.conj(generate_chirp_complex(f1, f0, bit_duration, fs=fs, taper=True))

    # Pad both ends so +/- jitter shifts are always in bounds
    pad = jitter_samples + 2
    rx_padded = np.pad(rx, (pad, max(0, needed + pad - len(rx))))

    best_up = np.zeros((repeats, num_bits), dtype=np.float64)
    best_down = np.zeros((repeats, num_bits), dtype=np.float64)
    for d in range(-jitter_samples, jitter_samples + 1, 2):
        start = pad + d
        frames = rx_padded[start : start + needed].reshape(repeats, num_bits, n_sym)
        c_up = np.abs(frames @ up_tpl)
        c_dn = np.abs(frames @ down_tpl)
        best_up = np.maximum(best_up, c_up)
        best_down = np.maximum(best_down, c_dn)

    denom = best_up + best_down + 1e-12
    scores = np.sum((best_up - best_down) / denom, axis=0)
    mean_conf = float(np.mean(np.abs(best_up - best_down) / denom))
    return (scores >= 0.0).astype(np.uint8), mean_conf


def detect_preamble(
    rx: np.ndarray,
    fs: int = SAMPLE_RATE,
    min_peak_ratio: float = 4.0,
) -> Tuple[Optional[int], float, float]:
    """
    Locate preamble chirp start index using normalized analytic matched filtering.
    Returns: (start_sample_idx or None, peak_to_median_ratio, estimated_snr_db).
    """
    rx = np.asarray(rx, dtype=np.float64)
    tpl = generate_chirp_complex(PREAMBLE_F0, PREAMBLE_F1, PREAMBLE_DURATION, fs=fs, taper=True)
    n_pre = len(tpl)
    if len(rx) < n_pre + 16:
        return None, 0.0, -30.0

    # Matched filter via FFT convolution with time-reversed conjugate template
    mf_kernel = np.conj(tpl[::-1])
    corr = np.abs(fftconvolve(rx, mf_kernel, mode="valid"))

    # Local RMS normalization prevents loud noise bursts from creating false triggers
    energy_kernel = np.ones(n_pre, dtype=np.float64)
    local_energy = np.maximum(fftconvolve(rx * rx, energy_kernel, mode="valid"), 1e-12)
    tpl_energy = float(np.sum(np.abs(tpl) ** 2))
    norm_corr = corr / np.sqrt(local_energy * tpl_energy)

    peak_idx = int(np.argmax(norm_corr))
    peak_val = float(norm_corr[peak_idx])
    med_val = float(np.median(norm_corr)) + 1e-12
    peak_ratio = peak_val / med_val

    if peak_ratio < min_peak_ratio:
        return None, peak_ratio, -25.0

    # Estimate received SNR from preamble power vs surrounding noise floor
    pre_seg = rx[peak_idx : peak_idx + n_pre]
    sig_plus_noise_pwr = float(np.mean(pre_seg ** 2))

    # Measure noise from quiet lead-in before preamble if available, else median off-peak energy
    if peak_idx >= int(0.05 * fs):
        noise_seg = rx[max(0, peak_idx - int(0.15 * fs)) : peak_idx - int(0.01 * fs)]
        noise_pwr = float(np.mean(noise_seg ** 2)) + 1e-12
    else:
        # Use correlation peak-to-sidelobe processing gain inversion as fallback
        # Processing gain of preamble chirp: B * T
        pg = (PREAMBLE_F1 - PREAMBLE_F0) * PREAMBLE_DURATION
        est_lin = max((peak_ratio ** 2) / pg, 1e-3)
        return peak_idx, peak_ratio, float(10.0 * np.log10(est_lin))

    sig_pwr = max(sig_plus_noise_pwr - noise_pwr, 1e-12)
    if sig_plus_noise_pwr <= noise_pwr * 1.08:
        # Signal buried under noise: infer SNR from matched filter peak ratio!
        pg = (PREAMBLE_F1 - PREAMBLE_F0) * PREAMBLE_DURATION
        est_lin = max((peak_val ** 2) / (1.0 - min(peak_val ** 2, 0.999)), 1e-4)
        # Scale by approximate chirp processing factor
        est_snr_db = float(10.0 * np.log10(max(est_lin, 1e-4)))
    else:
        est_snr_db = float(10.0 * np.log10(sig_pwr / noise_pwr))

    est_snr_db = float(np.clip(est_snr_db, -20.0, 40.0))
    return peak_idx, peak_ratio, est_snr_db


@dataclass
class EncodedTransmission:
    """Result of encoding a message into an acoustic waveform."""
    waveform: np.ndarray
    mode: LinkMode
    header: FrameHeader
    raw_payload_bytes: int
    fec_payload_bytes: int
    payload_bits: np.ndarray
    duration_sec: float
    useful_bits: int


def encode_message(
    message: str = "",
    mode: Optional[LinkMode] = None,
    telemetry: Optional[IndustrialTelemetry] = None,
    src_addr: int = 1,
    dst_addr: int = 0xFF,
    encrypt: bool = False,
    high_priority: bool = False,
    aes_key: bytes = DEFAULT_AES_KEY,
    use_fec: bool = True,
    fs: int = SAMPLE_RATE,
) -> EncodedTransmission:
    """Encode text or compact industrial telemetry into a full acoustic frame waveform."""
    if mode is None:
        mode = MODES_BY_ID[0]

    if telemetry is not None:
        raw_bytes = telemetry.pack()
        compact = True
        high_priority = high_priority or bool(telemetry.priority)
    else:
        raw_bytes = message.encode("utf-8")
        compact = False

    header, header_bytes, fec_bytes = build_packet(
        payload=raw_bytes,
        mode=mode,
        src_addr=src_addr,
        dst_addr=dst_addr,
        encrypt=encrypt,
        compact_telemetry=compact,
        high_priority=high_priority,
        aes_key=aes_key,
        use_fec=use_fec,
    )

    preamble = generate_preamble(fs=fs)
    guard = np.zeros(int(round(fs * GUARD_DURATION)), dtype=np.float32)

    # Always transmit the 3-byte header in ultra-robust wideband CSS
    header_bits = bytes_to_bits(header_bytes)
    header_wave = modulate_css(
        header_bits,
        f0=HEADER_F0,
        f1=HEADER_F1,
        bit_duration=HEADER_BIT_DURATION,
        repeats=1,
        fs=fs,
    )

    payload_bits = bytes_to_bits(fec_bytes)
    if mode.modulation == "fsk":
        payload_wave = modulate_fsk(
            payload_bits,
            f0=mode.f0,
            f1=mode.f1,
            bit_duration=mode.bit_duration,
            repeats=mode.repeats,
            fs=fs,
        )
    elif mode.modulation == "css":
        payload_wave = modulate_css(
            payload_bits,
            f0=mode.f0,
            f1=mode.f1,
            bit_duration=mode.bit_duration,
            repeats=mode.repeats,
            fs=fs,
        )
    else:
        raise ValueError(f"Unsupported modulation: {mode.modulation}")

    # Small silence pad at start & end helps real speakers wake up cleanly
    pad = np.zeros(int(round(fs * 0.05)), dtype=np.float32)
    waveform = np.concatenate([pad, preamble, guard, header_wave, guard, payload_wave, pad])

    return EncodedTransmission(
        waveform=waveform,
        mode=mode,
        header=header,
        raw_payload_bytes=len(raw_bytes),
        fec_payload_bytes=len(fec_bytes),
        payload_bits=payload_bits,
        duration_sec=len(waveform) / fs,
        useful_bits=len(raw_bytes) * 8,
    )


@dataclass
class DecodeResult:
    """Full diagnostics returned by acoustic frame decoding."""
    success: bool
    sync_found: bool
    header_ok: bool
    crc_ok: bool
    text: str
    telemetry: Optional[IndustrialTelemetry]
    mode_id: Optional[int]
    mode_name: str
    estimated_snr_db: float
    sync_peak_ratio: float
    rs_corrected_bytes: int
    raw_ber: Optional[float]
    decode_time_ms: float
    encrypted: bool
    compact_telemetry: bool
    high_priority: bool
    src_addr: int
    dst_addr: int
    error_reason: str


def decode_waveform(
    rx: np.ndarray,
    aes_key: bytes = DEFAULT_AES_KEY,
    use_fec: bool = True,
    ground_truth_bits: Optional[np.ndarray] = None,
    fs: int = SAMPLE_RATE,
) -> DecodeResult:
    """Detect preamble, decode control header, demodulate payload, correct errors, verify CRC."""
    t0 = time.perf_counter()
    rx = np.asarray(rx, dtype=np.float64)

    start_idx, peak_ratio, est_snr = detect_preamble(rx, fs=fs)
    if start_idx is None:
        return DecodeResult(
            success=False,
            sync_found=False,
            header_ok=False,
            crc_ok=False,
            text="",
            telemetry=None,
            mode_id=None,
            mode_name="NONE",
            estimated_snr_db=est_snr,
            sync_peak_ratio=peak_ratio,
            rs_corrected_bytes=0,
            raw_ber=0.5 if ground_truth_bits is not None else None,
            decode_time_ms=(time.perf_counter() - t0) * 1000.0,
            encrypted=False,
            compact_telemetry=False,
            high_priority=False,
            src_addr=0,
            dst_addr=0,
            error_reason="Preamble sync not detected",
        )

    n_pre = int(round(fs * PREAMBLE_DURATION))
    n_guard = int(round(fs * GUARD_DURATION))
    n_hdr_samples = HEADER_BITS * int(round(fs * HEADER_BIT_DURATION))

    hdr_start = start_idx + n_pre + n_guard
    hdr_end = hdr_start + n_hdr_samples
    if hdr_end > len(rx):
        return DecodeResult(
            success=False,
            sync_found=True,
            header_ok=False,
            crc_ok=False,
            text="",
            telemetry=None,
            mode_id=None,
            mode_name="NONE",
            estimated_snr_db=est_snr,
            sync_peak_ratio=peak_ratio,
            rs_corrected_bytes=0,
            raw_ber=0.5 if ground_truth_bits is not None else None,
            decode_time_ms=(time.perf_counter() - t0) * 1000.0,
            encrypted=False,
            compact_telemetry=False,
            high_priority=False,
            src_addr=0,
            dst_addr=0,
            error_reason="Recording truncated before header completed",
        )

    hdr_bits, _ = demodulate_css(
        rx[hdr_start : min(len(rx), hdr_end + 16)],
        num_bits=HEADER_BITS,
        f0=HEADER_F0,
        f1=HEADER_F1,
        bit_duration=HEADER_BIT_DURATION,
        repeats=1,
        fs=fs,
    )
    header = FrameHeader.decode_bytes(bits_to_bytes(hdr_bits))
    if header is None:
        return DecodeResult(
            success=False,
            sync_found=True,
            header_ok=False,
            crc_ok=False,
            text="",
            telemetry=None,
            mode_id=None,
            mode_name="INVALID",
            estimated_snr_db=est_snr,
            sync_peak_ratio=peak_ratio,
            rs_corrected_bytes=0,
            raw_ber=0.5 if ground_truth_bits is not None else None,
            decode_time_ms=(time.perf_counter() - t0) * 1000.0,
            encrypted=False,
            compact_telemetry=False,
            high_priority=False,
            src_addr=0,
            dst_addr=0,
            error_reason="Header CRC-8 failed",
        )

    mode = MODES_BY_ID[header.mode_id]
    num_payload_bits = header.payload_len * 8
    payload_start = hdr_end + n_guard
    n_payload_samples = num_payload_bits * mode.repeats * int(round(fs * mode.bit_duration))

    if payload_start + n_payload_samples > len(rx):
        # Pad lightly if a few tail samples were trimmed
        shortfall = payload_start + n_payload_samples - len(rx)
        if shortfall > int(0.05 * fs):
            return DecodeResult(
                success=False,
                sync_found=True,
                header_ok=True,
                crc_ok=False,
                text="",
                telemetry=None,
                mode_id=mode.mode_id,
                mode_name=mode.name,
                estimated_snr_db=est_snr,
                sync_peak_ratio=peak_ratio,
                rs_corrected_bytes=0,
                raw_ber=0.5 if ground_truth_bits is not None else None,
                decode_time_ms=(time.perf_counter() - t0) * 1000.0,
                encrypted=False,
                compact_telemetry=False,
                high_priority=False,
                src_addr=0,
                dst_addr=0,
                error_reason="Recording truncated before payload completed",
            )
        rx = np.concatenate([rx, np.zeros(shortfall + 16, dtype=np.float64)])

    payload_slice = rx[payload_start : min(len(rx), payload_start + n_payload_samples + 16)]
    if mode.modulation == "fsk":
        rx_bits, _ = demodulate_fsk(
            payload_slice,
            num_bits=num_payload_bits,
            f0=mode.f0,
            f1=mode.f1,
            bit_duration=mode.bit_duration,
            repeats=mode.repeats,
            fs=fs,
        )
    else:
        rx_bits, _ = demodulate_css(
            payload_slice,
            num_bits=num_payload_bits,
            f0=mode.f0,
            f1=mode.f1,
            bit_duration=mode.bit_duration,
            repeats=mode.repeats,
            fs=fs,
        )

    raw_ber = None
    if ground_truth_bits is not None and len(ground_truth_bits) == len(rx_bits):
        raw_ber = float(np.mean(rx_bits != ground_truth_bits))

    parsed: ParsedPacket = parse_packet(
        header=header,
        rx_fec_bytes=bits_to_bytes(rx_bits),
        mode=mode,
        aes_key=aes_key,
        use_fec=use_fec,
    )

    return DecodeResult(
        success=parsed.crc_ok,
        sync_found=True,
        header_ok=True,
        crc_ok=parsed.crc_ok,
        text=parsed.text,
        telemetry=parsed.telemetry,
        mode_id=mode.mode_id,
        mode_name=mode.name,
        estimated_snr_db=est_snr,
        sync_peak_ratio=peak_ratio,
        rs_corrected_bytes=parsed.rs_corrected_bytes,
        raw_ber=raw_ber,
        decode_time_ms=(time.perf_counter() - t0) * 1000.0,
        encrypted=parsed.encrypted,
        compact_telemetry=parsed.compact_telemetry,
        high_priority=parsed.high_priority,
        src_addr=parsed.src_addr,
        dst_addr=parsed.dst_addr,
        error_reason=parsed.error_reason,
    )
