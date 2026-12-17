"""Real-time ambient acoustic noise analyzer and spectral feature extractor."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import welch

from .config import NOISE_BANDS, SAMPLE_RATE

BAND_FEATURE_NAMES: List[str] = [
    f"band_{int(lo)}_{int(hi)}Hz_dB" for lo, hi in NOISE_BANDS
]

FEATURE_NAMES: List[str] = BAND_FEATURE_NAMES + [
    "rms_dB",
    "spectral_centroid_Hz",
    "spectral_flatness",
    "peak_freq_Hz",
    "low_to_high_ratio_dB",
]

FEATURE_LABELS: Dict[str, str] = {
    **{
        f"band_{int(lo)}_{int(hi)}Hz_dB": f"Band {lo/1000:.1f}-{hi/1000:.1f} kHz"
        for lo, hi in NOISE_BANDS
    },
    "rms_dB": "Overall Loudness (RMS dB)",
    "spectral_centroid_Hz": "Spectral Centroid (Hz)",
    "spectral_flatness": "Spectral Flatness (Tone vs Hiss)",
    "peak_freq_Hz": "Dominant Noise Peak (Hz)",
    "low_to_high_ratio_dB": "Low (<3.5k) vs High (>=3.5k) Ratio",
}


@dataclass
class NoiseProfile:
    """Extracted spectral and temporal features from an ambient audio clip."""
    features: np.ndarray            # 1D float64 vector matching FEATURE_NAMES
    band_db: Dict[str, float]       # Friendly band label -> dB
    rms_db: float
    spectral_centroid_hz: float
    spectral_flatness: float
    peak_freq_hz: float
    low_to_high_ratio_db: float
    freqs: np.ndarray               # Welch PSD frequency axis (Hz)
    psd_db: np.ndarray              # Welch PSD values (dB/Hz)


def extract_noise_features(audio: np.ndarray, fs: int = SAMPLE_RATE) -> NoiseProfile:
    """
    Compute 17 acoustic noise features from a raw audio buffer (typically 0.5-1.0 s).
    Note: Privacy-preserving by design — only aggregate spectral band energies are kept.
    """
    x = np.asarray(audio, dtype=np.float64).ravel()
    if len(x) < 256:
        x = np.pad(x, (0, 256 - len(x)))
    x = x - np.mean(x)

    rms = float(np.sqrt(np.mean(x ** 2)))
    rms_db = float(20.0 * np.log10(max(rms, 1e-7)))

    nperseg = min(2048, len(x))
    freqs, psd = welch(x, fs=fs, nperseg=nperseg, window="hann")
    psd = np.maximum(psd, 1e-15)
    psd_db = 10.0 * np.log10(psd)

    # Extract 12 band powers (integrated PSD over each frequency bin range)
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    band_values: List[float] = []
    band_dict: Dict[str, float] = {}
    for lo, hi in NOISE_BANDS:
        mask = (freqs >= lo) & (freqs < hi)
        if np.any(mask):
            power = float(np.sum(psd[mask]) * df)
        else:
            power = 1e-15
        db = float(10.0 * np.log10(max(power, 1e-15)))
        band_values.append(db)
        band_dict[f"{lo/1000:.1f}-{hi/1000:.1f} kHz"] = db

    # Restrict summary spectral stats to the acoustic band of interest (300 - 8000 Hz)
    in_band = (freqs >= 300.0) & (freqs <= 8000.0)
    f_b = freqs[in_band]
    p_b = psd[in_band]
    p_sum = float(np.sum(p_b)) + 1e-15

    centroid = float(np.sum(f_b * p_b) / p_sum)
    geom_mean = float(np.exp(np.mean(np.log(p_b))))
    arith_mean = float(np.mean(p_b)) + 1e-15
    flatness = float(np.clip(geom_mean / arith_mean, 0.0, 1.0))
    peak_freq = float(f_b[int(np.argmax(p_b))])

    low_mask = (freqs >= 300.0) & (freqs < 3500.0)
    high_mask = (freqs >= 3500.0) & (freqs <= 8000.0)
    low_pwr = float(np.sum(psd[low_mask]) * df) + 1e-15
    high_pwr = float(np.sum(psd[high_mask]) * df) + 1e-15
    low_high_ratio = float(10.0 * np.log10(low_pwr / high_pwr))

    feat_vec = np.array(
        band_values + [rms_db, centroid, flatness, peak_freq, low_high_ratio],
        dtype=np.float64,
    )

    return NoiseProfile(
        features=feat_vec,
        band_db=band_dict,
        rms_db=rms_db,
        spectral_centroid_hz=centroid,
        spectral_flatness=flatness,
        peak_freq_hz=peak_freq,
        low_to_high_ratio_db=low_high_ratio,
        freqs=freqs,
        psd_db=psd_db,
    )
