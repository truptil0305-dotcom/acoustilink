"""Acoustic Channel Digital Twin: multipath echo, distance loss, hardware filtering, and realistic noise profiles."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, lfilter

from .config import SAMPLE_RATE

NOISE_SCENARIOS: List[str] = [
    "quiet",
    "fan",
    "speech",
    "machine",
    "high_hiss",
    "narrowband_jammer",
    "mixed_unseen",
]

NOISE_DESCRIPTIONS: Dict[str, str] = {
    "quiet": "Quiet office/lab room (low ambient floor)",
    "fan": "HVAC / cooling fan rumble (strong <1.2 kHz + blade harmonics)",
    "speech": "People talking nearby (modulated 300-3400 Hz formants)",
    "machine": "Factory floor machinery (broadband + 800-2800 Hz motor whine)",
    "high_hiss": "Compressed-air / high-frequency hiss (3.5-7.5 kHz)",
    "narrowband_jammer": "Strong narrowband interference near 1.5 & 2.5 kHz",
    "mixed_unseen": "Unseen real-world mixture (speech + fan + factory whine)",
}


def _bandpass(x: np.ndarray, lo: float, hi: float, fs: int = SAMPLE_RATE, order: int = 3) -> np.ndarray:
    nyq = 0.5 * fs
    b, a = butter(order, [max(lo / nyq, 1e-4), min(hi / nyq, 0.99)], btype="band")
    return lfilter(b, a, x)


def generate_noise(
    scenario: str,
    n_samples: int,
    level_rms: float = 0.08,
    fs: int = SAMPLE_RATE,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate realistic colored & time-varying room/industrial acoustic noise."""
    if rng is None:
        rng = np.random.default_rng()
    t = np.arange(n_samples, dtype=np.float64) / fs
    white = rng.standard_normal(n_samples)

    if scenario == "quiet":
        raw = 0.7 * white + 0.3 * _bandpass(white, 200.0, 2000.0, fs)
    elif scenario == "fan":
        rumble = _bandpass(white, 120.0, 1400.0, fs, order=3)
        f_base = rng.uniform(180.0, 290.0)
        harmonics = (
            0.6 * np.sin(2 * np.pi * f_base * t + rng.uniform(0, 6.28))
            + 0.35 * np.sin(2 * np.pi * 2 * f_base * t + rng.uniform(0, 6.28))
            + 0.2 * np.sin(2 * np.pi * 3 * f_base * t + rng.uniform(0, 6.28))
        )
        raw = rumble + 0.35 * harmonics + 0.08 * white
    elif scenario == "speech":
        # Band-limited speech formants (300 - 3300 Hz) with realistic syllabic envelope
        formant1 = _bandpass(white, 350.0, 1400.0, fs, order=3)
        formant2 = _bandpass(rng.standard_normal(n_samples), 1400.0, 3200.0, fs, order=3)
        syllable_rate = rng.uniform(3.5, 6.5)
        env = 0.55 + 0.45 * np.sin(2 * np.pi * syllable_rate * t + rng.uniform(0, 6.28))
        raw = (0.9 * formant1 + 1.1 * formant2) * env + 0.06 * white
    elif scenario == "machine":
        # Industrial motor whine (800 - 3000 Hz) + broadband floor + mechanical rattle
        motor = _bandpass(white, 700.0, 3100.0, fs, order=3)
        whine_f = rng.uniform(1400.0, 2600.0)
        whine = 0.55 * np.sin(2 * np.pi * whine_f * t + rng.uniform(0, 6.28))
        broad = _bandpass(rng.standard_normal(n_samples), 300.0, 6500.0, fs, order=2)
        raw = 0.85 * motor + whine + 0.45 * broad
    elif scenario == "high_hiss":
        # Air compressor / steam hiss concentrated in 3.5 - 7.5 kHz
        hiss = _bandpass(white, 3500.0, 7500.0, fs, order=4)
        raw = hiss + 0.06 * white
    elif scenario == "narrowband_jammer":
        # Strong tonal interference right on top of default 1.5/2.5 kHz FSK tones
        f_j1 = rng.uniform(1440.0, 1560.0)
        f_j2 = rng.uniform(2440.0, 2560.0)
        tone = (
            np.sin(2 * np.pi * f_j1 * t + rng.uniform(0, 6.28))
            + np.sin(2 * np.pi * f_j2 * t + rng.uniform(0, 6.28))
        )
        raw = 0.9 * tone + 0.25 * _bandpass(white, 1200.0, 2800.0, fs) + 0.05 * white
    elif scenario == "mixed_unseen":
        # Realistic unseen factory+office combo: speech + fan + partial machine whine
        s1 = generate_noise("speech", n_samples, level_rms=1.0, fs=fs, rng=rng)
        s2 = generate_noise("fan", n_samples, level_rms=1.0, fs=fs, rng=rng)
        s3 = generate_noise("machine", n_samples, level_rms=1.0, fs=fs, rng=rng)
        w = rng.dirichlet([1.5, 1.0, 1.5])
        raw = w[0] * s1 + w[1] * s2 + w[2] * s3
    else:
        raw = white

    rms = float(np.sqrt(np.mean(raw ** 2))) + 1e-12
    return (raw * (level_rms / rms)).astype(np.float32)


def make_room_rir(
    echo_strength: float = 0.25,
    fs: int = SAMPLE_RATE,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Create a realistic sparse Room Impulse Response (direct path + early multipath echoes)."""
    if rng is None:
        rng = np.random.default_rng()
    rir_len = int(0.025 * fs)  # Up to 25 ms room echo
    rir = np.zeros(rir_len, dtype=np.float64)
    rir[0] = 1.0
    if echo_strength > 0.0:
        for delay_ms, scale in [(3.5, 0.55), (7.5, 0.35), (13.0, 0.22), (19.0, 0.14)]:
            idx = int(round(delay_ms * 1e-3 * fs)) + int(rng.integers(-12, 13))
            idx = max(1, min(rir_len - 1, idx))
            sign = float(rng.choice([-1.0, 1.0]))
            rir[idx] += sign * echo_strength * scale * rng.uniform(0.75, 1.25)
    # Normalize energy so RIR doesn't artificially amplify transmit power
    rir /= np.sqrt(np.sum(rir ** 2)) + 1e-12
    return rir


def apply_speaker_mic_response(sig: np.ndarray, fs: int = SAMPLE_RATE) -> np.ndarray:
    """Simulate commodity laptop speaker + microphone passband (350 Hz - 7200 Hz) + mild clipping."""
    nyq = 0.5 * fs
    b, a = butter(2, [350.0 / nyq, 7200.0 / nyq], btype="band")
    y = filtfilt(b, a, sig.astype(np.float64))
    # Mild nonlinear soft-clipping typical of cheap laptop speakers
    y = np.tanh(y * 1.15) / 1.15
    return y


@dataclass
class ChannelConfig:
    """Parameters defining a simulated room & acoustic channel."""
    scenario: str = "quiet"
    distance_m: float = 1.0
    noise_rms: float = 0.03       # Ambient noise level at receiver mic
    echo_strength: float = 0.22   # Multipath reflection strength (0..0.8)
    apply_hardware_filter: bool = True
    lead_silence_sec: float = 0.12
    tail_silence_sec: float = 0.12


# Standard realistic ambient noise RMS presets for each scenario
SCENARIO_DEFAULT_NOISE_RMS: Dict[str, float] = {
    "quiet": 0.015,
    "fan": 0.14,
    "speech": 0.20,
    "machine": 0.26,
    "high_hiss": 0.22,
    "narrowband_jammer": 0.24,
    "mixed_unseen": 0.24,
}


def simulate_channel(
    tx_wave: np.ndarray,
    cfg: ChannelConfig,
    fs: int = SAMPLE_RATE,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Pass transmitted audio through the Acoustic Channel Digital Twin.
    Returns: (rx_waveform, ambient_noise_clip_1s, true_inband_snr_db)
    """
    if rng is None:
        rng = np.random.default_rng()

    x = np.asarray(tx_wave, dtype=np.float64)
    if cfg.apply_hardware_filter:
        x = apply_speaker_mic_response(x, fs=fs)

    # Distance path loss: -6 dB per doubling of distance (reference 1.0 m)
    dist_gain = 1.0 / max(cfg.distance_m, 0.25)
    x = x * dist_gain

    # Room multipath convolution
    rir = make_room_rir(echo_strength=cfg.echo_strength, fs=fs, rng=rng)
    x_echo = np.convolve(x, rir, mode="full")

    # Add realistic random timing offset (lead + tail silence)
    jitter = float(rng.uniform(-0.03, 0.05))
    n_lead = max(int(0.05 * fs), int(round((cfg.lead_silence_sec + jitter) * fs)))
    n_tail = int(round(cfg.tail_silence_sec * fs))
    sig_padded = np.concatenate([np.zeros(n_lead), x_echo, np.zeros(n_tail)])

    # Generate ambient room noise for both the transmission and a 1-second pre-sense window
    noise_total = generate_noise(
        cfg.scenario,
        n_samples=len(sig_padded) + fs,
        level_rms=cfg.noise_rms,
        fs=fs,
        rng=rng,
    ).astype(np.float64)

    ambient_1s = noise_total[:fs].astype(np.float32)
    tx_noise = noise_total[fs:]

    sig_pwr = float(np.mean(x_echo ** 2)) + 1e-12
    noise_pwr = float(np.mean(tx_noise ** 2)) + 1e-12
    true_snr_db = float(10.0 * np.log10(sig_pwr / noise_pwr))

    rx = (sig_padded + tx_noise).astype(np.float32)
    return rx, ambient_1s, true_snr_db
