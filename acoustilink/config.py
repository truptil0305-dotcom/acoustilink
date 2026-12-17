"""Configuration constants and adaptive mode ladder for AcoustiLink."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

SAMPLE_RATE: int = 48000
TX_RMS_TARGET: float = 0.35  # Safe RMS amplitude to avoid laptop speaker clipping

# Preamble chirp settings (wideband linear chirp for noise-immune synchronization)
PREAMBLE_F0: float = 1200.0
PREAMBLE_F1: float = 6000.0
PREAMBLE_DURATION: float = 0.15  # 150 ms
GUARD_DURATION: float = 0.020    # 20 ms guard interval against multipath echo

# Robust control header settings (always transmitted in wideband CSS)
HEADER_F0: float = 1800.0
HEADER_F1: float = 5400.0
HEADER_BIT_DURATION: float = 0.040  # 40 ms CSS symbol (+21.6 dB processing gain)
HEADER_BITS: int = 24  # 3 bytes: mode+flags, payload_len, crc8

# Noise sensing band definitions (12 bands from 300 Hz to 8000 Hz)
NOISE_BANDS: List[Tuple[float, float]] = [
    (300.0, 600.0),     # Low fan / AC rumble
    (600.0, 1000.0),    # Machine hum / vocal fundamentals
    (1000.0, 1500.0),   # Lower speech formants
    (1500.0, 2000.0),   # Core speech / FSK Low-0
    (2000.0, 2500.0),   # Core speech / FSK Low-1
    (2500.0, 3000.0),   # Speech / FSK Mid-0
    (3000.0, 3500.0),   # Upper speech / FSK Mid-1
    (3500.0, 4000.0),   # Transition band
    (4000.0, 4700.0),   # FSK High-0
    (4700.0, 5400.0),   # FSK High-1
    (5400.0, 6500.0),   # Upper acoustic passband
    (6500.0, 8000.0),   # High-frequency noise / metallic hiss
]


@dataclass(frozen=True)
class LinkMode:
    """Defines a physical + FEC transmission profile in the adaptive mode ladder."""
    mode_id: int
    name: str
    short_label: str
    modulation: str         # "fsk" or "css"
    f0: float               # Hz (bit 0 freq for FSK, or start freq for CSS)
    f1: float               # Hz (bit 1 freq for FSK, or end freq for CSS)
    bit_duration: float     # Seconds per symbol
    repeats: int            # Soft-combining repetition count (1 = none)
    rs_nsym: int            # Reed-Solomon parity bytes (corrects rs_nsym // 2 byte errors)
    description: str

    @property
    def raw_bps(self) -> float:
        return 1.0 / (self.bit_duration * self.repeats)

    @property
    def band_range(self) -> Tuple[float, float]:
        return (min(self.f0, self.f1), max(self.f0, self.f1))


# Mode Ladder ordered from fastest (highest throughput) to most robust (longest range)
MODE_LADDER: List[LinkMode] = [
    LinkMode(
        mode_id=0,
        name="FSK_FAST_LOW",
        short_label="Fast FSK (1.5/2.5 kHz, 100 bps)",
        modulation="fsk",
        f0=1500.0,
        f1=2500.0,
        bit_duration=0.010,
        repeats=1,
        rs_nsym=4,
        description="High-speed low-band FSK for quiet rooms or high-frequency interference.",
    ),
    LinkMode(
        mode_id=1,
        name="FSK_FAST_HIGH",
        short_label="Fast FSK (4.0/5.0 kHz, 100 bps)",
        modulation="fsk",
        f0=4000.0,
        f1=5000.0,
        bit_duration=0.010,
        repeats=1,
        rs_nsym=4,
        description="High-speed high-band FSK that avoids speech (<3.5 kHz) and fan hum.",
    ),
    LinkMode(
        mode_id=2,
        name="FSK_MID_MID",
        short_label="Mid FSK (2.5/3.5 kHz, 50 bps)",
        modulation="fsk",
        f0=2500.0,
        f1=3500.0,
        bit_duration=0.020,
        repeats=1,
        rs_nsym=6,
        description="Balanced mid-band FSK (+3 dB gain) for light noise or moderate distance.",
    ),
    LinkMode(
        mode_id=3,
        name="FSK_SLOW_HIGH",
        short_label="Slow FSK (4.2/5.4 kHz, 25 bps)",
        modulation="fsk",
        f0=4200.0,
        f1=5400.0,
        bit_duration=0.040,
        repeats=1,
        rs_nsym=6,
        description="Noise-hardened high-band FSK (+6 dB gain) for heavy speech/machine noise.",
    ),
    LinkMode(
        mode_id=4,
        name="CSS_ROBUST",
        short_label="Chirp Spread Spectrum (2.0-5.5 kHz, 20 bps)",
        modulation="css",
        f0=2000.0,
        f1=5500.0,
        bit_duration=0.050,
        repeats=1,
        rs_nsym=8,
        description="Pure-software acoustic chirp spread spectrum with matched filter (+22 dB gain).",
    ),
    LinkMode(
        mode_id=5,
        name="CSS_LONGRANGE",
        short_label="Long-Range CSS+Rep (2.0-5.5 kHz, 6.7 bps)",
        modulation="css",
        f0=2000.0,
        f1=5500.0,
        bit_duration=0.050,
        repeats=3,
        rs_nsym=10,
        description="Ultra-robust long-range mode: wideband CSS + 3x soft combining + heavy RS FEC.",
    ),
]

MODES_BY_ID: Dict[int, LinkMode] = {m.mode_id: m for m in MODE_LADDER}
MODES_BY_NAME: Dict[str, LinkMode] = {m.name: m for m in MODE_LADDER}

# Standard Fixed FSK baseline used for fair head-to-head benchmarking
FIXED_BASELINE_MODE_ID: int = 0  # Fixed 1.5/2.5 kHz FSK, 100 bps, no adaptation

# Default Pre-Shared Key (16 bytes for AES-128-GCM demo)
DEFAULT_AES_KEY: bytes = b"AcoustiLink2026!"

# Standard industrial status codes for compact binary compression
INDUSTRIAL_STATUS_CODES: Dict[int, str] = {
    0: "OK / Nominal",
    1: "Maintenance required",
    2: "Overheating warning",
    3: "Vibration anomaly",
    4: "Emergency stop triggered",
    5: "Sensor calibration due",
    6: "Power fluctuation detected",
    7: "Bearing wear alert",
}
