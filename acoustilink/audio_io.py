"""Hardware Audio I/O wrapper (sounddevice) with graceful headless fallback and WAV utilities."""

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.io import wavfile

from .config import SAMPLE_RATE

try:
    import sounddevice as sd
    SOUNDDEVICE_AVAILABLE = True
    _SD_IMPORT_ERROR = ""
except Exception as exc:
    sd = None  # type: ignore
    SOUNDDEVICE_AVAILABLE = False
    _SD_IMPORT_ERROR = str(exc)


def audio_hardware_status() -> Dict[str, Any]:
    """Return whether live PortAudio / sounddevice audio I/O is available on this machine."""
    if not SOUNDDEVICE_AVAILABLE:
        return {
            "available": False,
            "reason": f"sounddevice/PortAudio unavailable ({_SD_IMPORT_ERROR}). Simulation & WAV modes work normally.",
            "devices": [],
        }
    try:
        devs = sd.query_devices()
        dev_list = [
            {
                "index": i,
                "name": d["name"],
                "max_input_channels": d["max_input_channels"],
                "max_output_channels": d["max_output_channels"],
                "default_samplerate": d["default_samplerate"],
            }
            for i, d in enumerate(devs)
        ]
        return {"available": len(dev_list) > 0, "reason": "OK", "devices": dev_list}
    except Exception as exc:
        return {"available": False, "reason": str(exc), "devices": []}


def play_waveform(
    wave: np.ndarray,
    fs: int = SAMPLE_RATE,
    device: Optional[int] = None,
    blocking: bool = True,
) -> None:
    """Play a float32 mono waveform through the laptop speaker."""
    if not SOUNDDEVICE_AVAILABLE:
        raise RuntimeError(f"Live playback unavailable: {_SD_IMPORT_ERROR}")
    sd.play(np.asarray(wave, dtype=np.float32), samplerate=fs, device=device)
    if blocking:
        sd.wait()


def record_audio(
    duration_sec: float,
    fs: int = SAMPLE_RATE,
    device: Optional[int] = None,
) -> np.ndarray:
    """Record mono float32 audio from the laptop microphone."""
    if not SOUNDDEVICE_AVAILABLE:
        raise RuntimeError(f"Live recording unavailable: {_SD_IMPORT_ERROR}")
    n_samples = int(round(duration_sec * fs))
    rec = sd.rec(n_samples, samplerate=fs, channels=1, dtype="float32", device=device)
    sd.wait()
    return rec.ravel()


def play_and_record(
    wave: np.ndarray,
    extra_tail_sec: float = 0.5,
    fs: int = SAMPLE_RATE,
    device: Optional[Any] = None,
) -> np.ndarray:
    """Simultaneously play and record on one laptop (useful for sweep test and loopback debugging)."""
    if not SOUNDDEVICE_AVAILABLE:
        raise RuntimeError(f"Live playrec unavailable: {_SD_IMPORT_ERROR}")
    pad = np.zeros(int(round(extra_tail_sec * fs)), dtype=np.float32)
    tx_buf = np.concatenate([np.asarray(wave, dtype=np.float32), pad])
    rec = sd.playrec(tx_buf.reshape(-1, 1), samplerate=fs, channels=1, dtype="float32", device=device)
    sd.wait()
    return rec.ravel()


def save_wav(path: Path, audio: np.ndarray, fs: int = SAMPLE_RATE) -> Path:
    """Save normalized float audio as 16-bit PCM WAV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(audio, dtype=np.float64), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    wavfile.write(str(path), fs, pcm)
    return path


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    """Load WAV file into float32 array in [-1, 1]."""
    fs, data = wavfile.read(str(path))
    if data.ndim > 1:
        data = data[:, 0]
    if np.issubdtype(data.dtype, np.integer):
        max_val = float(np.iinfo(data.dtype).max)
        audio = data.astype(np.float32) / max_val
    else:
        audio = data.astype(np.float32)
    return audio, int(fs)
