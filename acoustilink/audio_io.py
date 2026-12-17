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


def record_until_frame_complete(
    wait_timeout_sec: float = 12.0,
    fs: int = SAMPLE_RATE,
    device: Optional[int] = None,
    chunk_sec: float = 0.25,
) -> np.ndarray:
    """
    Streaming auto-trigger microphone capture:
    1. Continuously monitors 250 ms audio chunks until a preamble chirp is detected (or wait_timeout_sec expires).
    2. Immediately decodes the 3-byte CSS header to learn exact payload mode & length.
    3. Captures ONLY until that exact frame finishes (+150 ms tail) so ACK turnaround happens in <0.5 s
       and slow CSS / long-range retries are never truncated!
    """
    if not SOUNDDEVICE_AVAILABLE:
        raise RuntimeError(f"Live streaming capture unavailable: {_SD_IMPORT_ERROR}")

    from .config import (
        GUARD_DURATION,
        HEADER_BIT_DURATION,
        HEADER_BITS,
        HEADER_F0,
        HEADER_F1,
        MODES_BY_ID,
        PREAMBLE_DURATION,
    )
    from .modem import demodulate_css, detect_preamble
    from .protocol import FrameHeader, bits_to_bytes

    block_samples = int(round(chunk_sec * fs))
    n_pre = int(round(fs * PREAMBLE_DURATION))
    n_guard = int(round(fs * GUARD_DURATION))
    n_hdr = HEADER_BITS * int(round(fs * HEADER_BIT_DURATION))
    tail_pad = int(round(0.18 * fs))

    chunks: List[np.ndarray] = []
    max_wait_blocks = max(1, int(round(wait_timeout_sec / chunk_sec)))
    preamble_start: Optional[int] = None
    target_total_samples: Optional[int] = None
    header_checked = False
    blocks_read = 0

    with sd.InputStream(
        samplerate=fs,
        channels=1,
        dtype="float32",
        blocksize=block_samples,
        device=device,
    ) as stream:
        while True:
            data, _ = stream.read(block_samples)
            chunks.append(data.ravel().copy())
            blocks_read += 1

            # Keep rolling buffer capped at 2.0 s while waiting for preamble so memory & FFT stay fast
            if preamble_start is None:
                if len(chunks) > int(round(2.0 / chunk_sec)):
                    chunks = chunks[-int(round(1.5 / chunk_sec)) :]
                buf = np.concatenate(chunks)
                idx, _, _ = detect_preamble(buf, fs=fs)
                if idx is not None:
                    # Keep 150 ms pre-lead for accurate preamble SNR estimation
                    keep_from = max(0, idx - int(round(0.15 * fs)))
                    trimmed = buf[keep_from:]
                    chunks = [trimmed]
                    preamble_start = idx - keep_from
                elif blocks_read >= max_wait_blocks:
                    return np.concatenate(chunks)
            else:
                buf = np.concatenate(chunks)
                hdr_start = preamble_start + n_pre + n_guard
                hdr_end = hdr_start + n_hdr

                if not header_checked and len(buf) >= hdr_end + int(0.04 * fs):
                    header_checked = True
                    hdr_bits, _ = demodulate_css(
                        buf[hdr_start : hdr_end + 16],
                        num_bits=HEADER_BITS,
                        f0=HEADER_F0,
                        f1=HEADER_F1,
                        bit_duration=HEADER_BIT_DURATION,
                        repeats=1,
                        fs=fs,
                    )
                    header = FrameHeader.decode_bytes(bits_to_bytes(hdr_bits))
                    if header is not None and header.mode_id in MODES_BY_ID:
                        mode = MODES_BY_ID[header.mode_id]
                        n_payload = (
                            header.payload_len
                            * 8
                            * mode.repeats
                            * int(round(fs * mode.bit_duration))
                        )
                        target_total_samples = hdr_end + n_guard + n_payload + tail_pad
                    else:
                        # Header damaged — stop quickly so receiver can fire NACK immediately
                        target_total_samples = hdr_end + int(0.4 * fs)

                if target_total_samples is not None and len(buf) >= target_total_samples:
                    return buf[:target_total_samples]
                # Safety cap (45 seconds max even for very long Mode 5 frames)
                if len(buf) >= int(45.0 * fs):
                    return buf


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
