"""Framing, CRC, Reed-Solomon FEC, AES-GCM encryption, and compact binary telemetry."""

from dataclasses import dataclass
import os
import struct
from typing import Optional, Tuple

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import numpy as np
from reedsolo import RSCodec, ReedSolomonError

from .config import (
    DEFAULT_AES_KEY,
    INDUSTRIAL_STATUS_CODES,
    MODES_BY_ID,
    LinkMode,
)

# Header flag bits (3 bits inside header byte 0)
FLAG_ENCRYPTED = 0b001
FLAG_COMPACT_TELEMETRY = 0b010
FLAG_HIGH_PRIORITY = 0b100


@dataclass
class IndustrialTelemetry:
    """Compact structured telemetry record for industrial sensor alerts."""
    device_id: int          # 0..255 (e.g., 1 -> M01)
    temperature_c: float    # -100.0 .. +500.0 C (stored as tenths of a degree, int16)
    status_code: int        # Key into INDUSTRIAL_STATUS_CODES (0..255)
    error_code: int         # 0..255 (e.g., 4 -> E04)
    priority: int = 1       # 0=Normal, 1=High/Critical

    def pack(self) -> bytes:
        temp_tenths = int(round(self.temperature_c * 10.0))
        temp_tenths = max(-32768, min(32767, temp_tenths))
        return struct.pack(
            "!BhBBB",
            self.device_id & 0xFF,
            temp_tenths,
            self.status_code & 0xFF,
            self.error_code & 0xFF,
            self.priority & 0xFF,
        )

    @classmethod
    def unpack(cls, data: bytes) -> "IndustrialTelemetry":
        if len(data) != 6:
            raise ValueError(f"Expected 6 bytes for compact telemetry, got {len(data)}")
        dev_id, temp_tenths, status_code, err_code, priority = struct.unpack("!BhBBB", data)
        return cls(
            device_id=dev_id,
            temperature_c=temp_tenths / 10.0,
            status_code=status_code,
            error_code=err_code,
            priority=priority,
        )

    def to_human_text(self) -> str:
        status_str = INDUSTRIAL_STATUS_CODES.get(self.status_code, f"Status {self.status_code}")
        prio_str = "CRITICAL" if self.priority else "NORMAL"
        return (
            f"M{self.device_id:02d} | {self.temperature_c:.1f}C | "
            f"{status_str} | E{self.error_code:02d} [{prio_str}]"
        )


@dataclass
class FrameHeader:
    """3-byte robust control header announcing payload modulation & flags."""
    mode_id: int
    flags: int
    payload_len: int  # Length in bytes of FEC-encoded payload (1..255)

    def encode_bytes(self) -> bytes:
        b0 = ((self.mode_id & 0x07) << 5) | ((self.flags & 0x07) << 2) | 0x02
        b1 = self.payload_len & 0xFF
        crc = crc8(bytes([b0, b1]))
        return bytes([b0, b1, crc])

    @classmethod
    def decode_bytes(cls, data: bytes) -> Optional["FrameHeader"]:
        if len(data) < 3:
            return None
        b0, b1, rx_crc = data[0], data[1], data[2]
        if crc8(bytes([b0, b1])) != rx_crc:
            return None
        mode_id = (b0 >> 5) & 0x07
        flags = (b0 >> 2) & 0x07
        if mode_id not in MODES_BY_ID:
            return None
        if b1 == 0:
            return None
        return cls(mode_id=mode_id, flags=flags, payload_len=b1)


def crc8(data: bytes, poly: int = 0x07) -> int:
    """Compute CRC-8 over a short byte sequence (used for 3-byte frame header)."""
    crc = 0x00
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ poly) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def crc16_ccitt(data: bytes) -> int:
    """Compute standard CRC-16-CCITT (0x1021, init 0xFFFF)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def bytes_to_bits(data: bytes) -> np.ndarray:
    """Convert bytes to a 1D uint8 array of MSB-first bits (0 or 1)."""
    if not data:
        return np.zeros(0, dtype=np.uint8)
    arr = np.frombuffer(data, dtype=np.uint8)
    return np.unpackbits(arr)


def bits_to_bytes(bits: np.ndarray) -> bytes:
    """Convert a 1D array of bits (length multiple of 8) back to bytes."""
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    pad = (-len(bits)) % 8
    if pad:
        bits = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)])
    return np.packbits(bits).tobytes()


def encrypt_payload(plaintext: bytes, key: bytes = DEFAULT_AES_KEY) -> bytes:
    """Encrypt and authenticate payload using AES-128-GCM (12B nonce + ciphertext + 16B tag)."""
    nonce = os.urandom(12)
    aesgcm = AESGCM(key)
    ct = aesgcm.encrypt(nonce, plaintext, None)
    return nonce + ct


def decrypt_payload(blob: bytes, key: bytes = DEFAULT_AES_KEY) -> Optional[bytes]:
    """Decrypt and authenticate AES-128-GCM payload. Returns None on auth failure."""
    if len(blob) < 28:
        return None
    nonce, ct = blob[:12], blob[12:]
    aesgcm = AESGCM(key)
    try:
        return aesgcm.decrypt(nonce, ct, None)
    except Exception:
        return None


def build_packet(
    payload: bytes,
    mode: LinkMode,
    src_addr: int = 1,
    dst_addr: int = 0xFF,
    encrypt: bool = False,
    compact_telemetry: bool = False,
    high_priority: bool = False,
    aes_key: bytes = DEFAULT_AES_KEY,
    use_fec: bool = True,
) -> Tuple[FrameHeader, bytes, bytes]:
    """
    Build a framed packet:
      inner = [src_addr(1B)][dst_addr(1B)][payload][crc16(2B)]
      optional AES-GCM encryption over inner
      optional Reed-Solomon FEC over (encrypted) inner
    Returns: (FrameHeader, header_bytes, fec_encoded_payload_bytes)
    """
    inner_body = bytes([src_addr & 0xFF, dst_addr & 0xFF]) + payload
    crc_val = crc16_ccitt(inner_body)
    inner_with_crc = inner_body + struct.pack("!H", crc_val)

    flags = 0
    if compact_telemetry:
        flags |= FLAG_COMPACT_TELEMETRY
    if high_priority:
        flags |= FLAG_HIGH_PRIORITY

    if encrypt:
        flags |= FLAG_ENCRYPTED
        wire_data = encrypt_payload(inner_with_crc, key=aes_key)
    else:
        wire_data = inner_with_crc

    if use_fec and mode.rs_nsym > 0:
        rsc = RSCodec(mode.rs_nsym)
        fec_bytes = bytes(rsc.encode(wire_data))
    else:
        fec_bytes = wire_data

    if len(fec_bytes) > 255:
        raise ValueError(
            f"Encoded payload ({len(fec_bytes)} bytes) exceeds 255-byte acoustic frame limit."
        )

    header = FrameHeader(mode_id=mode.mode_id, flags=flags, payload_len=len(fec_bytes))
    return header, header.encode_bytes(), fec_bytes


@dataclass
class ParsedPacket:
    """Decoded and verified application packet."""
    crc_ok: bool
    rs_corrected_bytes: int
    src_addr: int
    dst_addr: int
    encrypted: bool
    compact_telemetry: bool
    high_priority: bool
    raw_payload: bytes
    text: str
    telemetry: Optional[IndustrialTelemetry] = None
    error_reason: str = ""


def parse_packet(
    header: FrameHeader,
    rx_fec_bytes: bytes,
    mode: LinkMode,
    aes_key: bytes = DEFAULT_AES_KEY,
    use_fec: bool = True,
) -> ParsedPacket:
    """Apply Reed-Solomon FEC decoding, optional AES-GCM decryption, and CRC-16 verification."""
    encrypted = bool(header.flags & FLAG_ENCRYPTED)
    compact = bool(header.flags & FLAG_COMPACT_TELEMETRY)
    high_prio = bool(header.flags & FLAG_HIGH_PRIORITY)

    rs_corrected = 0
    if use_fec and mode.rs_nsym > 0:
        rsc = RSCodec(mode.rs_nsym)
        try:
            decoded_msg, _, errata_pos = rsc.decode(rx_fec_bytes)
            wire_data = bytes(decoded_msg)
            rs_corrected = len(errata_pos)
        except ReedSolomonError:
            return ParsedPacket(
                crc_ok=False,
                rs_corrected_bytes=-1,
                src_addr=0,
                dst_addr=0,
                encrypted=encrypted,
                compact_telemetry=compact,
                high_priority=high_prio,
                raw_payload=b"",
                text="",
                error_reason="Reed-Solomon uncorrectable burst error",
            )
    else:
        wire_data = rx_fec_bytes

    if encrypted:
        inner_with_crc = decrypt_payload(wire_data, key=aes_key)
        if inner_with_crc is None:
            return ParsedPacket(
                crc_ok=False,
                rs_corrected_bytes=rs_corrected,
                src_addr=0,
                dst_addr=0,
                encrypted=True,
                compact_telemetry=compact,
                high_priority=high_prio,
                raw_payload=b"",
                text="",
                error_reason="AES-GCM authentication failed (corrupted or wrong key)",
            )
    else:
        inner_with_crc = wire_data

    if len(inner_with_crc) < 4:
        return ParsedPacket(
            crc_ok=False,
            rs_corrected_bytes=rs_corrected,
            src_addr=0,
            dst_addr=0,
            encrypted=encrypted,
            compact_telemetry=compact,
            high_priority=high_prio,
            raw_payload=b"",
            text="",
            error_reason="Payload too short",
        )

    inner_body = inner_with_crc[:-2]
    rx_crc = struct.unpack("!H", inner_with_crc[-2:])[0]
    calc_crc = crc16_ccitt(inner_body)
    if rx_crc != calc_crc:
        return ParsedPacket(
            crc_ok=False,
            rs_corrected_bytes=rs_corrected,
            src_addr=inner_body[0],
            dst_addr=inner_body[1],
            encrypted=encrypted,
            compact_telemetry=compact,
            high_priority=high_prio,
            raw_payload=inner_body[2:],
            text="",
            error_reason=f"CRC-16 mismatch (got 0x{rx_crc:04X}, expected 0x{calc_crc:04X})",
        )

    src_addr, dst_addr = inner_body[0], inner_body[1]
    raw_payload = inner_body[2:]
    telemetry = None
    if compact:
        try:
            telemetry = IndustrialTelemetry.unpack(raw_payload)
            text = telemetry.to_human_text()
        except Exception as exc:
            return ParsedPacket(
                crc_ok=False,
                rs_corrected_bytes=rs_corrected,
                src_addr=src_addr,
                dst_addr=dst_addr,
                encrypted=encrypted,
                compact_telemetry=compact,
                high_priority=high_prio,
                raw_payload=raw_payload,
                text="",
                error_reason=f"Telemetry unpack error: {exc}",
            )
    else:
        text = raw_payload.decode("utf-8", errors="replace")

    return ParsedPacket(
        crc_ok=True,
        rs_corrected_bytes=rs_corrected,
        src_addr=src_addr,
        dst_addr=dst_addr,
        encrypted=encrypted,
        compact_telemetry=compact,
        high_priority=high_prio,
        raw_payload=raw_payload,
        text=text,
        telemetry=telemetry,
    )
