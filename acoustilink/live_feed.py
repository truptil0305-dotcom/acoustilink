"""Atomic live alert feed, local LAN IP discovery, and QR code generator for Worker Mobile displays."""

from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import socket
from typing import Any, Dict, List, Optional

from .config import INDUSTRIAL_STATUS_CODES
from .modem import DecodeResult

DEFAULT_LIVE_FEED_PATH = Path(__file__).resolve().parent.parent / "data" / "live_alerts.json"
MAX_ALERTS_KEPT = 50


def get_local_lan_ip() -> str:
    """Detect this laptop's LAN/Hotspot IP address (no external packets sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return str(s.getsockname()[0])
    except Exception:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return "127.0.0.1"


def generate_qr_png_bytes(url: str) -> Optional[bytes]:
    """Generate a high-contrast PNG QR code for workers/judges to scan with their phone camera."""
    try:
        import qrcode  # type: ignore

        qr = qrcode.QRCode(version=1, box_size=8, border=2)
        qr.add_data(url)
        qr.make(fit=True)
        img = qr.make_image(fill_color="#0b0f17", back_color="#ffffff")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return None


def load_live_alerts(feed_path: Path = DEFAULT_LIVE_FEED_PATH) -> Dict[str, Any]:
    """Safely load the shared live alert feed written by the Acoustic Receiver Gateway."""
    feed_path = Path(feed_path)
    if not feed_path.exists():
        return {"latest": None, "history": [], "updated_utc": None}
    try:
        return json.loads(feed_path.read_text(encoding="utf-8"))
    except Exception:
        return {"latest": None, "history": [], "updated_utc": None}


def publish_decoded_alert(
    res: DecodeResult,
    room_label: str = "Factory Floor",
    ack_sent: str = "NONE",
    source: str = "rx_gateway",
    feed_path: Path = DEFAULT_LIVE_FEED_PATH,
) -> Dict[str, Any]:
    """
    Atomically publish a decoded acoustic frame so all connected workers' personal phones
    (`worker_mobile.py`) update live within 2 seconds.
    """
    feed_path = Path(feed_path)
    feed_path.parent.mkdir(parents=True, exist_ok=True)
    current = load_live_alerts(feed_path)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    telem = res.telemetry if res.success else None
    entry: Dict[str, Any] = {
        "id": int(len(current.get("history", [])) + 1),
        "timestamp_utc": now_utc,
        "room_label": room_label,
        "source": source,
        "success": bool(res.success),
        "crc_ok": bool(res.crc_ok),
        "mode_name": res.mode_name,
        "est_snr_db": round(float(res.estimated_snr_db), 1),
        "rs_corrected_bytes": max(0, int(res.rs_corrected_bytes)),
        "encrypted": bool(res.encrypted),
        "high_priority": bool(res.high_priority or (telem.priority if telem else False)),
        "ack_sent": ack_sent,
        "text": res.text if res.success else res.error_reason,
        "machine_id": f"M{telem.device_id:02d}" if telem else f"N{res.src_addr:02d}",
        "temperature_c": float(telem.temperature_c) if telem else None,
        "status_code": int(telem.status_code) if telem else None,
        "status_text": (
            INDUSTRIAL_STATUS_CODES.get(telem.status_code, f"Status {telem.status_code}")
            if telem
            else ("Verified Text Message" if res.success else "CRC Verification Failed")
        ),
        "error_code": f"E{telem.error_code:02d}" if telem else ("OK" if res.success else "CRC"),
        "worker_acked": False,
    }

    history: List[Dict[str, Any]] = [entry] + list(current.get("history", []))
    payload = {
        "latest": entry,
        "history": history[:MAX_ALERTS_KEPT],
        "updated_utc": now_utc,
    }

    # Atomic write prevents partial reads while phones auto-refresh
    tmp_path = feed_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, feed_path)
    return entry


def acknowledge_latest_alert(worker_name: str = "Floor Engineer", feed_path: Path = DEFAULT_LIVE_FEED_PATH) -> None:
    """Mark the latest alert as acknowledged by a worker on their personal phone."""
    feed_path = Path(feed_path)
    data = load_live_alerts(feed_path)
    if not data.get("latest"):
        return
    stamp = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    data["latest"]["worker_acked"] = True
    data["latest"]["worker_ack_by"] = f"{worker_name} @ {stamp}"
    if data.get("history"):
        data["history"][0]["worker_acked"] = True
        data["history"][0]["worker_ack_by"] = f"{worker_name} @ {stamp}"
    tmp_path = feed_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp_path, feed_path)
