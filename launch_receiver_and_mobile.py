"""
One-Command Launcher for Laptop 2 (Acoustic Receiver Gateway + Worker Personal Phone Server).
Starts:
  1. rx_dashboard.py  on port 8502 (HEITEC SCADA Monitor + QR Code)
  2. worker_mobile.py on port 8504 bound to 0.0.0.0 (Live Mobile Display for ALL workers' & judges' phones)
"""

import subprocess
import sys
import time

from acoustilink.live_feed import get_local_lan_ip


def main() -> None:
    lan_ip = get_local_lan_ip()
    print("=" * 66)
    print("  ACOUSTILINK RECEIVER GATEWAY + WORKER MOBILE LIVE SERVER")
    print("=" * 66)
    print(f"  1) Laptop 2 SCADA Monitor  : http://localhost:8502")
    print(f"  2) Workers' Personal Phones: http://{lan_ip}:8504")
    print("     (Connect phones to the same Wi-Fi/hotspot and open that URL or scan the QR code on port 8502!)")
    print("=" * 66)
    print("Press Ctrl+C to stop both servers.\n")

    p_rx = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "rx_dashboard.py",
            "--server.address",
            "0.0.0.0",
            "--server.port",
            "8502",
        ]
    )
    p_mob = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "worker_mobile.py",
            "--server.address",
            "0.0.0.0",
            "--server.port",
            "8504",
            "--server.headless",
            "true",
        ]
    )

    try:
        while True:
            time.sleep(1.0)
            if p_rx.poll() is not None or p_mob.poll() is not None:
                break
    except KeyboardInterrupt:
        print("\nStopping AcoustiLink servers...")
    finally:
        for p in (p_rx, p_mob):
            if p.poll() is None:
                p.terminate()


if __name__ == "__main__":
    main()
