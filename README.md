# AcoustiLink: Noise-Aware, Self-Adapting Acoustic Data Link

**AcoustiLink** is an offline, hardware-free acoustic communication system written in Python. It transmits short industrial alerts and text messages between ordinary speakers and microphones with **no Wi-Fi, Bluetooth, or cellular radio** — measuring ambient noise in real time, selecting the optimal frequency band and modulation mode via an **Explainable Random Forest controller**, protecting packets with **Reed-Solomon FEC**, **CRC-16**, and optional **AES-128-GCM encryption**, and proving its gains over conventional Fixed FSK with reproducible head-to-head benchmarks.

---

## Implemented Features (Complete Stack)
1. **6-Tier Adaptive Mode Ladder (`acoustilink/config.py`, `acoustilink/modem.py`)**:
   - **Mode 0–3**: Continuous-Phase Binary FSK across low/mid/high bands (`1.5/2.5`, `2.5/3.5`, `4.0/5.0`, `4.2/5.4 kHz`) at `100 / 50 / 25 bps` with non-coherent quadrature energy detection.
   - **Mode 4 (`CSS_ROBUST`)**: Pure-software **Acoustic Chirp Spread Spectrum** (`2.0–5.5 kHz`, +22.4 dB matched-filter processing gain — uses only your laptop speaker & mic).
   - **Mode 5 (`CSS_LONGRANGE`)**: Ultra-Long-Range CSS + **3× soft-combining repetition** + heavy **Reed-Solomon FEC** (`nsym=10`) that decodes reliably even at **negative SNR** (signal buried beneath noise).
2. **Noise-Immune Synchronization & Framing (`acoustilink/modem.py`, `acoustilink/protocol.py`)**:
   - 150 ms wideband linear chirp preamble with normalized FFT matched-filter detection and live **preamble SNR estimation**.
   - 3-byte robust CSS control header (`mode_id`, flags, payload length, CRC-8) so the receiver automatically switches to whatever mode the AI selected.
   - **Compact Binary Telemetry Compression**: packs `"M01 | 65.4C | Maintenance required | E04 [CRITICAL]"` into **6 bytes** (>83% airtime reduction).
   - **AES-128-GCM** authenticated encryption toggle + **Reed-Solomon FEC** + **CRC-16-CCITT**.
3. **Explainable ML Controller & Self-Healing Ladder (`acoustilink/noise.py`, `acoustilink/controller.py`)**:
   - Privacy-preserving 12-band FFT noise analyzer (`300 Hz – 8 kHz` — never saves speech audio).
   - Random Forest trained with **strict session-level train/test split** and evaluated on **held-out unseen mixed noise** (`speech + fan + factory machine`) against both Fixed FSK and a Hand-Written Rule Table.
   - **Self-Healing Mode Ladder**: automatically steps down on CRC failure and recovers upward after consecutive clean decodes.
4. **Acoustic Channel Digital Twin & Hardware Tools (`acoustilink/channel.py`, `sweep_test.py`, `tx_cli.py`, `rx_cli.py`)**:
   - Simulates distance attenuation (`-6 dB/doubling`), multipath room echo (RIR), speaker/mic bandpass roll-off, mild soft clipping, and 7 realistic noise environments.
   - Includes `sweep_test.py` to calibrate real laptop speaker/mic passbands in 30 seconds.
5. **Interactive Streamlit Dashboard (`dashboard.py`)**:
   - Live Break-and-Recover side-by-side demo with playable WAV audio & real-time spectrograms.
   - Explainable AI (XAI) panel showing 12-band room noise & driving features.
   - One-Click Noise Benchmark & Headline Distance-vs-Reliability Chart with CSV export.

---

## Quick Start (On Your Laptops)

```bash
# 1. Activate environment
cd acoustilink
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Train the Random Forest controller (or use the pre-trained models/acoustilink_rf.joblib)
python train_model.py

# 3. Launch the Interactive Dashboard (runs 100% offline at http://localhost:8501)
streamlit run dashboard.py
```

### Live Two-Laptop Hardware Commands
```bash
# Step A: Measure your real laptop speaker/mic passband (generates data/sweep_response.png)
python sweep_test.py             # Add --simulate to test without speaker/mic

# Step B: Laptop 2 (Receiver) listens on microphone
python rx_cli.py --duration 8

# Step C: Laptop 1 (Transmitter) senses room noise, picks best mode via ML, and plays acoustic frame
python tx_cli.py --compact --encrypt --priority

# Or test full round-trip on one laptop without speaker/mic:
python tx_cli.py --sim --compact --scenario machine --distance 3.0
```

### Run Automated Verification Tests
```bash
pytest -v
```
