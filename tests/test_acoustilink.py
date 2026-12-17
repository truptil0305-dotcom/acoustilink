"""End-to-end automated verification tests for AcoustiLink DSP, protocol, FEC, encryption, and ML controller."""

import numpy as np
import pytest

from acoustilink.channel import ChannelConfig, simulate_channel
from acoustilink.config import MODES_BY_ID, SAMPLE_RATE
from acoustilink.controller import (
    DEFAULT_MODEL_PATH,
    AdaptiveMLController,
    RuleTableController,
    SelfHealingLadder,
)
from acoustilink.modem import decode_waveform, encode_message
from acoustilink.noise import FEATURE_NAMES, extract_noise_features
from acoustilink.protocol import IndustrialTelemetry, crc8, crc16_ccitt


def test_compact_telemetry_roundtrip_and_savings():
    t = IndustrialTelemetry(device_id=1, temperature_c=65.4, status_code=1, error_code=4, priority=1)
    packed = t.pack()
    assert len(packed) == 6
    unpacked = IndustrialTelemetry.unpack(packed)
    assert unpacked == t
    human = unpacked.to_human_text()
    assert "M01" in human and "65.4C" in human and "E04" in human
    assert len(packed) < len(human.encode("utf-8")) * 0.25  # >75% compression


def test_crc_detects_single_bit_flip():
    msg = b"AcoustiLink"
    flipped = bytearray(msg)
    flipped[3] ^= 0x01
    assert crc8(msg) != crc8(bytes(flipped))
    assert crc16_ccitt(msg) != crc16_ccitt(bytes(flipped))


@pytest.mark.parametrize("mode_id", [0, 1, 2, 3, 4, 5])
def test_all_six_modes_clean_roundtrip(mode_id: int):
    mode = MODES_BY_ID[mode_id]
    telemetry = IndustrialTelemetry(device_id=7, temperature_c=72.5, status_code=2, error_code=9, priority=1)
    tx = encode_message(telemetry=telemetry, mode=mode, encrypt=False, use_fec=True)
    cfg = ChannelConfig(scenario="quiet", distance_m=1.5, noise_rms=0.015, echo_strength=0.18)
    rx, _, _ = simulate_channel(tx.waveform, cfg, rng=np.random.default_rng(100 + mode_id))
    res = decode_waveform(rx, use_fec=True, ground_truth_bits=tx.payload_bits)
    assert res.sync_found
    assert res.header_ok
    assert res.crc_ok
    assert res.success
    assert res.mode_id == mode_id
    assert res.telemetry == telemetry


def test_aes_gcm_encryption_and_wrong_key_rejection():
    mode = MODES_BY_ID[1]
    secret_msg = "AUTH-TOKEN-9942"
    tx = encode_message(message=secret_msg, mode=mode, encrypt=True, use_fec=True)
    cfg = ChannelConfig(scenario="quiet", distance_m=1.0, noise_rms=0.01, echo_strength=0.1)
    rx, _, _ = simulate_channel(tx.waveform, cfg, rng=np.random.default_rng(77))

    ok_res = decode_waveform(rx, use_fec=True)
    assert ok_res.success
    assert ok_res.encrypted
    assert ok_res.text == secret_msg

    bad_res = decode_waveform(rx, aes_key=b"WrongKey12345678", use_fec=True)
    assert not bad_res.success
    assert "AES-GCM" in bad_res.error_reason


def test_css_long_range_survives_severe_negative_snr():
    """Verify Mode 5 (CSS + 3x soft combining + RS FEC) decodes cleanly where Fixed FSK completely fails."""
    telemetry = IndustrialTelemetry(device_id=1, temperature_c=65.4, status_code=1, error_code=4, priority=1)
    cfg = ChannelConfig(scenario="machine", distance_m=6.0, noise_rms=0.16, echo_strength=0.35)
    rng = np.random.default_rng(314)

    tx_fsk = encode_message(telemetry=telemetry, mode=MODES_BY_ID[0], use_fec=False)
    rx_fsk, _, _ = simulate_channel(tx_fsk.waveform, cfg, rng=rng)
    res_fsk = decode_waveform(rx_fsk, use_fec=False)

    tx_css = encode_message(telemetry=telemetry, mode=MODES_BY_ID[5], use_fec=True)
    rx_css, _, true_snr = simulate_channel(tx_css.waveform, cfg, rng=rng)
    res_css = decode_waveform(rx_css, use_fec=True)

    assert true_snr < -3.0  # Signal is strictly buried under noise!
    assert not res_fsk.success
    assert res_css.success
    assert res_css.telemetry == telemetry


def test_noise_feature_extraction_and_self_healing_ladder():
    rng = np.random.default_rng(12)
    audio = rng.standard_normal(SAMPLE_RATE).astype(np.float32) * 0.1
    prof = extract_noise_features(audio)
    assert len(prof.features) == len(FEATURE_NAMES)
    assert np.all(np.isfinite(prof.features))

    ladder = SelfHealingLadder(current_mode_id=1, recover_after_successes=2)
    m_down, _ = ladder.record_outcome(False, snr_db=-2.0)
    assert m_down.mode_id == 2
    ladder.record_outcome(True, snr_db=8.0)
    m_up, _ = ladder.record_outcome(True, snr_db=9.0)
    assert m_up.mode_id == 1


def test_trained_ml_controller_loads_and_explains():
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Run train_model.py before testing saved model.")
    ctrl = AdaptiveMLController.load(DEFAULT_MODEL_PATH)
    cfg = ChannelConfig(scenario="speech", distance_m=2.0, noise_rms=0.22)
    _, ambient, _ = simulate_channel(np.zeros(2400, dtype=np.float32), cfg, rng=np.random.default_rng(55))
    dec, _ = ctrl.select_mode_from_audio(ambient, distance_m=2.0)
    assert dec.mode.mode_id in MODES_BY_ID
    assert dec.inference_time_ms < 250.0
    assert len(dec.top_drivers) >= 3
    # Under heavy speech (<3.5 kHz), ML should avoid low-band 1.5/2.5 kHz Mode 0
    assert dec.mode.mode_id != 0

    rule = RuleTableController().select_mode(extract_noise_features(ambient))
    assert rule.mode.mode_id in MODES_BY_ID
