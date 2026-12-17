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


def test_ack_nack_detection_and_separation():
    from acoustilink.ack import (
        detect_ack_or_nack,
        generate_ack_waveform,
        generate_nack_waveform,
    )

    cfg = ChannelConfig(scenario="machine", distance_m=2.5, noise_rms=0.22, echo_strength=0.30)
    rng = np.random.default_rng(101)

    rx_ack, _, _ = simulate_channel(generate_ack_waveform(), cfg, rng=rng)
    res_ack = detect_ack_or_nack(rx_ack)
    assert res_ack.status == "ACK"

    rx_nack, _, _ = simulate_channel(generate_nack_waveform(), cfg, rng=rng)
    res_nack = detect_ack_or_nack(rx_nack)
    assert res_nack.status == "NACK"

    _, silence_noise, _ = simulate_channel(np.zeros(4800, dtype=np.float32), cfg, rng=rng)
    res_to = detect_ack_or_nack(silence_noise)
    assert res_to.status == "TIMEOUT"


def test_closed_loop_burst_jam_self_healing_recovery():
    from acoustilink.ack import run_simulated_closed_loop

    ctrl = AdaptiveMLController.load(DEFAULT_MODEL_PATH) if DEFAULT_MODEL_PATH.exists() else None
    telem = IndustrialTelemetry(device_id=2, temperature_c=78.5, status_code=2, error_code=11, priority=1)
    cfg = ChannelConfig(scenario="speech", distance_m=2.0, noise_rms=0.20, echo_strength=0.25)

    res = run_simulated_closed_loop(
        channel_cfg=cfg,
        ml_controller=ctrl,
        telemetry=telem,
        start_mode_id=1,
        max_retries=3,
        force_first_attempt_burst_jam=True,
        rng=np.random.default_rng(2026),
    )
    assert res.delivered
    assert res.acknowledged
    assert res.total_attempts >= 2
    assert res.attempts[0].feedback_heard.status != "ACK"
    assert res.attempts[-1].feedback_heard.status == "ACK"
    assert "M02" in res.decoded_text


def test_real_room_logger_append_summarize_and_plot(tmp_path):
    from acoustilink.real_logger import (
        RealTrialRecord,
        append_real_trial,
        load_real_results,
        plot_real_room_summary,
        summarize_real_results,
    )

    csv_path = tmp_path / "real_room_results.csv"
    png_path = tmp_path / "real_room_comparison.png"

    for i in range(1, 5):
        append_real_trial(
            RealTrialRecord(
                room_label="Hall-A",
                distance_m=2.0,
                noise_type="speech",
                strategy="Fixed FSK (Baseline)",
                trial_num=i,
                mode_used="FSK_FAST_LOW",
                success=(i == 1),
                crc_ok=(i == 1),
                rs_corrected_bytes=0,
                raw_ber=0.0 if i == 1 else 0.12,
                est_snr_db=-2.5,
                airtime_sec=2.1,
                goodput_bps=22.8 if i == 1 else 0.0,
                ack_received=(i == 1),
            ),
            csv_path=csv_path,
        )
        append_real_trial(
            RealTrialRecord(
                room_label="Hall-A",
                distance_m=2.0,
                noise_type="speech",
                strategy="AcoustiLink ML (Adaptive)",
                trial_num=i,
                mode_used="FSK_FAST_HIGH",
                success=True,
                crc_ok=True,
                rs_corrected_bytes=1,
                raw_ber=0.002,
                est_snr_db=3.5,
                airtime_sec=2.4,
                goodput_bps=20.0,
                ack_received=True,
            ),
            csv_path=csv_path,
        )

    df = load_real_results(csv_path)
    assert len(df) == 8
    summary = summarize_real_results(df)
    assert len(summary) == 2
    ml_row = summary[summary["Strategy"] == "AcoustiLink ML (Adaptive)"].iloc[0]
    fsk_row = summary[summary["Strategy"] == "Fixed FSK (Baseline)"].iloc[0]
    assert ml_row["PSR (%)"] == 100.0
    assert ml_row["ACK Rate (%)"] == 100.0
    assert fsk_row["PSR (%)"] == 25.0

    saved = plot_real_room_summary(summary, out_png=png_path)
    assert saved is not None and saved.exists()


def test_auto_sensors_and_live_mobile_feed(tmp_path):
    from acoustilink.live_feed import (
        acknowledge_latest_alert,
        generate_qr_png_bytes,
        load_live_alerts,
        publish_decoded_alert,
    )
    from acoustilink.sensors import sample_live_sensor

    r_cnc = sample_live_sensor("industrial_auto", step=2)
    r_host = sample_live_sensor("host_system", step=2)
    assert 10.0 <= r_cnc.telemetry.temperature_c <= 120.0
    assert 10.0 <= r_host.telemetry.temperature_c <= 120.0

    # Roundtrip auto sensor packet and publish to live mobile alert feed
    tx = encode_message(telemetry=r_cnc.telemetry, mode=MODES_BY_ID[1], use_fec=True)
    cfg = ChannelConfig(scenario="quiet", distance_m=1.0, noise_rms=0.01)
    rx, _, _ = simulate_channel(tx.waveform, cfg, rng=np.random.default_rng(88))
    res = decode_waveform(rx, use_fec=True)
    assert res.success

    feed_path = tmp_path / "live_alerts.json"
    entry = publish_decoded_alert(res, room_label="Bay-3", ack_sent="ACK SENT", feed_path=feed_path)
    assert entry["success"]
    assert entry["temperature_c"] == r_cnc.telemetry.temperature_c

    loaded = load_live_alerts(feed_path)
    assert loaded["latest"]["room_label"] == "Bay-3"
    assert not loaded["latest"]["worker_acked"]

    acknowledge_latest_alert(worker_name="Ravi-Tech", feed_path=feed_path)
    loaded2 = load_live_alerts(feed_path)
    assert loaded2["latest"]["worker_acked"]
    assert "Ravi-Tech" in loaded2["latest"]["worker_ack_by"]

    qr_bytes = generate_qr_png_bytes("http://192.168.1.10:8504")
    assert qr_bytes is not None and qr_bytes[:4] == b"\x89PNG"


