"""
Train the AcoustiLink Random Forest controller using real DSP transmissions through the
Acoustic Channel Digital Twin, with strict session-level train/test splitting and evaluation
on completely held-out unseen mixed noise.
"""

import argparse
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, classification_report

from acoustilink.channel import ChannelConfig, simulate_channel
from acoustilink.config import MODE_LADDER, MODES_BY_ID, SAMPLE_RATE
from acoustilink.controller import (
    DEFAULT_MODEL_PATH,
    AdaptiveMLController,
    RuleTableController,
)
from acoustilink.modem import decode_waveform, encode_message
from acoustilink.noise import extract_noise_features
from acoustilink.protocol import IndustrialTelemetry

TRAIN_SCENARIOS = [
    "quiet",
    "fan",
    "speech",
    "machine",
    "high_hiss",
    "narrowband_jammer",
]


def evaluate_optimal_mode_for_session(
    cfg: ChannelConfig,
    rng: np.random.Generator,
    pre_encoded: Dict[int, object],
    packets_per_mode: int = 2,
) -> Tuple[np.ndarray, int, Dict[int, float]]:
    """
    Sense ambient noise for a session, test candidate modes in order from fastest to slowest,
    and label the session with the fastest mode that reliably succeeds (100% clean decode)
    — maximizing useful goodput while maintaining reliability.
    """
    # 1. Capture 1s ambient noise clip for this session
    _, ambient_1s, _ = simulate_channel(np.zeros(int(0.05 * SAMPLE_RATE), dtype=np.float32), cfg, rng=rng)
    profile = extract_noise_features(ambient_1s)
    feat_vec = AdaptiveMLController.build_feature_vector(profile, distance_m=cfg.distance_m)

    # 2. Evaluate modes from fastest to slowest; fall back to Mode 5 if 0..4 fail
    psr_by_mode: Dict[int, float] = {}
    chosen_mode: int = 5
    for tier in ([0, 1], [2], [3], [4]):
        tier_candidates: List[Tuple[float, int]] = []
        for mode_id in tier:
            tx = pre_encoded[mode_id]
            ok_count = 0
            ber_sum = 0.0
            for _ in range(packets_per_mode):
                rx, _, _ = simulate_channel(tx.waveform, cfg, rng=rng)  # type: ignore
                res = decode_waveform(rx, use_fec=True, ground_truth_bits=tx.payload_bits)  # type: ignore
                if res.success:
                    ok_count += 1
                ber_sum += res.raw_ber if res.raw_ber is not None else (0.0 if res.success else 0.5)
            psr = ok_count / packets_per_mode
            mean_ber = ber_sum / packets_per_mode
            psr_by_mode[mode_id] = psr
            if psr >= 1.0 and mean_ber < 0.015:
                tier_candidates.append((mean_ber, mode_id))
        if tier_candidates:
            tier_candidates.sort(key=lambda item: item[0])
            chosen_mode = tier_candidates[0][1]
            break

    return feat_vec, chosen_mode, psr_by_mode


def generate_dataset(
    sessions_per_scenario: int = 24,
    packets_per_mode: int = 2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[int]]:
    """Generate labeled training sessions across diverse rooms, noise levels, echoes, and distances."""
    rng = np.random.default_rng(seed)
    telemetry = IndustrialTelemetry(device_id=1, temperature_c=65.4, status_code=1, error_code=4, priority=0)
    pre_encoded = {
        mid: encode_message(telemetry=telemetry, mode=MODES_BY_ID[mid], use_fec=True)
        for mid in range(5)
    }
    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    scenarios_list: List[str] = []
    session_ids: List[int] = []

    sid = 0
    for scenario in TRAIN_SCENARIOS:
        for _ in range(sessions_per_scenario):
            if scenario == "quiet":
                noise_rms = float(rng.uniform(0.008, 0.05))
                dist_m = float(rng.choice([0.8, 1.5, 2.5, 4.0, 6.5, 9.5]))
            else:
                noise_rms = float(rng.uniform(0.08, 0.38))
                dist_m = float(rng.choice([0.8, 1.5, 2.5, 4.0, 6.0, 8.5]))

            echo = float(rng.uniform(0.10, 0.45))
            cfg = ChannelConfig(
                scenario=scenario,
                distance_m=dist_m,
                noise_rms=noise_rms,
                echo_strength=echo,
            )
            feat, best_mode, _ = evaluate_optimal_mode_for_session(
                cfg, rng=rng, pre_encoded=pre_encoded, packets_per_mode=packets_per_mode
            )
            X_list.append(feat)
            y_list.append(best_mode)
            scenarios_list.append(scenario)
            session_ids.append(sid)
            sid += 1

    return np.vstack(X_list), np.array(y_list, dtype=np.int64), scenarios_list, session_ids


def evaluate_unseen_mixed(
    ml_ctrl: AdaptiveMLController,
    n_sessions: int = 24,
    seed: int = 999,
) -> Dict[str, float]:
    """
    Evaluate trained ML controller vs Hand-Written Rule Table on completely UNSEEN
    mixed noise (speech + fan + factory machine whine), measuring actual packet survival & goodput!
    """
    rng = np.random.default_rng(seed)
    rule_ctrl = RuleTableController()
    telemetry = IndustrialTelemetry(device_id=1, temperature_c=65.4, status_code=1, error_code=4, priority=0)

    ml_ok, rule_ok, fsk_ok = 0, 0, 0
    ml_gp, rule_gp, fsk_gp = [], [], []

    for _ in range(n_sessions):
        cfg = ChannelConfig(
            scenario="mixed_unseen",
            distance_m=float(rng.choice([1.2, 2.0, 3.2, 5.0])),
            noise_rms=float(rng.uniform(0.14, 0.34)),
            echo_strength=float(rng.uniform(0.20, 0.42)),
        )
        _, ambient_1s, _ = simulate_channel(np.zeros(int(0.05 * SAMPLE_RATE), dtype=np.float32), cfg, rng=rng)
        prof = extract_noise_features(ambient_1s)

        # ML choice
        m_ml = ml_ctrl.select_mode(prof, distance_m=cfg.distance_m).mode
        tx_ml = encode_message(telemetry=telemetry, mode=m_ml, use_fec=True)
        rx_ml, _, _ = simulate_channel(tx_ml.waveform, cfg, rng=rng)
        res_ml = decode_waveform(rx_ml, use_fec=True)
        if res_ml.success:
            ml_ok += 1
            ml_gp.append(tx_ml.useful_bits / tx_ml.duration_sec)
        else:
            ml_gp.append(0.0)

        # Rule table choice
        m_rule = rule_ctrl.select_mode(prof, distance_hint_m=cfg.distance_m).mode
        tx_r = encode_message(telemetry=telemetry, mode=m_rule, use_fec=True)
        rx_r, _, _ = simulate_channel(tx_r.waveform, cfg, rng=rng)
        res_r = decode_waveform(rx_r, use_fec=True)
        if res_r.success:
            rule_ok += 1
            rule_gp.append(tx_r.useful_bits / tx_r.duration_sec)
        else:
            rule_gp.append(0.0)

        # Fixed FSK baseline
        m_fsk = MODES_BY_ID[0]
        tx_f = encode_message(telemetry=telemetry, mode=m_fsk, use_fec=False)
        rx_f, _, _ = simulate_channel(tx_f.waveform, cfg, rng=rng)
        res_f = decode_waveform(rx_f, use_fec=False)
        if res_f.success:
            fsk_ok += 1
            fsk_gp.append(tx_f.useful_bits / tx_f.duration_sec)
        else:
            fsk_gp.append(0.0)

    return {
        "unseen_sessions": n_sessions,
        "fixed_fsk_psr_pct": round(100.0 * fsk_ok / n_sessions, 1),
        "rule_table_psr_pct": round(100.0 * rule_ok / n_sessions, 1),
        "ml_controller_psr_pct": round(100.0 * ml_ok / n_sessions, 1),
        "fixed_fsk_goodput_bps": round(float(np.mean(fsk_gp)), 2),
        "rule_table_goodput_bps": round(float(np.mean(rule_gp)), 2),
        "ml_controller_goodput_bps": round(float(np.mean(ml_gp)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AcoustiLink Random Forest controller.")
    parser.add_argument("--sessions", type=int, default=28, help="Sessions per noise scenario")
    parser.add_argument("--packets", type=int, default=2, help="Probe packets per mode during labeling")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[AcoustiLink] Generating {args.sessions * len(TRAIN_SCENARIOS)} acoustic training sessions...")
    X, y, scenarios, _ = generate_dataset(
        sessions_per_scenario=args.sessions,
        packets_per_mode=args.packets,
        seed=args.seed,
    )

    # Strict session-level 80/20 stratified-by-scenario split
    rng = np.random.default_rng(args.seed + 7)
    train_idx, test_idx = [], []
    for sc in TRAIN_SCENARIOS:
        idxs = np.array([i for i, s in enumerate(scenarios) if s == sc])
        rng.shuffle(idxs)
        split = int(0.8 * len(idxs))
        train_idx.extend(idxs[:split].tolist())
        test_idx.extend(idxs[split:].tolist())

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    ctrl = AdaptiveMLController()
    ctrl.fit(X_train, y_train, random_state=args.seed)

    y_pred = ctrl.model.predict(X_test)  # type: ignore
    test_acc = float(accuracy_score(y_test, y_pred))

    print(f"[AcoustiLink] Session-split test accuracy: {test_acc * 100:.1f}% ({len(X_train)} train / {len(X_test)} test)")
    present_labels = sorted(list(set(y_test.tolist()) | set(y_pred.tolist())))
    print(
        classification_report(
            y_test,
            y_pred,
            labels=present_labels,
            target_names=[MODES_BY_ID[i].name for i in present_labels],
            zero_division=0,
        )
    )

    print("[AcoustiLink] Evaluating generalization on held-out UNSEEN mixed noise (speech + fan + machine)...")
    unseen_metrics = evaluate_unseen_mixed(ctrl, n_sessions=24, seed=999)
    print(json.dumps(unseen_metrics, indent=2))

    # Refit final model on all labeled training scenarios for best live deployment performance
    final_ctrl = AdaptiveMLController(
        metadata={
            "train_sessions": int(len(X)),
            "session_split_accuracy": round(test_acc, 4),
            "unseen_mixed_eval": unseen_metrics,
            "class_distribution": {
                MODES_BY_ID[int(k)].name: int(v)
                for k, v in zip(*np.unique(y, return_counts=True))
            },
            "training_time_sec": round(time.perf_counter() - t0, 1),
        }
    )
    final_ctrl.fit(X, y, random_state=args.seed)
    final_ctrl.save(args.out)

    report_path = Path(__file__).resolve().parent / "data" / "training_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(final_ctrl.metadata, indent=2))
    print(f"[AcoustiLink] Saved trained model to {args.out}")
    print(f"[AcoustiLink] Saved report to {report_path}")


if __name__ == "__main__":
    main()
