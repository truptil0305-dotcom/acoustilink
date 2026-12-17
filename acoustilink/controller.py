"""Adaptive ML Link Controller (Random Forest + XAI), Rule-Table Baseline, and Self-Healing Mode Ladder."""

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .config import MODE_LADDER, MODES_BY_ID, SAMPLE_RATE, LinkMode
from .noise import FEATURE_LABELS, FEATURE_NAMES, NoiseProfile, extract_noise_features

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "acoustilink_rf.joblib"


@dataclass
class ControllerDecision:
    """Decision + Explainable AI rationale produced by a link controller."""
    mode: LinkMode
    probabilities: Dict[str, float]
    inference_time_ms: float
    top_drivers: List[Tuple[str, float, float]]  # (human_label, contribution_weight, feature_value)
    rationale: str
    controller_name: str


class RuleTableController:
    """
    Hand-written rule-table baseline ('if-else') used for fair comparison against Random Forest.
    Demonstrates why learned ML outperforms rigid thresholds in mixed/unseen noise.
    """

    def select_mode(
        self,
        noise_profile: NoiseProfile,
        distance_hint_m: Optional[float] = None,
        high_priority: bool = False,
    ) -> ControllerDecision:
        t0 = time.perf_counter()
        rms = noise_profile.rms_db
        ratio = noise_profile.low_to_high_ratio_db

        if high_priority and rms > -16.0:
            chosen = 5
            reason = "Rule: high priority + loud room -> Long-Range CSS"
        elif rms < -28.0:
            chosen = 0
            reason = f"Rule: quiet room (RMS {rms:.1f} dB) -> Fast Low-Band FSK"
        elif rms > -12.0:
            chosen = 4
            reason = f"Rule: very loud noise (RMS {rms:.1f} dB) -> Chirp Spread Spectrum"
        elif ratio > 4.0:
            chosen = 1 if rms < -18.0 else 3
            reason = f"Rule: low-band dominant (+{ratio:.1f} dB) -> High-Band FSK"
        elif ratio < -4.0:
            chosen = 0
            reason = f"Rule: high-band dominant ({ratio:.1f} dB) -> Low-Band FSK"
        else:
            chosen = 2
            reason = f"Rule: balanced noise (RMS {rms:.1f} dB) -> Mid FSK"

        mode = MODES_BY_ID[chosen]
        probs = {m.name: (1.0 if m.mode_id == chosen else 0.0) for m in MODE_LADDER}
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return ControllerDecision(
            mode=mode,
            probabilities=probs,
            inference_time_ms=dt_ms,
            top_drivers=[
                ("Overall Loudness (RMS dB)", 0.6, rms),
                ("Low (<3.5k) vs High (>=3.5k) Ratio", 0.4, ratio),
            ],
            rationale=reason,
            controller_name="Hand-Written Rule Table",
        )


class AdaptiveMLController:
    """Random Forest adaptive link controller with Explainable AI feature attribution."""

    def __init__(
        self,
        model: Optional[RandomForestClassifier] = None,
        feature_mean: Optional[np.ndarray] = None,
        feature_std: Optional[np.ndarray] = None,
        metadata: Optional[Dict] = None,
    ):
        self.model = model
        self.feature_mean = feature_mean
        self.feature_std = feature_std
        self.metadata = metadata or {}

    @property
    def is_trained(self) -> bool:
        return self.model is not None

    def fit(self, X: np.ndarray, y: np.ndarray, random_state: int = 42) -> "AdaptiveMLController":
        """Train Random Forest on noise features + optional distance/SNR context."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        self.feature_mean = np.mean(X, axis=0)
        self.feature_std = np.std(X, axis=0) + 1e-6
        self.model = RandomForestClassifier(
            n_estimators=180,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )
        self.model.fit(X, y)
        return self

    def save(self, path: Path = DEFAULT_MODEL_PATH) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "feature_mean": self.feature_mean,
                "feature_std": self.feature_std,
                "feature_names": self.get_feature_names(),
                "metadata": self.metadata,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path = DEFAULT_MODEL_PATH) -> "AdaptiveMLController":
        bundle = joblib.load(path)
        return cls(
            model=bundle["model"],
            feature_mean=bundle["feature_mean"],
            feature_std=bundle["feature_std"],
            metadata=bundle.get("metadata", {}),
        )

    @staticmethod
    def get_feature_names() -> List[str]:
        # 17 spectral noise features + estimated_distance_m (18 total)
        return FEATURE_NAMES + ["estimated_distance_m"]

    @staticmethod
    def build_feature_vector(noise_profile: NoiseProfile, distance_m: float = 1.5) -> np.ndarray:
        return np.append(noise_profile.features, float(distance_m))

    def global_feature_importance(self) -> List[Tuple[str, float]]:
        """Return sorted (human_label, importance) pairs from the trained Random Forest."""
        if self.model is None:
            return []
        names = self.get_feature_names()
        imps = self.model.feature_importances_
        out = []
        for name, imp in zip(names, imps):
            label = FEATURE_LABELS.get(name, "Estimated Link Distance (m)")
            out.append((label, float(imp)))
        out.sort(key=lambda x: x[1], reverse=True)
        return out

    def select_mode(
        self,
        noise_profile: NoiseProfile,
        distance_m: float = 1.5,
        high_priority: bool = False,
    ) -> ControllerDecision:
        """Predict optimal transmission mode and produce an XAI explanation."""
        if self.model is None:
            raise RuntimeError("AdaptiveMLController is not trained or loaded yet.")

        t0 = time.perf_counter()
        x_vec = self.build_feature_vector(noise_profile, distance_m=distance_m)
        proba = self.model.predict_proba(x_vec.reshape(1, -1))[0]
        classes = self.model.classes_
        prob_map = {m.name: 0.0 for m in MODE_LADDER}
        for cls_id, p in zip(classes, proba):
            prob_map[MODES_BY_ID[int(cls_id)].name] = float(p)

        ml_id = int(classes[int(np.argmax(proba))])
        ml_mode = MODES_BY_ID[ml_id]
        ml_conf_pct = prob_map[ml_mode.name] * 100.0

        # Priority override: step to the next safer tier while preserving band avoidance
        priority_upgrade_map = {0: 2, 1: 3, 2: 4, 3: 4, 4: 5, 5: 5}
        chosen_id = ml_id
        priority_note = ""
        if high_priority and ml_id < 5:
            chosen_id = priority_upgrade_map[ml_id]
            priority_note = f" -> upgraded to {MODES_BY_ID[chosen_id].name} for CRITICAL priority"

        mode = MODES_BY_ID[chosen_id]
        dt_ms = (time.perf_counter() - t0) * 1000.0

        # Local XAI attribution: combine global RF importance with sample z-score deviation
        names = self.get_feature_names()
        z_scores = np.abs((x_vec - self.feature_mean) / self.feature_std)
        local_weights = self.model.feature_importances_ * (0.4 + z_scores)
        total_w = float(np.sum(local_weights)) + 1e-12
        local_weights = local_weights / total_w

        order = np.argsort(local_weights)[::-1][:4]
        top_drivers: List[Tuple[str, float, float]] = []
        for idx in order:
            raw_name = names[int(idx)]
            label = FEATURE_LABELS.get(raw_name, "Estimated Link Distance (m)")
            top_drivers.append((label, float(local_weights[int(idx)]), float(x_vec[int(idx)])))

        top_label, _, top_val = top_drivers[0]
        rationale = (
            f"ML selected {ml_mode.name} ({ml_conf_pct:.0f}% confidence){priority_note} "
            f"— top driver: {top_label} ({top_val:.1f})."
        )

        return ControllerDecision(
            mode=mode,
            probabilities=prob_map,
            inference_time_ms=dt_ms,
            top_drivers=top_drivers,
            rationale=rationale,
            controller_name="AcoustiLink Random Forest",
        )

    def select_mode_from_audio(
        self,
        ambient_audio: np.ndarray,
        distance_m: float = 1.5,
        high_priority: bool = False,
        fs: int = SAMPLE_RATE,
    ) -> Tuple[ControllerDecision, NoiseProfile]:
        profile = extract_noise_features(ambient_audio, fs=fs)
        decision = self.select_mode(profile, distance_m=distance_m, high_priority=high_priority)
        return decision, profile


@dataclass
class SelfHealingLadder:
    """
    Automatic self-healing link manager:
    - Steps down to a more robust mode immediately on CRC/sync failure.
    - Steps cautiously back up after `recover_after_successes` consecutive clean packets.
    """
    current_mode_id: int = 0
    consecutive_failures: int = 0
    consecutive_successes: int = 0
    recover_after_successes: int = 3
    history: List[Dict] = field(default_factory=list)

    def sync_with_ml(self, ml_mode_id: int) -> LinkMode:
        """Accept ML recommendation unless ladder is actively holding a safer fallback."""
        if self.consecutive_failures == 0:
            self.current_mode_id = ml_mode_id
        else:
            # Never become *less* robust than ML suggests during active recovery
            self.current_mode_id = max(self.current_mode_id, ml_mode_id)
        return MODES_BY_ID[self.current_mode_id]

    def record_outcome(self, success: bool, snr_db: float = 0.0) -> Tuple[LinkMode, str]:
        """Update ladder state after a packet attempt and return (next_mode, action_note)."""
        prev_id = self.current_mode_id
        if success:
            self.consecutive_failures = 0
            self.consecutive_successes += 1
            if self.consecutive_successes >= self.recover_after_successes and self.current_mode_id > 0:
                self.current_mode_id -= 1
                self.consecutive_successes = 0
                note = f"Link stable -> stepped UP to faster {MODES_BY_ID[self.current_mode_id].name}"
            else:
                note = f"CRC OK -> holding {MODES_BY_ID[self.current_mode_id].name}"
        else:
            self.consecutive_successes = 0
            self.consecutive_failures += 1
            if self.current_mode_id < len(MODE_LADDER) - 1:
                self.current_mode_id += 1
                note = f"CRC FAIL -> self-healed DOWN to {MODES_BY_ID[self.current_mode_id].name}"
            else:
                note = "CRC FAIL -> already at maximum robustness (CSS_LONGRANGE)"

        self.history.append(
            {
                "prev_mode": MODES_BY_ID[prev_id].name,
                "next_mode": MODES_BY_ID[self.current_mode_id].name,
                "success": success,
                "snr_db": round(snr_db, 1),
                "action": note,
            }
        )
        return MODES_BY_ID[self.current_mode_id], note
