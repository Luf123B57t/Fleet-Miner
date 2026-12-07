"""Run-local Fleet GUIDE-like v1 evidence for partial LIUS coverage.

This is deliberately not PAL GUIDE: YOLO canonical predictions expose only a
winning class and confidence, not the class probability vector needed by
exact CWIE.  It consumes predictions only and never reads U annotations.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GuideLikeConfig:
    config_version: str = "fleet-guide-like-v1"
    confidence_entropy_weight: float = 0.5
    predicted_class_rarity_weight: float = 0.5

    def __post_init__(self) -> None:
        weights = (self.confidence_entropy_weight, self.predicted_class_rarity_weight)
        if any(not math.isfinite(value) or value < 0 for value in weights):
            raise ValueError("Fleet GUIDE-like weights must be finite and non-negative")
        if not math.isclose(sum(weights), 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("Fleet GUIDE-like weights must sum to 1")


@dataclass(frozen=True, slots=True)
class GuideLikeScore:
    frame_id: str
    normalized_score: float
    confidence_entropy_proxy: float
    predicted_class_rarity: float
    missing_class_ids: tuple[int, ...]
    config_version: str


def _entropy(confidence: float) -> float:
    probability = min(max(float(confidence), 1e-6), 1 - 1e-6)
    return -(probability * math.log(probability) + (1 - probability) * math.log(1 - probability)) / math.log(2)


def compute_guide_like_scores(
    predictions: Mapping[str, object],
    *,
    calibrated_class_ids: frozenset[int],
    config: GuideLikeConfig = GuideLikeConfig(),
) -> dict[str, GuideLikeScore]:
    """Compute deterministic run-local evidence from predicted classes/confidence.

    ``predictions`` is intentionally the only source: no frame annotations,
    ground truth, or labeled/U dataset metadata participates in this score.
    """

    instances_by_frame = {
        frame_id: tuple(getattr(prediction, "instances", ()))
        for frame_id, prediction in predictions.items()
    }
    class_counts = Counter(
        int(instance.class_id)
        for instances in instances_by_frame.values()
        for instance in instances
    )
    total = sum(class_counts.values())
    rarity_by_class = {
        class_id: 1 - count / total
        for class_id, count in class_counts.items()
    } if total else {}
    raw: dict[str, tuple[float, float, tuple[int, ...]]] = {}
    for frame_id in sorted(instances_by_frame):
        instances = instances_by_frame[frame_id]
        entropy = sum(rarity_by_class[int(item.class_id)] * _entropy(float(item.confidence)) for item in instances)
        classes = {int(item.class_id) for item in instances}
        rarity = sum(rarity_by_class[class_id] for class_id in classes)
        raw[frame_id] = (entropy, rarity, tuple(sorted(classes.difference(calibrated_class_ids))))
    entropy_max = max((value[0] for value in raw.values()), default=0.0)
    rarity_max = max((value[1] for value in raw.values()), default=0.0)
    result: dict[str, GuideLikeScore] = {}
    for frame_id, (entropy, rarity, missing) in raw.items():
        entropy_normalized = entropy / entropy_max if entropy_max > 0 else 0.0
        rarity_normalized = rarity / rarity_max if rarity_max > 0 else 0.0
        score = config.confidence_entropy_weight * entropy_normalized + config.predicted_class_rarity_weight * rarity_normalized
        result[frame_id] = GuideLikeScore(
            frame_id=frame_id,
            normalized_score=min(max(score, 0.0), 1.0),
            confidence_entropy_proxy=min(max(entropy_normalized, 0.0), 1.0),
            predicted_class_rarity=min(max(rarity_normalized, 0.0), 1.0),
            missing_class_ids=missing,
            config_version=config.config_version,
        )
    return result
