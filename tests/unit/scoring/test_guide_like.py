from types import SimpleNamespace

import pytest

from fleet_miner.scoring.guide_like import _entropy, compute_guide_like_scores


def _prediction(*instances):
    return SimpleNamespace(instances=instances)


def _instance(class_id: int, confidence: float):
    return SimpleNamespace(class_id=class_id, confidence=confidence)


def test_confidence_entropy_proxy_is_symmetric_and_peaks_at_half() -> None:
    assert _entropy(0.5) > _entropy(0.9)
    assert _entropy(0.5) > _entropy(0.1)
    assert _entropy(0.1) == pytest.approx(_entropy(0.9))


def test_guide_like_is_predicted_class_rare_normalized_and_deterministic() -> None:
    common = tuple(_instance(0, 0.9) for _ in range(90))
    rare = tuple(_instance(7, 0.5) for _ in range(10))
    predictions = {"rare": _prediction(*rare), "common": _prediction(*common), "empty": _prediction()}

    first = compute_guide_like_scores(predictions, calibrated_class_ids=frozenset({0}))
    second = compute_guide_like_scores(dict(reversed(tuple(predictions.items()))), calibrated_class_ids=frozenset({0}))

    assert first == second
    assert first["rare"].predicted_class_rarity > first["common"].predicted_class_rarity
    assert first["rare"].missing_class_ids == (7,)
    assert first["empty"].normalized_score == 0
    assert all(0 <= item.normalized_score <= 1 for item in first.values())
