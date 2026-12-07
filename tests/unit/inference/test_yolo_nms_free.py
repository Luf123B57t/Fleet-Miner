from __future__ import annotations

import pytest
import torch

from fleet_miner.inference.yolo_nms_free import (
    UltralyticsNMSFreeProbabilityCaptureError,
    _capture_distributions,
    normalized_class_distribution,
)


def test_nms_free_capture_keeps_each_selected_hypothesis_full_class_distribution() -> None:
    logits = torch.tensor([[[0.0, 2.0], [1.0, 0.0], [-1.0, -2.0]]])  # B, C, hypotheses
    scores = logits.sigmoid().transpose(1, 2)
    emitted = torch.tensor(
        [[[1.0, 2.0, 3.0, 4.0, scores[0, 1, 0], 0.0], [5.0, 6.0, 7.0, 8.0, scores[0, 0, 1], 1.0]]]
    )

    captured = _capture_distributions(
        (emitted, {"one2one": {"scores": logits}}),
        names={0: "car", 1: "person", 2: "bike"},
        max_det=2,
        confidence=0.25,
    )

    assert len(captured[0]) == 2
    assert captured[0][0]["car"] > captured[0][0]["person"]
    assert captured[0][1]["person"] > captured[0][1]["car"]
    assert all(sum(distribution.values()) == pytest.approx(1.0) for distribution in captured[0])


@pytest.mark.parametrize(
    "preds",
    [
        torch.zeros(1, 6),
        (torch.zeros(1, 2, 6), {"one2one": {"scores": torch.zeros(1, 2, 2)}}),
    ],
)
def test_nms_free_capture_rejects_unknown_vendor_layout(preds) -> None:
    with pytest.raises(UltralyticsNMSFreeProbabilityCaptureError):
        _capture_distributions(preds, names={0: "car", 1: "person", 2: "bike"}, max_det=2, confidence=0.25)


def test_nms_free_distribution_rejects_invalid_scores_or_ontology() -> None:
    with pytest.raises(UltralyticsNMSFreeProbabilityCaptureError):
        normalized_class_distribution([float("nan")], {0: "car"})
    with pytest.raises(UltralyticsNMSFreeProbabilityCaptureError):
        normalized_class_distribution([1.0, 1.0], {0: "car"})
