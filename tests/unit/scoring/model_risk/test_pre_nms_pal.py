from __future__ import annotations

from fleet_miner.scoring.model_risk.pre_nms import PreNMSConfig, associate_pre_nms_counts


def _proposals() -> list[tuple[tuple[float, float, float, float], float]]:
    return [
        ((0, 0, 10, 10), 0.95),
        ((1, 1, 9, 9), 0.80),
        ((20, 20, 30, 30), 0.70),
    ]


def test_pal_counts_iou_supporting_proposals() -> None:
    assert associate_pre_nms_counts(_proposals(), [(0, 0, 10, 10)], PreNMSConfig()) == (2,)


def test_pal_tau_match_is_independent_and_configurable() -> None:
    assert associate_pre_nms_counts(_proposals(), [(0, 0, 10, 10)], PreNMSConfig(tau_match=0.75)) == (1,)


def test_pal_proposal_can_support_multiple_final_detections() -> None:
    final = [(0, 0, 10, 10), (1, 1, 9, 9)]
    assert associate_pre_nms_counts(_proposals(), final, PreNMSConfig()) == (2, 2)


def test_pal_filters_score_and_applies_deterministic_limit() -> None:
    proposals = _proposals() + [((0, 0, 10, 10), 0.2)]
    assert associate_pre_nms_counts(proposals, [(0, 0, 10, 10)], PreNMSConfig()) == (2,)
    limited = PreNMSConfig(pre_nms_max_boxes=1)
    assert associate_pre_nms_counts(_proposals(), [(0, 0, 10, 10)], limited) == (1,)
