"""Offline evaluation metric tests.

Future tests validate duplicate/coverage/median-uncertainty/runtime calculations
from static outputs without models, network, or production-state mutation.
"""

from __future__ import annotations

import math

import pytest

from fleet_miner.evaluation.metrics import (
    InvalidMetricInputError,
    MetricThreshold,
    area_under_risk_coverage_curve,
    area_under_sparsification_error,
    auprc_error_vs_uncertainty,
    auroc_error_vs_uncertainty,
    brier_score,
    cluster_coverage,
    compare_metric,
    duplicate_rate,
    error_yield_at_k,
    expected_calibration_error,
    median_uncertainty,
    multiclass_brier_score,
    multiclass_expected_calibration_error,
    multiclass_negative_log_likelihood,
    negative_log_likelihood,
    risk_coverage_curve,
    runtime_per_1k_frames,
    scene_coverage,
    sparsification_curve,
    spearman_error_vs_uncertainty,
    valuable_yield_at_k,
)

# ---------------------------------------------------------------------------
# duplicate_rate
# ---------------------------------------------------------------------------


def test_duplicate_rate_flags_near_identical_vectors() -> None:
    vectors = {
        "a": (1.0, 0.0),
        "b": (1.0, 0.0001),  # near-identical to a
        "c": (0.0, 1.0),  # orthogonal, distinct
    }
    rate = duplicate_rate(vectors, cosine_threshold=0.98)
    assert rate == pytest.approx(2 / 3)


def test_duplicate_rate_is_zero_for_no_similar_pairs() -> None:
    vectors = {"a": (1.0, 0.0), "b": (0.0, 1.0), "c": (0.0, -1.0)}
    assert duplicate_rate(vectors, cosine_threshold=0.98) == 0.0


def test_duplicate_rate_empty_batch_is_zero() -> None:
    assert duplicate_rate({}, cosine_threshold=0.98) == 0.0


def test_duplicate_rate_rejects_out_of_range_threshold() -> None:
    with pytest.raises(InvalidMetricInputError):
        duplicate_rate({"a": (1.0,)}, cosine_threshold=1.5)


# ---------------------------------------------------------------------------
# scene_coverage / cluster_coverage
# ---------------------------------------------------------------------------


def test_scene_coverage_ratio() -> None:
    selected = ["scene-1", "scene-2", "scene-1"]
    pool = ["scene-1", "scene-2", "scene-3", "scene-4"]
    assert scene_coverage(selected, pool) == pytest.approx(2 / 4)


def test_cluster_coverage_full_coverage() -> None:
    selected = ["c1", "c2", "c3"]
    pool = ["c1", "c2", "c3"]
    assert cluster_coverage(selected, pool) == 1.0


def test_coverage_rejects_empty_pool() -> None:
    with pytest.raises(InvalidMetricInputError):
        scene_coverage(["scene-1"], [])


# ---------------------------------------------------------------------------
# median_uncertainty
# ---------------------------------------------------------------------------


def test_median_uncertainty_basic() -> None:
    assert median_uncertainty([0.1, 0.5, 0.9]) == pytest.approx(0.5)


def test_median_uncertainty_ignores_none_values() -> None:
    assert median_uncertainty([0.2, None, 0.8]) == pytest.approx(0.5)


def test_median_uncertainty_all_none_returns_none() -> None:
    assert median_uncertainty([None, None]) is None


def test_median_uncertainty_rejects_out_of_range_score() -> None:
    with pytest.raises(InvalidMetricInputError):
        median_uncertainty([1.5])


# ---------------------------------------------------------------------------
# runtime_per_1k_frames
# ---------------------------------------------------------------------------


def test_runtime_per_1k_frames() -> None:
    assert runtime_per_1k_frames(total_seconds=20.0, frame_count=500) == pytest.approx(40.0)


def test_runtime_per_1k_frames_rejects_zero_frame_count() -> None:
    with pytest.raises(InvalidMetricInputError):
        runtime_per_1k_frames(total_seconds=1.0, frame_count=0)


def test_runtime_per_1k_frames_rejects_negative_seconds() -> None:
    with pytest.raises(InvalidMetricInputError):
        runtime_per_1k_frames(total_seconds=-1.0, frame_count=10)


# ---------------------------------------------------------------------------
# error_yield_at_k / valuable_yield_at_k
# ---------------------------------------------------------------------------


def test_error_yield_at_k() -> None:
    assert error_yield_at_k([True, True, False, False]) == 0.5


def test_valuable_yield_at_k() -> None:
    assert valuable_yield_at_k([True, True, True, False]) == pytest.approx(0.75)


def test_error_yield_at_k_rejects_empty_batch() -> None:
    with pytest.raises(InvalidMetricInputError):
        error_yield_at_k([])


# ---------------------------------------------------------------------------
# compare_metric
# ---------------------------------------------------------------------------


def test_compare_metric_computes_mean_sd_and_relative_improvement() -> None:
    snapshot = compare_metric(
        metric="error_yield_at_k",
        hybrid_value=0.6,
        random_values=[0.2, 0.3, 0.4],
        threshold=MetricThreshold(minimum_relative_improvement=0.5),
    )
    assert snapshot.metric == "error_yield_at_k"
    assert snapshot.hybrid_value == 0.6
    assert snapshot.random_mean == pytest.approx(0.3)
    assert snapshot.relative_improvement == pytest.approx(1.0)  # (0.6-0.3)/0.3
    assert snapshot.threshold_met is True


def test_compare_metric_without_threshold_leaves_threshold_met_none() -> None:
    snapshot = compare_metric(metric="scene_coverage", hybrid_value=0.6, random_values=[0.3])
    assert snapshot.threshold_met is None


def test_compare_metric_handles_missing_hybrid_value() -> None:
    snapshot = compare_metric(metric="median_uncertainty", hybrid_value=None, random_values=[0.3, 0.5])
    assert snapshot.relative_improvement is None
    assert snapshot.random_mean == pytest.approx(0.4)


def test_compare_metric_handles_empty_random_values() -> None:
    snapshot = compare_metric(metric="scene_coverage", hybrid_value=0.6, random_values=[])
    assert snapshot.random_mean is None
    assert snapshot.random_sd is None
    assert snapshot.relative_improvement is None


def test_compare_metric_rejects_empty_metric_name() -> None:
    with pytest.raises(InvalidMetricInputError):
        compare_metric(metric="", hybrid_value=0.5, random_values=[0.1])


# ---------------------------------------------------------------------------
# auroc_error_vs_uncertainty / auprc_error_vs_uncertainty  (Detection)
# ---------------------------------------------------------------------------


def test_auroc_is_one_when_uncertainty_perfectly_separates_errors() -> None:
    is_error = [True, True, False, False]
    uncertainty = [0.9, 0.8, 0.2, 0.1]
    assert auroc_error_vs_uncertainty(is_error, uncertainty) == pytest.approx(1.0)


def test_auroc_is_zero_when_uncertainty_is_inverted() -> None:
    is_error = [True, True, False, False]
    uncertainty = [0.1, 0.2, 0.8, 0.9]
    assert auroc_error_vs_uncertainty(is_error, uncertainty) == pytest.approx(0.0)


def test_auroc_is_half_for_uninformative_uncertainty() -> None:
    is_error = [True, False, True, False]
    uncertainty = [0.5, 0.5, 0.5, 0.5]
    assert auroc_error_vs_uncertainty(is_error, uncertainty) == pytest.approx(0.5)


def test_auroc_rejects_all_error_or_all_non_error() -> None:
    with pytest.raises(InvalidMetricInputError):
        auroc_error_vs_uncertainty([True, True], [0.9, 0.1])


def test_auprc_is_one_for_perfect_separation() -> None:
    is_error = [True, True, False, False]
    uncertainty = [0.9, 0.8, 0.2, 0.1]
    assert auprc_error_vs_uncertainty(is_error, uncertainty) == pytest.approx(1.0)


def test_auprc_rejects_no_error_samples() -> None:
    with pytest.raises(InvalidMetricInputError):
        auprc_error_vs_uncertainty([False, False], [0.9, 0.1])


# ---------------------------------------------------------------------------
# spearman_error_vs_uncertainty  (Depth)
# ---------------------------------------------------------------------------


def test_spearman_is_one_for_monotonic_agreement() -> None:
    assert spearman_error_vs_uncertainty([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)


def test_spearman_is_minus_one_for_monotonic_disagreement() -> None:
    assert spearman_error_vs_uncertainty([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)


def test_spearman_rejects_mismatched_lengths() -> None:
    with pytest.raises(InvalidMetricInputError):
        spearman_error_vs_uncertainty([1, 2, 3], [1, 2])


def test_spearman_rejects_fewer_than_two_samples() -> None:
    with pytest.raises(InvalidMetricInputError):
        spearman_error_vs_uncertainty([1], [1])


# ---------------------------------------------------------------------------
# expected_calibration_error / brier_score / negative_log_likelihood
# (Segmentation)
# ---------------------------------------------------------------------------


def test_ece_is_zero_for_perfectly_calibrated_bins() -> None:
    # Every sample at confidence 1.0 is correct -> zero calibration gap.
    confidence = [1.0, 1.0, 1.0, 1.0]
    is_correct = [True, True, True, True]
    assert expected_calibration_error(confidence, is_correct, n_bins=5) == pytest.approx(0.0)


def test_ece_rejects_confidence_out_of_range() -> None:
    with pytest.raises(InvalidMetricInputError):
        expected_calibration_error([1.5], [True])


def test_brier_score_is_zero_for_perfect_predictions() -> None:
    assert brier_score([1.0, 0.0], [True, False]) == pytest.approx(0.0)


def test_brier_score_penalizes_confident_wrong_predictions() -> None:
    assert brier_score([0.99], [False]) == pytest.approx(0.99**2)


def test_negative_log_likelihood_is_near_zero_for_confident_correct_predictions() -> None:
    assert negative_log_likelihood([0.999999], [True]) == pytest.approx(0.0, abs=1e-4)


def test_negative_log_likelihood_rejects_empty_input() -> None:
    with pytest.raises(InvalidMetricInputError):
        negative_log_likelihood([], [])


# ---------------------------------------------------------------------------
# risk_coverage_curve / area_under_risk_coverage_curve  (Detection)
# ---------------------------------------------------------------------------


def test_risk_coverage_curve_is_monotone_length_matches_pool() -> None:
    is_error = [True, True, False, False]
    uncertainty = [0.9, 0.8, 0.2, 0.1]
    curve = risk_coverage_curve(is_error, uncertainty)
    assert len(curve) == 4
    assert curve[-1][0] == pytest.approx(1.0)  # full coverage at the end


def test_aurc_is_lower_when_uncertainty_ranks_errors_first() -> None:
    is_error = [True, True, False, False]
    good_uncertainty = [0.9, 0.8, 0.2, 0.1]
    bad_uncertainty = [0.1, 0.2, 0.8, 0.9]
    good_aurc = area_under_risk_coverage_curve(is_error, good_uncertainty)
    bad_aurc = area_under_risk_coverage_curve(is_error, bad_uncertainty)
    assert good_aurc < bad_aurc


# ---------------------------------------------------------------------------
# sparsification_curve / area_under_sparsification_error  (Segmentation/Depth)
# ---------------------------------------------------------------------------


def test_ause_is_zero_when_uncertainty_matches_error_ranking_exactly() -> None:
    error_magnitude = [0.9, 0.8, 0.2, 0.1]
    uncertainty = [0.9, 0.8, 0.2, 0.1]
    assert area_under_sparsification_error(error_magnitude, uncertainty) == pytest.approx(0.0)


def test_ause_is_positive_when_uncertainty_disagrees_with_error_ranking() -> None:
    error_magnitude = [0.9, 0.8, 0.2, 0.1]
    bad_uncertainty = [0.1, 0.2, 0.8, 0.9]
    assert area_under_sparsification_error(error_magnitude, bad_uncertainty) > 0.0


def test_sparsification_curve_starts_at_full_pool_mean_error() -> None:
    error_magnitude = [1.0, 3.0]
    uncertainty = [0.1, 0.2]
    curve = sparsification_curve(error_magnitude, uncertainty)
    assert curve[0] == (0.0, pytest.approx(2.0))  # mean of [1.0, 3.0]


def test_multiclass_segmentation_metrics_use_valid_pixels_and_class_axis() -> None:
    probabilities = ((0.9, 0.1), (0.2, 0.8), (0.6, 0.4))
    ground_truth = (0, 1, 1)
    valid_mask = (True, True, False)

    assert multiclass_expected_calibration_error(probabilities, ground_truth, valid_mask) == pytest.approx(0.15)
    assert multiclass_negative_log_likelihood(probabilities, ground_truth, valid_mask) == pytest.approx(
        (-math.log(0.9) - math.log(0.8)) / 2
    )
    assert multiclass_brier_score(probabilities, ground_truth, valid_mask) == pytest.approx(
        ((0.9 - 1) ** 2 + (0.1 - 0) ** 2 + (0.2 - 0) ** 2 + (0.8 - 1) ** 2) / 2
    )


def test_multiclass_segmentation_metrics_reject_non_normalized_probabilities() -> None:
    with pytest.raises(InvalidMetricInputError, match="sum to one"):
        multiclass_negative_log_likelihood(((0.7, 0.7),), (0,))
