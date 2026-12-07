"""Offline evaluation metrics.

Responsibility: compute duplicate rate, scene/cluster coverage, median
uncertainty, and—where timing is supplied—runtime metrics from outputs/artifacts.

Inputs / outputs: completed selection/evaluation data in; traceable metric
values and definitions out. This metric set excludes approval rate, reviewer time,
and retraining mAP gain.

Allowed dependencies: domain contracts and numeric utilities. Forbidden:
rerunning models, UI transports, direct SQL, and production run-state mutation.

Keep metric versions explicit.

Every metric here takes plain, already-computed values (frame ids, scene ids,
embedding vectors, scalar scores, elapsed seconds) — never a model, an
adapter, or a live run. That keeps this module safely reusable by both the
Hybrid batch and every :mod:`evaluation.baselines` random draw.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from fleet_miner.application.ports import StrategyMetricSnapshot
from fleet_miner.domain.errors import FleetMinerError

METRIC_DEFINITION_VERSION = "mvp-metrics/1.0"
DETECTION_LAECE_DEFINITION_VERSION = "detection-laece/v1"


@dataclass(frozen=True, slots=True)
class ValuableDefinition:
    """Product-supplied meaning of a valuable frame; never inferred here."""

    definition_id: str
    version: str

    def __post_init__(self) -> None:
        if not self.definition_id.strip() or not self.version.strip():
            raise InvalidMetricInputError("valuable definition id/version must be non-empty")


class MetricError(FleetMinerError):
    """Base error for offline evaluation metric computation."""


class InvalidMetricInputError(MetricError):
    """Raised when a metric function receives malformed input."""


# ---------------------------------------------------------------------------
# Batch-quality metrics (post full selection pipeline)
# ---------------------------------------------------------------------------


def duplicate_rate(
    selected_vectors: Mapping[str, Sequence[float]],
    *,
    cosine_threshold: float,
) -> float:
    """Fraction of selected frames that have >=1 near-duplicate neighbor.

    ``selected_vectors`` maps frame_id -> already-computed embedding vector
    for every frame in the final batch (Hybrid or a random draw). A pair
    counts as a duplicate when cosine similarity >= ``cosine_threshold``,
    mirroring the dossier's dedup definition without importing the dedup
    engine itself.
    """
    if not 0.0 <= cosine_threshold <= 1.0:
        raise InvalidMetricInputError("cosine_threshold must be between 0 and 1")
    frame_ids = list(selected_vectors)
    if not frame_ids:
        return 0.0
    flagged: set[str] = set()
    for i in range(len(frame_ids)):
        vector_i = selected_vectors[frame_ids[i]]
        for j in range(i + 1, len(frame_ids)):
            vector_j = selected_vectors[frame_ids[j]]
            if _cosine_similarity(vector_i, vector_j) >= cosine_threshold:
                flagged.add(frame_ids[i])
                flagged.add(frame_ids[j])
    return len(flagged) / len(frame_ids)


def scene_coverage(
    selected_scene_ids: Sequence[str],
    pool_scene_ids: Sequence[str],
) -> float:
    """Unique scenes represented in the batch, over unique scenes in the pool."""
    return _coverage_ratio(selected_scene_ids, pool_scene_ids)


def cluster_coverage(
    selected_cluster_ids: Sequence[str],
    pool_cluster_ids: Sequence[str],
) -> float:
    """Unique diversity clusters represented in the batch, over clusters in the pool."""
    return _coverage_ratio(selected_cluster_ids, pool_cluster_ids)


def median_uncertainty(selected_uncertainty_scores: Sequence[float]) -> float | None:
    """Median of the frame-level normalized uncertainty scores in the batch.

    Returns ``None`` when no score is available (e.g. an all no-detection
    batch) rather than raising, so a caller can render "n/a" instead of 0.
    """
    scores = [score for score in selected_uncertainty_scores if score is not None]
    if not scores:
        return None
    for score in scores:
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise InvalidMetricInputError("uncertainty scores must be finite and in [0, 1]")
    return statistics.median(scores)


def runtime_per_1k_frames(total_seconds: float, frame_count: int) -> float:
    """Normalize elapsed wall-clock time to seconds per 1000 processed frames."""
    if not math.isfinite(total_seconds) or total_seconds < 0:
        raise InvalidMetricInputError("total_seconds must be finite and non-negative")
    if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count <= 0:
        raise InvalidMetricInputError("frame_count must be a positive integer")
    return total_seconds / frame_count * 1000.0


# ---------------------------------------------------------------------------
# Pure Model Risk (UQ) quality metrics — before dedup/diversity, task-specific
#
# Dossier section 11 splits evaluation into two experiments that must stay
# separate: (1) pure uncertainty quality on a labelled calibration set, and
# (2) final product batch quality after the full selection pipeline. This
# block is (1). The metric definitions specify which metric per
# task:
#   Detection:     AUROC/AUPRC(error, U), LaECE, risk-coverage (AURC)
#   Segmentation:  AUSE, ECE/NLL/Brier, OOD/error AUROC
#   Depth:         AUSE/sparsification, Spearman(error, U)
# Every function below takes plain per-frame/per-object arrays (already
# computed U scores + a labelled error indicator) — never a model — so the
# same implementation serves Detection/Segmentation/Depth and both the
# Hybrid batch and every baseline in :mod:`evaluation.baselines`.
# ---------------------------------------------------------------------------


def auroc_error_vs_uncertainty(is_error: Sequence[bool], uncertainty: Sequence[float]) -> float:
    """AUROC of using ``uncertainty`` (U) to rank labelled errors above non-errors.

    Used for Detection's ``AUROC(error, U)`` and Segmentation's OOD/error
    AUROC. Implemented as the Mann-Whitney U statistic over mid-ranks (no
    scipy/sklearn dependency, consistent with the rest of this module), which
    is exactly equal to the area under the ROC curve and handles tied scores
    correctly.
    """
    labels, scores = _paired_error_uncertainty(is_error, uncertainty)
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise InvalidMetricInputError("auroc requires at least one error and one non-error sample")
    ranks = _average_ranks(scores)
    rank_sum_pos = sum(rank for label, rank in zip(labels, ranks, strict=True) if label)
    u_statistic = rank_sum_pos - n_pos * (n_pos + 1) / 2
    return u_statistic / (n_pos * n_neg)


def auprc_error_vs_uncertainty(is_error: Sequence[bool], uncertainty: Sequence[float]) -> float:
    """Area under the precision-recall curve of ranking errors by ``uncertainty``.

    Used for Detection's ``AUPRC(error, U)``. Thresholds sweep every distinct
    uncertainty value from high to low; precision/recall are computed at each
    threshold and integrated with the trapezoid rule.
    """
    labels, scores = _paired_error_uncertainty(is_error, uncertainty)
    n_pos = sum(labels)
    if n_pos == 0:
        raise InvalidMetricInputError("auprc requires at least one labelled error sample")

    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    true_positives = 0
    false_positives = 0
    points: list[tuple[float, float]] = [(0.0, 1.0)]  # (recall, precision) — start at recall 0
    for i in order:
        if labels[i]:
            true_positives += 1
        else:
            false_positives += 1
        precision = true_positives / (true_positives + false_positives)
        recall = true_positives / n_pos
        points.append((recall, precision))

    points.sort(key=lambda point: point[0])
    area = 0.0
    for (recall_a, precision_a), (recall_b, precision_b) in zip(points, points[1:], strict=False):
        area += (recall_b - recall_a) * (precision_a + precision_b) / 2.0
    return area


def spearman_error_vs_uncertainty(error_magnitude: Sequence[float], uncertainty: Sequence[float]) -> float:
    """Spearman rank correlation between a continuous error and ``uncertainty``.

    Used for Depth's ``Spearman(error, U)`` (dossier section 11), where error
    is a continuous quantity (e.g. AbsRel per frame/pixel-bin) rather than a
    binary error flag, so :func:`auroc_error_vs_uncertainty` does not apply.
    Returns a value in ``[-1, 1]``; ``NaN`` inputs are rejected up front.
    """
    if len(error_magnitude) != len(uncertainty):
        raise InvalidMetricInputError("error_magnitude and uncertainty must have equal length")
    if len(error_magnitude) < 2:
        raise InvalidMetricInputError("spearman correlation requires at least 2 samples")
    for value in (*error_magnitude, *uncertainty):
        if not math.isfinite(value):
            raise InvalidMetricInputError("error_magnitude and uncertainty must be finite")

    error_ranks = _average_ranks(error_magnitude)
    uncertainty_ranks = _average_ranks(uncertainty)
    return _pearson_correlation(error_ranks, uncertainty_ranks)


def expected_calibration_error(
    confidence: Sequence[float],
    is_correct: Sequence[bool],
    *,
    n_bins: int = 10,
) -> float:
    """Generic binary Expected Calibration Error (ECE).

    Used for generic binary calibration only. Detection's localization-aware
    LaECE remains a separate design-gated metric; this helper does not define it.
    """
    if len(confidence) != len(is_correct):
        raise InvalidMetricInputError("confidence and is_correct must have equal length")
    if not confidence:
        raise InvalidMetricInputError("confidence must not be empty")
    if n_bins <= 0:
        raise InvalidMetricInputError("n_bins must be positive")
    for value in confidence:
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise InvalidMetricInputError("confidence values must be finite and in [0, 1]")

    bins: list[list[tuple[float, bool]]] = [[] for _ in range(n_bins)]
    for conf, correct in zip(confidence, is_correct, strict=True):
        bin_index = min(int(conf * n_bins), n_bins - 1)
        bins[bin_index].append((conf, correct))

    total = len(confidence)
    ece = 0.0
    for bin_items in bins:
        if not bin_items:
            continue
        bin_confidence = statistics.fmean(conf for conf, _ in bin_items)
        bin_accuracy = sum(1 for _, correct in bin_items if correct) / len(bin_items)
        ece += (len(bin_items) / total) * abs(bin_accuracy - bin_confidence)
    return ece


def detection_laece(
    confidence: Sequence[float],
    matched_iou: Sequence[float],
    is_true_positive: Sequence[bool],
    *,
    class_ids: Sequence[int] | None = None,
    n_bins: int = 10,
) -> float:
    """Localization-aware ECE over already-matched detection outcomes.

    Matching is deliberately outside this metric. True positives use their
    matched IoU as target quality; false positives use zero. When class IDs
    are supplied, return the deterministic macro average over populated
    classes.
    """
    if not (len(confidence) == len(matched_iou) == len(is_true_positive)) or not confidence:
        raise InvalidMetricInputError("detection LaECE inputs must be non-empty and aligned")
    if class_ids is not None and len(class_ids) != len(confidence):
        raise InvalidMetricInputError("class_ids must align with detection inputs")
    if n_bins <= 0:
        raise InvalidMetricInputError("n_bins must be positive")
    rows: list[tuple[float, float, int | None]] = []
    for index, (conf, iou, tp) in enumerate(zip(confidence, matched_iou, is_true_positive, strict=True)):
        if not math.isfinite(conf) or not 0.0 <= conf <= 1.0:
            raise InvalidMetricInputError("confidence values must be finite and in [0, 1]")
        if not math.isfinite(iou) or not 0.0 <= iou <= 1.0:
            raise InvalidMetricInputError("matched_iou values must be finite and in [0, 1]")
        rows.append((float(conf), float(iou) if tp else 0.0, class_ids[index] if class_ids is not None else None))

    def score(items: Sequence[tuple[float, float, int | None]]) -> float:
        bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
        for conf, target, _ in items:
            bins[min(int(conf * n_bins), n_bins - 1)].append((conf, target))
        return sum(
            len(bucket) / len(items) * abs(statistics.fmean(conf for conf, _ in bucket) - statistics.fmean(target for _, target in bucket))
            for bucket in bins if bucket
        )

    if class_ids is None:
        return score(rows)
    values = [score([row for row in rows if row[2] == class_id]) for class_id in sorted(set(class_ids))]
    return statistics.fmean(values)


localization_aware_expected_calibration_error = detection_laece


def multiclass_expected_calibration_error(
    probabilities: Sequence[Sequence[float]],
    ground_truth: Sequence[int],
    valid_mask: Sequence[bool] | None = None,
    *,
    n_bins: int = 10,
) -> float:
    """Task-aware ECE for class-probability rows with an explicit mask.

    The existing ``expected_calibration_error`` remains a binary primitive.
    This function derives confidence/correctness from multiclass SegFormer
    probabilities and excludes ignored pixels before binning.
    """

    rows, labels = _validated_multiclass_inputs(probabilities, ground_truth, valid_mask)
    confidence: list[float] = []
    correct: list[bool] = []
    for row, label in zip(rows, labels, strict=True):
        predicted = max(range(len(row)), key=row.__getitem__)
        confidence.append(row[predicted])
        correct.append(predicted == label)
    return expected_calibration_error(confidence, correct, n_bins=n_bins)


def multiclass_negative_log_likelihood(
    probabilities: Sequence[Sequence[float]],
    ground_truth: Sequence[int],
    valid_mask: Sequence[bool] | None = None,
    *,
    eps: float = 1e-12,
) -> float:
    """Mean multiclass NLL over valid pixels only."""

    rows, labels = _validated_multiclass_inputs(probabilities, ground_truth, valid_mask)
    return statistics.fmean(-math.log(max(row[label], eps)) for row, label in zip(rows, labels, strict=True))


def multiclass_brier_score(
    probabilities: Sequence[Sequence[float]],
    ground_truth: Sequence[int],
    valid_mask: Sequence[bool] | None = None,
) -> float:
    """Mean multiclass Brier score over valid pixels only."""

    rows, labels = _validated_multiclass_inputs(probabilities, ground_truth, valid_mask)
    return statistics.fmean(
        sum((probability - (1.0 if class_id == label else 0.0)) ** 2 for class_id, probability in enumerate(row))
        for row, label in zip(rows, labels, strict=True)
    )


def _validated_multiclass_inputs(
    probabilities: Sequence[Sequence[float]],
    ground_truth: Sequence[int],
    valid_mask: Sequence[bool] | None,
) -> tuple[tuple[tuple[float, ...], ...], tuple[int, ...]]:
    if not probabilities or len(probabilities) != len(ground_truth):
        raise InvalidMetricInputError("multiclass probabilities and ground_truth must be non-empty and aligned")
    if valid_mask is not None and len(valid_mask) != len(probabilities):
        raise InvalidMetricInputError("valid_mask must align with multiclass probabilities")
    rows: list[tuple[float, ...]] = []
    labels: list[int] = []
    class_count: int | None = None
    for index, (raw_row, raw_label) in enumerate(zip(probabilities, ground_truth, strict=True)):
        if valid_mask is not None and not valid_mask[index]:
            continue
        if not raw_row or isinstance(raw_label, bool) or not isinstance(raw_label, int):
            raise InvalidMetricInputError("multiclass rows and labels must be non-empty and typed")
        row = tuple(float(value) for value in raw_row)
        if class_count is None:
            class_count = len(row)
        if len(row) != class_count or raw_label < 0 or raw_label >= len(row):
            raise InvalidMetricInputError("multiclass class dimensions or labels are invalid")
        if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in row):
            raise InvalidMetricInputError("multiclass probabilities must be finite and in [0, 1]")
        if not math.isclose(sum(row), 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise InvalidMetricInputError("multiclass probabilities must sum to one")
        rows.append(row)
        labels.append(raw_label)
    if not rows:
        raise InvalidMetricInputError("valid_mask removed every multiclass pixel")
    return tuple(rows), tuple(labels)


def brier_score(probability: Sequence[float], outcome: Sequence[bool]) -> float:
    """Mean squared error between a predicted probability and a binary outcome.

    Used for Segmentation's ``Brier`` score (lower is better calibrated).
    """
    if len(probability) != len(outcome):
        raise InvalidMetricInputError("probability and outcome must have equal length")
    if not probability:
        raise InvalidMetricInputError("probability must not be empty")
    for value in probability:
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise InvalidMetricInputError("probability values must be finite and in [0, 1]")
    return statistics.fmean(
        (prob - (1.0 if outcome_value else 0.0)) ** 2 for prob, outcome_value in zip(probability, outcome, strict=True)
    )


def negative_log_likelihood(probability: Sequence[float], outcome: Sequence[bool], *, eps: float = 1e-12) -> float:
    """Mean binary negative log-likelihood (NLL) of ``outcome`` under ``probability``.

    Used for Segmentation's ``NLL``. ``eps`` clamps probabilities away from
    0/1 so a single confident-and-wrong sample does not produce ``inf``.
    """
    if len(probability) != len(outcome):
        raise InvalidMetricInputError("probability and outcome must have equal length")
    if not probability:
        raise InvalidMetricInputError("probability must not be empty")
    for value in probability:
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise InvalidMetricInputError("probability values must be finite and in [0, 1]")
    total = 0.0
    for prob, outcome_value in zip(probability, outcome, strict=True):
        clamped = min(max(prob, eps), 1.0 - eps)
        total += -math.log(clamped) if outcome_value else -math.log(1.0 - clamped)
    return total / len(probability)


def risk_coverage_curve(
    is_error: Sequence[bool],
    uncertainty: Sequence[float],
) -> tuple[tuple[float, float], ...]:
    """Risk vs. coverage using the standard selective-prediction convention.

    Frames are accepted lowest-``uncertainty``-first (most confident first);
    coverage is the fraction of the pool accepted so far, and risk is the
    error rate *within the accepted set*. A model whose ``uncertainty`` truly
    tracks error should show low risk at low coverage (the confident frames
    it accepts first are rarely errors) and risk rising toward the overall
    error rate as coverage reaches 1.0 — the opposite of an "uncertain first"
    review queue. Feeds :func:`area_under_risk_coverage_curve` for
    Detection's ``risk-coverage`` metric, and
    :func:`evaluation.visualization.plot_risk_coverage_curve` for the chart
    the team lead asked for.
    """
    labels, scores = _paired_error_uncertainty(is_error, uncertainty)
    order = sorted(range(len(scores)), key=lambda i: scores[i])  # ascending: most confident first
    n = len(order)
    points: list[tuple[float, float]] = []
    errors_so_far = 0
    for considered, i in enumerate(order, start=1):
        errors_so_far += 1 if labels[i] else 0
        points.append((considered / n, errors_so_far / considered))
    return tuple(points)


def area_under_risk_coverage_curve(is_error: Sequence[bool], uncertainty: Sequence[float]) -> float:
    """AURC: area under :func:`risk_coverage_curve` (lower is better)."""
    points = risk_coverage_curve(is_error, uncertainty)
    area = 0.0
    previous_coverage = 0.0
    previous_risk = points[0][1]
    for coverage, risk in points:
        area += (coverage - previous_coverage) * (risk + previous_risk) / 2.0
        previous_coverage, previous_risk = coverage, risk
    return area


def sparsification_curve(
    error_magnitude: Sequence[float],
    uncertainty: Sequence[float],
) -> tuple[tuple[float, float], ...]:
    """Mean remaining error as the highest-``uncertainty`` fraction is removed.

    Used for Segmentation/Depth's ``AUSE``/``sparsification``. Point 0 keeps
    the whole pool (fraction removed = 0); the last point keeps only the
    single lowest-uncertainty item.
    """
    if len(error_magnitude) != len(uncertainty):
        raise InvalidMetricInputError("error_magnitude and uncertainty must have equal length")
    if not error_magnitude:
        raise InvalidMetricInputError("error_magnitude must not be empty")
    for value in (*error_magnitude, *uncertainty):
        if not math.isfinite(value):
            raise InvalidMetricInputError("error_magnitude and uncertainty must be finite")

    n = len(error_magnitude)
    # Ascending uncertainty so the *last* removed items are the most uncertain.
    order = sorted(range(n), key=lambda i: uncertainty[i])
    points: list[tuple[float, float]] = []
    for removed in range(n):
        remaining = order[: n - removed]
        mean_error = statistics.fmean(error_magnitude[i] for i in remaining) if remaining else 0.0
        points.append((removed / n, mean_error))
    return tuple(points)


def area_under_sparsification_error(error_magnitude: Sequence[float], uncertainty: Sequence[float]) -> float:
    """AUSE: area between the ``uncertainty``-driven and oracle sparsification curves.

    The oracle curve removes items by true ``error_magnitude`` (best possible
    ordering); AUSE is the trapezoid-integrated gap between the model's
    uncertainty-driven curve and that oracle. ``0`` means U ranks frames
    exactly like the true error would; larger is worse.
    """
    n = len(error_magnitude)
    model_curve = sparsification_curve(error_magnitude, uncertainty)
    # Oracle: use the true error magnitude itself as the "uncertainty" so the
    # curve removes the worst-error items first, i.e. the best-case curve.
    oracle_curve = sparsification_curve(error_magnitude, error_magnitude)
    area = 0.0
    previous_fraction = 0.0
    previous_gap = model_curve[0][1] - oracle_curve[0][1]
    for (fraction, model_value), (_, oracle_value) in zip(model_curve, oracle_curve, strict=True):
        gap = model_value - oracle_value
        area += (fraction - previous_fraction) * (gap + previous_gap) / 2.0
        previous_fraction, previous_gap = fraction, gap
    return area / n if n else 0.0


# ---------------------------------------------------------------------------
# Selection-quality metrics (pure signal ranking, before dedup/diversity)
# ---------------------------------------------------------------------------


def error_yield_at_k(selected_is_error: Sequence[bool]) -> float:
    """Fraction of the Top-K batch that are labelled-error frames (calibration set only)."""
    if not selected_is_error:
        raise InvalidMetricInputError("selected_is_error must not be empty")
    return sum(1 for is_error in selected_is_error if is_error) / len(selected_is_error)


def valuable_yield_at_k(selected_is_valuable: Sequence[bool]) -> float:
    """Fraction of the Top-K batch judged valuable-for-labeling (calibration set only)."""
    if not selected_is_valuable:
        raise InvalidMetricInputError("selected_is_valuable must not be empty")
    return sum(1 for is_valuable in selected_is_valuable if is_valuable) / len(selected_is_valuable)


# ---------------------------------------------------------------------------
# Hybrid vs. Random comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MetricThreshold:
    """Minimum relative improvement over the random mean to count as 'met'."""

    minimum_relative_improvement: float


def compare_metric(
    *,
    metric: str,
    hybrid_value: float | None,
    random_values: Sequence[float],
    threshold: MetricThreshold | None = None,
) -> StrategyMetricSnapshot:
    """Build one :class:`StrategyMetricSnapshot` row for the evaluation report.

    ``relative_improvement`` is ``(hybrid_value - random_mean) / random_mean``
    when both sides are available and ``random_mean`` is non-zero; ``None``
    otherwise. ``threshold_met`` is only populated when a threshold and a
    computable relative_improvement are both given — a missing threshold
    means "not evaluated", not "failed".
    """
    if not metric.strip():
        raise InvalidMetricInputError("metric name must not be empty")
    random_mean = statistics.fmean(random_values) if random_values else None
    random_sd = statistics.pstdev(random_values) if len(random_values) > 1 else (0.0 if random_values else None)

    relative_improvement: float | None = None
    if hybrid_value is not None and random_mean not in (None, 0.0):
        relative_improvement = (hybrid_value - random_mean) / random_mean

    threshold_met: bool | None = None
    if threshold is not None and relative_improvement is not None:
        threshold_met = relative_improvement >= threshold.minimum_relative_improvement

    return StrategyMetricSnapshot(
        metric=metric,
        hybrid_value=hybrid_value,
        random_mean=random_mean,
        random_sd=random_sd,
        relative_improvement=relative_improvement,
        threshold_met=threshold_met,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _paired_error_uncertainty(
    is_error: Sequence[bool], uncertainty: Sequence[float]
) -> tuple[list[bool], list[float]]:
    if len(is_error) != len(uncertainty):
        raise InvalidMetricInputError("is_error and uncertainty must have equal length")
    if not is_error:
        raise InvalidMetricInputError("is_error must not be empty")
    for value in uncertainty:
        if not math.isfinite(value):
            raise InvalidMetricInputError("uncertainty values must be finite")
    return list(is_error), list(uncertainty)


def _average_ranks(values: Sequence[float]) -> list[float]:
    """1-indexed ranks (ascending), with tied values receiving the mean rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        average_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = average_rank
        i = j + 1
    return ranks


def _pearson_correlation(x: Sequence[float], y: Sequence[float]) -> float:
    mean_x, mean_y = statistics.fmean(x), statistics.fmean(y)
    numerator = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y, strict=True))
    denominator = math.sqrt(
        sum((xi - mean_x) ** 2 for xi in x) * sum((yi - mean_y) ** 2 for yi in y)
    )
    if denominator == 0.0:
        return 0.0
    return numerator / denominator


def _coverage_ratio(selected_ids: Sequence[str], pool_ids: Sequence[str]) -> float:
    unique_pool = set(pool_ids)
    if not unique_pool:
        raise InvalidMetricInputError("pool_ids must not be empty")
    unique_selected = set(selected_ids) & unique_pool
    return len(unique_selected) / len(unique_pool)


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise InvalidMetricInputError("vectors being compared must have equal dimension")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)
