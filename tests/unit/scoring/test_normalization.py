"""Unit tests for deterministic fixed-range score normalization."""

from dataclasses import FrozenInstanceError

import pytest

from fleet_miner.scoring.normalization import (
    FixedRangeNormalizer,
    FrozenPercentileNormalizer,
    FrozenECDFNormalizer,
    NormalizationError,
)


@pytest.fixture
def normalizer() -> FixedRangeNormalizer:
    return FixedRangeNormalizer(minimum=0.0, maximum=2.0, method="fixed_range_test")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(0.0, 0.0), (1.0, 0.5), (2.0, 1.0)],
)
def test_fixed_range_normalization_retains_raw_and_respects_boundaries(
    normalizer: FixedRangeNormalizer,
    raw: float,
    expected: float,
) -> None:
    result = normalizer.normalize(raw)

    assert result.raw == raw
    assert result.normalized == expected
    assert result.method == "fixed_range_test"


def test_normalization_is_deterministic_and_output_is_immutable(
    normalizer: FixedRangeNormalizer,
) -> None:
    first = normalizer.normalize(0.75)
    second = normalizer.normalize(0.75)

    assert first == second
    with pytest.raises(FrozenInstanceError):
        first.normalized = 0.0  # type: ignore[misc]


@pytest.mark.parametrize("raw", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_raw_score_is_rejected(
    normalizer: FixedRangeNormalizer,
    raw: float,
) -> None:
    with pytest.raises(NormalizationError, match="raw must be finite"):
        normalizer.normalize(raw)


@pytest.mark.parametrize("raw", [-0.01, 2.01])
def test_out_of_range_score_is_rejected_without_clamping(
    normalizer: FixedRangeNormalizer,
    raw: float,
) -> None:
    with pytest.raises(NormalizationError, match="configured normalization range"):
        normalizer.normalize(raw)


@pytest.mark.parametrize(
    ("minimum", "maximum", "message"),
    [
        (1.0, 1.0, "maximum must be greater"),
        (2.0, 1.0, "maximum must be greater"),
        (float("nan"), 1.0, "minimum must be finite"),
        (0.0, float("inf"), "maximum must be finite"),
    ],
)
def test_invalid_fixed_range_is_rejected(
    minimum: float,
    maximum: float,
    message: str,
) -> None:
    with pytest.raises(NormalizationError, match=message):
        FixedRangeNormalizer(minimum=minimum, maximum=maximum, method="fixed")


@pytest.mark.parametrize("value", [True, "1.0", None])
def test_non_numeric_raw_score_is_rejected(
    normalizer: FixedRangeNormalizer,
    value: object,
) -> None:
    with pytest.raises(NormalizationError, match="raw must be numeric"):
        normalizer.normalize(value)  # type: ignore[arg-type]


def test_normalization_method_must_be_non_empty() -> None:
    with pytest.raises(NormalizationError, match="method must be a non-empty string"):
        FixedRangeNormalizer(minimum=0.0, maximum=1.0, method=" ")


def test_frozen_ecdf_uses_right_continuous_empirical_rank() -> None:
    normalizer = FrozenECDFNormalizer(
        calibration_id="cal-a",
        sorted_reference_scores=(1.0, 2.0, 2.0, 4.0),
        method="frozen_ecdf",
    )

    assert normalizer.normalize(0.0).normalized == 0.0
    assert normalizer.normalize(2.0).normalized == 0.75
    assert normalizer.normalize(5.0).normalized == 1.0
    assert normalizer.normalize(2.0).raw == 2.0


def test_frozen_ecdf_is_immutable_and_deterministic() -> None:
    normalizer = FrozenECDFNormalizer(
        calibration_id="cal-a",
        sorted_reference_scores=(0.1, 0.2, 0.3),
        method="frozen_ecdf",
    )

    assert normalizer.normalize(0.2) == normalizer.normalize(0.2)
    with pytest.raises(FrozenInstanceError):
        normalizer.calibration_id = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("scores", "message"),
    [
        ((), "non-empty tuple"),
        ((2.0, 1.0), "must be sorted"),
        ((0.0, float("nan")), "must be finite"),
    ],
)
def test_frozen_ecdf_rejects_invalid_calibration(
    scores: tuple[float, ...],
    message: str,
) -> None:
    with pytest.raises(NormalizationError, match=message):
        FrozenECDFNormalizer(
            calibration_id="cal-a",
            sorted_reference_scores=scores,
            method="frozen_ecdf",
        )


def test_frozen_ecdf_requires_identity_and_finite_raw() -> None:
    with pytest.raises(NormalizationError, match="calibration_id"):
        FrozenECDFNormalizer(
            calibration_id=" ",
            sorted_reference_scores=(1.0,),
            method="frozen_ecdf",
        )
    normalizer = FrozenECDFNormalizer(
        calibration_id="cal-a",
        sorted_reference_scores=(1.0,),
        method="frozen_ecdf",
    )
    with pytest.raises(NormalizationError, match="raw must be finite"):
        normalizer.normalize(float("inf"))


def test_frozen_percentile_rejects_degenerate_calibration_range() -> None:
    with pytest.raises(NormalizationError, match="greater than"):
        FrozenPercentileNormalizer(
            calibration_id="cal-a", config_version="v1", reference_type="current_pool",
            encoder_name="OpenCLIP-ViT-B-32", encoder_version="v1", encoder_config_hash="hash",
            q_low_value=0.2, q_high_value=0.2,
        )
