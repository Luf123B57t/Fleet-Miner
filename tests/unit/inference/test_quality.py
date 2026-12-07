"""Unit tests for deterministic technical image-quality signals."""

import math

import pytest
from PIL import Image

from fleet_miner.domain.enums import QualityStatus
from fleet_miner.domain.models import QualityResult
from fleet_miner.inference.models import ImageReadError, QualityConfig
from fleet_miner.inference.quality import QualityChecker


def test_checker_returns_finite_canonical_result_for_valid_image() -> None:
    image = Image.new("L", (5, 5), 128)
    pixels = image.load()
    pixels[2, 2] = 255
    checker = QualityChecker(QualityConfig(blur_threshold=0, min_brightness=0, max_brightness=1))

    result = checker.check(image)

    assert isinstance(result, QualityResult)
    assert result.status is QualityStatus.PASS
    assert result.reasons == []
    assert 0 <= result.blur_score <= 1
    assert 0 <= result.brightness_score <= 1
    assert math.isfinite(result.blur_score)
    assert math.isfinite(result.brightness_score)


def test_discrete_laplacian_variance_matches_hand_calculation() -> None:
    image = Image.new("L", (4, 3), 0)
    image.putpixel((1, 1), 10)
    checker = QualityChecker(
        QualityConfig(
            blur_threshold=0,
            min_brightness=0,
            max_brightness=1,
            laplacian_scale=1_000,
        )
    )

    result = checker.check(image)

    # Interior Laplacians are -40 and 10, so population variance is 625.
    assert result.blur_score == pytest.approx(625 / (625 + 1_000))


def test_laplacian_metric_is_deterministic_and_detects_spatial_variation() -> None:
    image = Image.new("L", (5, 5), 0)
    image.putpixel((2, 2), 255)
    checker = QualityChecker(QualityConfig(blur_threshold=0, min_brightness=0, max_brightness=1))

    first = checker.check(image)
    second = checker.check(image.copy())

    assert first == second
    assert first.blur_score > 0


def test_drop_reasons_are_deterministic_and_ordered() -> None:
    dark_uniform = Image.new("L", (5, 5), 0)
    checker = QualityChecker(QualityConfig(blur_threshold=0.1, min_brightness=0.2, max_brightness=0.8))

    result = checker.check(dark_uniform)

    assert result.status is QualityStatus.DROP
    assert result.reasons == [
        "blur_score_below_threshold",
        "brightness_below_threshold",
    ]


def test_overexposed_reason_is_reported() -> None:
    checker = QualityChecker(QualityConfig(blur_threshold=0, min_brightness=0.1, max_brightness=0.8))

    result = checker.check(Image.new("L", (5, 5), 255))

    assert result.status is QualityStatus.DROP
    assert result.reasons == ["brightness_above_threshold"]


@pytest.mark.parametrize("invalid", [None, b"", object()])
def test_invalid_image_input_is_rejected(invalid: object) -> None:
    with pytest.raises(ImageReadError, match="Pillow image"):
        QualityChecker().check(invalid)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"blur_threshold": -0.1},
        {"blur_threshold": float("nan")},
        {"min_brightness": 0.8, "max_brightness": 0.2},
        {"laplacian_scale": 0},
        {"max_dimension": 2},
    ],
)
def test_invalid_quality_config_is_rejected(kwargs: dict[str, float | int]) -> None:
    with pytest.raises(ValueError):
        QualityConfig(**kwargs)
