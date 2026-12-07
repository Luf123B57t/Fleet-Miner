"""Deterministic, dependency-light technical image-quality signals."""

from __future__ import annotations

import math
from statistics import fmean

from PIL import Image, ImageStat

from fleet_miner.domain.enums import QualityStatus
from fleet_miner.domain.models import QualityResult
from fleet_miner.inference.models import ImageReadError, QualityConfig


class QualityChecker:
    """Evaluate blur and brightness using injected technical thresholds."""

    def __init__(self, config: QualityConfig | None = None) -> None:
        self.config = config or QualityConfig()

    def check(self, image: Image.Image) -> QualityResult:
        if not isinstance(image, Image.Image):
            raise ImageReadError("quality input must be a Pillow image")
        if image.width <= 0 or image.height <= 0:
            raise ImageReadError("quality input image must not be empty")
        try:
            grayscale = image.convert("L")
            brightness_score = float(ImageStat.Stat(grayscale).mean[0] / 255.0)
            blur_score = self._normalized_laplacian_variance(grayscale)
        except (OSError, ValueError) as exc:
            raise ImageReadError("unable to read quality input image") from exc
        if not math.isfinite(brightness_score) or not math.isfinite(blur_score):
            raise ImageReadError("quality calculation produced a non-finite value")

        reasons: list[str] = []
        if blur_score < self.config.blur_threshold:
            reasons.append("blur_score_below_threshold")
        if brightness_score < self.config.min_brightness:
            reasons.append("brightness_below_threshold")
        if brightness_score > self.config.max_brightness:
            reasons.append("brightness_above_threshold")
        return QualityResult(
            status=QualityStatus.DROP if reasons else QualityStatus.PASS,
            blur_score=blur_score,
            brightness_score=brightness_score,
            reasons=reasons,
        )

    def _normalized_laplacian_variance(self, grayscale: Image.Image) -> float:
        """Return normalized variance of the signed 4-neighbour Laplacian."""
        width, height = grayscale.size
        if max(width, height) > self.config.max_dimension:
            ratio = self.config.max_dimension / max(width, height)
            size = (max(3, round(width * ratio)), max(3, round(height * ratio)))
            grayscale = grayscale.resize(size, Image.Resampling.BILINEAR)
            width, height = grayscale.size
        if width < 3 or height < 3:
            variance = 0.0
        else:
            pixels = grayscale.load()
            laplacian = [
                float(
                    pixels[x - 1, y]
                    + pixels[x + 1, y]
                    + pixels[x, y - 1]
                    + pixels[x, y + 1]
                    - 4 * pixels[x, y]
                )
                for y in range(1, height - 1)
                for x in range(1, width - 1)
            ]
            mean = fmean(laplacian)
            variance = fmean((value - mean) ** 2 for value in laplacian)
        return variance / (variance + self.config.laplacian_scale)
