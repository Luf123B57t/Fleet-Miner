"""Deterministic fixed-range normalization for precomputed scoring signals."""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from numbers import Real
from typing import Literal

from fleet_miner.domain.errors import FleetMinerError


class NormalizationError(FleetMinerError):
    """Raised when a score or fixed normalization range is invalid."""


def _finite_number(value: Real, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise NormalizationError(f"{field_name} must be numeric")
    converted = float(value)
    if not math.isfinite(converted):
        raise NormalizationError(f"{field_name} must be finite")
    return converted


@dataclass(frozen=True, slots=True)
class NormalizedScore:
    """A raw score retained alongside its normalized representation."""

    raw: float
    normalized: float
    method: str

    def __post_init__(self) -> None:
        _finite_number(self.raw, "raw")
        normalized = _finite_number(self.normalized, "normalized")
        if not 0 <= normalized <= 1:
            raise NormalizationError("normalized must be between 0 and 1")
        if not isinstance(self.method, str) or not self.method.strip():
            raise NormalizationError("method must be a non-empty string")


@dataclass(frozen=True, slots=True)
class FixedRangeNormalizer:
    """Normalize a finite score from one explicit, immutable numeric range."""

    minimum: float
    maximum: float
    method: str

    def __post_init__(self) -> None:
        minimum = _finite_number(self.minimum, "minimum")
        maximum = _finite_number(self.maximum, "maximum")
        if maximum <= minimum:
            raise NormalizationError("maximum must be greater than minimum")
        if not isinstance(self.method, str) or not self.method.strip():
            raise NormalizationError("method must be a non-empty string")

    def normalize(self, raw: Real) -> NormalizedScore:
        """Return a score in [0, 1] without clamping invalid input."""

        value = _finite_number(raw, "raw")
        if not self.minimum <= value <= self.maximum:
            raise NormalizationError("raw must be within the configured normalization range")
        normalized = (value - self.minimum) / (self.maximum - self.minimum)
        return NormalizedScore(raw=value, normalized=normalized, method=self.method)


@dataclass(frozen=True, slots=True)
class FrozenECDFNormalizer:
    """Normalize against immutable calibration scores without fitting or clipping."""

    calibration_id: str
    sorted_reference_scores: tuple[float, ...]
    method: str

    def __post_init__(self) -> None:
        if not isinstance(self.calibration_id, str) or not self.calibration_id.strip():
            raise NormalizationError("calibration_id must be a non-empty string")
        if type(self.sorted_reference_scores) is not tuple or not self.sorted_reference_scores:
            raise NormalizationError("sorted_reference_scores must be a non-empty tuple")
        converted = tuple(
            _finite_number(value, "sorted_reference_scores")
            for value in self.sorted_reference_scores
        )
        if any(right < left for left, right in zip(converted, converted[1:])):
            raise NormalizationError("sorted_reference_scores must be sorted")
        object.__setattr__(self, "sorted_reference_scores", converted)
        if not isinstance(self.method, str) or not self.method.strip():
            raise NormalizationError("method must be a non-empty string")

    def normalize(self, raw: Real) -> NormalizedScore:
        value = _finite_number(raw, "raw")
        rank = bisect_right(self.sorted_reference_scores, value)
        normalized = rank / len(self.sorted_reference_scores)
        return NormalizedScore(raw=value, normalized=normalized, method=self.method)


@dataclass(frozen=True, slots=True)
class FrozenPercentileNormalizer:
    """Clip scores against a precomputed Q-low/Q-high calibration interval."""

    calibration_id: str
    config_version: str
    reference_type: Literal["known_memory", "current_pool"]
    encoder_name: str
    encoder_version: str
    encoder_config_hash: str
    q_low_value: float
    q_high_value: float
    q_low: float = 0.01
    q_high: float = 0.99

    def __post_init__(self) -> None:
        for name in (
            "calibration_id",
            "config_version",
            "encoder_name",
            "encoder_version",
            "encoder_config_hash",
        ):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise NormalizationError(f"{name} must be a non-empty string")
        if self.reference_type not in {"known_memory", "current_pool"}:
            raise NormalizationError("reference_type must be known_memory or current_pool")
        q_low = _finite_number(self.q_low, "q_low")
        q_high = _finite_number(self.q_high, "q_high")
        if not 0 <= q_low < q_high <= 1:
            raise NormalizationError("percentiles must satisfy 0 <= q_low < q_high <= 1")
        low_value = _finite_number(self.q_low_value, "q_low_value")
        high_value = _finite_number(self.q_high_value, "q_high_value")
        if high_value <= low_value:
            raise NormalizationError("q_high_value must be greater than q_low_value")

    def normalize(self, raw: Real) -> NormalizedScore:
        value = _finite_number(raw, "raw")
        normalized = (value - self.q_low_value) / (self.q_high_value - self.q_low_value)
        return NormalizedScore(
            raw=value,
            normalized=min(1.0, max(0.0, normalized)),
            method=f"frozen_percentile:{self.calibration_id}",
        )
