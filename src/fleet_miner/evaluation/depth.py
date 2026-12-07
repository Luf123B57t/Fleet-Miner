"""Validation-only adapter for depth evaluation inputs.

The adapter deliberately does not choose a depth error formula.  It only
validates and aligns prediction, ground truth and uncertainty on valid pixels;
the approved ``error_definition`` remains an explicit product contract.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any


class DepthEvaluationInputError(ValueError):
    """Raised when depth evaluation arrays cannot be aligned safely."""


@dataclass(frozen=True, slots=True)
class DepthEvaluationAdapter:
    prediction: Sequence[float]
    ground_truth: Sequence[float]
    uncertainty: Sequence[float]
    valid_mask: Sequence[bool]
    error_definition: Any = None
    error_definition_id: str | None = None
    error_definition_version: str | None = None

    def __post_init__(self) -> None:
        lengths = {
            len(self.prediction),
            len(self.ground_truth),
            len(self.uncertainty),
            len(self.valid_mask),
        }
        if len(lengths) != 1 or not lengths or next(iter(lengths)) == 0:
            raise DepthEvaluationInputError("depth arrays and valid_mask must be non-empty and aligned")

        for name, values in (
            ("prediction", self.prediction),
            ("ground_truth", self.ground_truth),
            ("uncertainty", self.uncertainty),
        ):
            for value in values:
                if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
                    raise DepthEvaluationInputError(f"{name} values must be finite numbers")
        if any(type(value) is not bool for value in self.valid_mask):
            raise DepthEvaluationInputError("valid_mask values must be strict booleans")
        if not any(self.valid_mask):
            raise DepthEvaluationInputError("valid_mask must contain at least one valid value")
        if (self.error_definition_id is None) != (self.error_definition_version is None):
            raise DepthEvaluationInputError("error_definition_id and version must be supplied together")
        if self.error_definition_id is not None and not self.error_definition_id.strip():
            raise DepthEvaluationInputError("error_definition_id must not be blank")
        if self.error_definition_version is not None and not self.error_definition_version.strip():
            raise DepthEvaluationInputError("error_definition_version must not be blank")

    def aligned(self) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
        """Return finite prediction/GT/U tuples for valid positions only."""

        indices = [index for index, valid in enumerate(self.valid_mask) if valid]
        return (
            tuple(float(self.prediction[index]) for index in indices),
            tuple(float(self.ground_truth[index]) for index in indices),
            tuple(float(self.uncertainty[index]) for index in indices),
        )


__all__ = ["DepthEvaluationAdapter", "DepthEvaluationInputError"]
