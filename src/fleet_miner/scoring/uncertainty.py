"""Task-specific model-risk boundary; no uncertainty algorithm lives here."""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real
from typing import Protocol, runtime_checkable

from fleet_miner.domain.enums import UncertaintyStatus
from fleet_miner.domain.errors import FleetMinerError
from fleet_miner.domain.models import ArtifactReference, UncertaintyResult
from fleet_miner.scoring.model_risk.contracts import ModelRiskContext


class ModelRiskError(FleetMinerError):
    """Base error for invalid model-risk configuration or execution data."""


class ModelRiskInputError(ModelRiskError):
    """Raised when canonical or injected input violates the scoring contract."""


class ModelRiskExecutionError(ModelRiskError):
    """Raised by an injected provider when an execution operation fails."""


def _finite(value: Real, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ModelRiskInputError(f"{field_name} must be numeric")
    converted = float(value)
    if not math.isfinite(converted):
        raise ModelRiskInputError(f"{field_name} must be finite")
    return converted


def _method(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelRiskInputError("method must be a non-empty string")
    return value.strip()


def build_ok_result(
    context: ModelRiskContext,
    *,
    method: str,
    raw: Real,
    normalized: Real,
    uncertainty_map_ref: ArtifactReference | None = None,
    instance_scores: list[dict[str, str | int | float | bool | None]] | None = None,
    components: Mapping[str, str | int | float | bool | None] | None = None,
) -> UncertaintyResult:
    """Build one finite canonical successful result."""

    raw_value = _finite(raw, "raw")
    normalized_value = _finite(normalized, "normalized")
    if not 0 <= normalized_value <= 1:
        raise ModelRiskInputError("normalized must be between 0 and 1")
    return UncertaintyResult(
        task_type=context.prediction.task_type,
        method=_method(method),
        status=UncertaintyStatus.OK,
        frame_score_raw=raw_value,
        frame_score_normalized=normalized_value,
        uncertainty_map_ref=uncertainty_map_ref,
        instance_scores=instance_scores or [],
        components=dict(components or {}),
        method_config_version=context.identity.method_config_version,
        model_id=context.identity.model_id,
        model_version=context.identity.model_version,
        config_hash=context.identity.config_hash,
    )


def build_non_scoring_result(
    context: ModelRiskContext,
    *,
    method: str,
    status: UncertaintyStatus,
    diagnostic_code: str,
    components: Mapping[str, str | int | float | bool | None] | None = None,
) -> UncertaintyResult:
    """Build an explicit canonical result with no numeric score."""

    if status is UncertaintyStatus.OK:
        raise ModelRiskInputError("non-scoring result cannot use OK status")
    values = dict(components or {})
    values["diagnostic_code"] = _method(diagnostic_code)
    return UncertaintyResult(
        task_type=context.prediction.task_type,
        method=_method(method),
        status=status,
        components=values,
        method_config_version=context.identity.method_config_version,
        model_id=context.identity.model_id,
        model_version=context.identity.model_version,
        config_hash=context.identity.config_hash,
    )


@runtime_checkable
class UncertaintyAdapter(Protocol):
    """Produces model risk U for one task/model capability.

    Implementations (for example LIUS, TTA disagreement, pixel entropy, or a
    depth-specific method) are implemented through task-specific model-risk adapters and routers. This contract intentionally has
    no universal MC Dropout or confidence-proxy default.
    """

    @property
    def method(self) -> str:
        ...

    def estimate(self, context: ModelRiskContext) -> UncertaintyResult:
        ...
