"""Depth Anything TTA relative-disagreement Model Risk."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from statistics import median

from fleet_miner.domain.enums import DepthType, UncertaintyStatus
from fleet_miner.domain.models import DepthOutput, UncertaintyResult
from fleet_miner.inference.models import DepthCapabilities
from fleet_miner.scoring.model_risk.contracts import (
    CalibrationIdentity,
    DenseArray,
    DenseArtifactReader,
    DepthValidityPolicy,
    ECDFProvider,
    ModelRiskContext,
    TTAExecutor,
    TTAPass,
    TTAPolicy,
    TTATransformKind,
)
from fleet_miner.scoring.normalization import FrozenECDFNormalizer, NormalizationError
from fleet_miner.scoring.uncertainty import (
    ModelRiskExecutionError,
    ModelRiskInputError,
    build_non_scoring_result,
    build_ok_result,
)

DEPTH_TTA_METHOD = "tta_relative_disagreement"


@dataclass(frozen=True, slots=True)
class DepthTTAConfig:
    policy: TTAPolicy
    epsilon: float = 1e-6
    median_epsilon: float = 1e-12
    top_q: float = 0.05

    def __post_init__(self) -> None:
        if not isinstance(self.policy, TTAPolicy):
            raise TypeError("policy must be a TTAPolicy")
        for field_name in ("epsilon", "median_epsilon"):
            value = _finite(getattr(self, field_name), field_name)
            if value <= 0:
                raise ValueError(f"{field_name} must be positive")
        top_q = _finite(self.top_q, "top_q")
        if not 0 < top_q <= 1:
            raise ValueError("top_q must be between zero and one")


class DepthTTAUncertaintyAdapter:
    method = DEPTH_TTA_METHOD
    config_version = "tta-policy-v1-original-flip-brightness-1.1-contrast-1.1"

    def __init__(
        self,
        *,
        config: DepthTTAConfig,
        executor: TTAExecutor,
        reader: DenseArtifactReader,
        calibration: CalibrationIdentity | None,
        ecdf_provider: ECDFProvider | None,
        validity_policy: DepthValidityPolicy | None = None,
    ) -> None:
        self._config = config
        self._executor = executor
        self._reader = reader
        self._calibration = calibration
        self._ecdf_provider = ecdf_provider
        self._validity_policy = validity_policy

    def estimate(self, context: ModelRiskContext) -> UncertaintyResult:
        output, capabilities = _depth_context(context)
        if not capabilities.tta_compatible or output.depth_type not in capabilities.depth_types:
            return build_non_scoring_result(
                context,
                method=self.method,
                status=UncertaintyStatus.UNSUPPORTED,
                diagnostic_code="depth_tta_capability_unavailable",
            )
        if not capabilities.valid_mask_available and self._validity_policy is None:
            return build_non_scoring_result(
                context,
                method=self.method,
                status=UncertaintyStatus.UNSUPPORTED,
                diagnostic_code="depth_validity_policy_unavailable",
            )
        if self._calibration is None or self._ecdf_provider is None:
            return _uncalibrated(context)
        try:
            _validate_calibration(context, self._calibration)
            normalizer = self._ecdf_provider.get(self._calibration)
        except ModelRiskExecutionError:
            return _error(context, "depth_calibration_provider_failed")
        if normalizer is None:
            return _uncalibrated(context)
        if not isinstance(normalizer, FrozenECDFNormalizer):
            return _error(context, "invalid_depth_ecdf_provider")
        try:
            passes = self._executor.run(
                context.frame, self._config.policy, canonical_prediction=context.prediction,
            )
        except ModelRiskExecutionError:
            return _error(context, "depth_tta_executor_failed")
        try:
            arrays, masks = self._arrays(context, passes, capabilities)
            valid = tuple(all(mask[index] for mask in masks) for index in range(len(masks[0])))
            valid_indices = [index for index, is_valid in enumerate(valid) if is_valid]
            if not valid_indices:
                return build_non_scoring_result(
                    context,
                    method=self.method,
                    status=UncertaintyStatus.NO_PREDICTION,
                    diagnostic_code="no_usable_depth_pixels",
                )
            aligned = self._align(arrays, valid_indices, output.depth_type)
            pixel_risks = self._pixel_risks(aligned, valid_indices)
            selected_count = max(1, math.ceil(self._config.top_q * len(pixel_risks)))
            raw = sum(sorted(pixel_risks, reverse=True)[:selected_count]) / selected_count
            normalized = normalizer.normalize(raw)
        except ModelRiskExecutionError:
            return _error(context, "depth_artifact_or_validity_provider_failed")
        except (ModelRiskInputError, NormalizationError, TypeError, ValueError, ArithmeticError):
            return _error(context, "invalid_depth_tta_output")
        return build_ok_result(
            context,
            method=self.method,
            raw=raw,
            normalized=normalized.normalized,
            components={
                "calibration_id": self._calibration.calibration_id,
                "depth_type": output.depth_type.value,
                "valid_pixel_count": len(valid_indices),
                "top_q": self._config.top_q,
                "tta_passes": len(arrays),
            },
        )

    def raw_score(self, context: ModelRiskContext) -> float:
        """Return the existing unnormalized TTA disagreement for calibration only."""

        output, capabilities = _depth_context(context)
        if not capabilities.tta_compatible or output.depth_type not in capabilities.depth_types:
            raise ModelRiskInputError("depth TTA capability is unavailable")
        if not capabilities.valid_mask_available and self._validity_policy is None:
            raise ModelRiskInputError("depth validity policy is unavailable")
        passes = self._executor.run(
            context.frame, self._config.policy, canonical_prediction=context.prediction,
        )
        arrays, masks = self._arrays(context, passes, capabilities)
        valid = tuple(all(mask[index] for mask in masks) for index in range(len(masks[0])))
        valid_indices = [index for index, is_valid in enumerate(valid) if is_valid]
        if not valid_indices:
            raise ModelRiskInputError("no usable depth pixels")
        aligned = self._align(arrays, valid_indices, output.depth_type)
        pixel_risks = self._pixel_risks(aligned, valid_indices)
        selected_count = max(1, math.ceil(self._config.top_q * len(pixel_risks)))
        return sum(sorted(pixel_risks, reverse=True)[:selected_count]) / selected_count

    def _arrays(
        self,
        context: ModelRiskContext,
        passes: object,
        capabilities: DepthCapabilities,
    ) -> tuple[list[DenseArray], list[tuple[bool, ...]]]:
        if type(passes) is not tuple or len(passes) != len(self._config.policy.transforms):
            raise ModelRiskInputError("executor must return one pass per configured transform")
        if any(not isinstance(item, TTAPass) for item in passes):
            raise ModelRiskInputError("executor returned a foreign TTA pass")
        if tuple(item.transform for item in passes) != self._config.policy.transforms:
            raise ModelRiskInputError("executor pass transforms do not match configured policy")
        original = next(
            item for item in passes if item.transform.kind is TTATransformKind.ORIGINAL
        )
        if original.output != context.prediction:
            raise ModelRiskInputError("original TTA pass must match canonical prediction")

        arrays: list[DenseArray] = []
        masks: list[tuple[bool, ...]] = []
        expected_shape: tuple[int, ...] | None = None
        for item in passes:
            if not isinstance(item.output, DepthOutput):
                raise ModelRiskInputError("depth TTA pass must contain DepthOutput")
            if item.output.depth_type is not context.prediction.depth_type:
                raise ModelRiskInputError("depth type differs across TTA passes")
            depth = self._reader.read(item.output.depth_map_ref)
            if not isinstance(depth, DenseArray) or len(depth.shape) != 2:
                raise ModelRiskInputError("depth artifact must be a two-dimensional DenseArray")
            depth = _inverse_dense(depth, item)
            if expected_shape is None:
                expected_shape = depth.shape
            elif depth.shape != expected_shape:
                raise ModelRiskInputError("depth shapes differ across TTA passes")
            arrays.append(depth)

            mask_reference = item.output.valid_mask_ref
            if capabilities.valid_mask_available:
                if mask_reference is None:
                    raise ModelRiskInputError("declared valid-mask capability requires a mask")
                raw_mask = self._reader.read(mask_reference)
                if not isinstance(raw_mask, DenseArray) or raw_mask.shape != depth.shape:
                    raise ModelRiskInputError("valid mask must match depth shape")
                raw_mask = _inverse_dense(raw_mask, item)
                if any(value not in (0.0, 1.0) for value in raw_mask.values):
                    raise ModelRiskInputError("valid mask values must be zero or one")
                masks.append(tuple(value == 1.0 for value in raw_mask.values))
            else:
                if mask_reference is not None:
                    raise ModelRiskInputError("valid mask conflicts with declared capability")
                if self._validity_policy is None:
                    raise ModelRiskInputError("depth validity policy is unavailable")
                policy_mask = self._validity_policy.valid_mask(depth, item.output.depth_type)
                if type(policy_mask) is not tuple or len(policy_mask) != len(depth.values):
                    raise ModelRiskInputError("depth validity policy returned an invalid mask")
                if any(type(value) is not bool for value in policy_mask):
                    raise ModelRiskInputError("depth validity policy must return strict booleans")
                masks.append(policy_mask)
        return arrays, masks

    def _align(
        self,
        arrays: list[DenseArray],
        valid_indices: list[int],
        depth_type: DepthType,
    ) -> list[tuple[float, ...]]:
        values = [array.values for array in arrays]
        if depth_type is DepthType.METRIC:
            return values
        reference_median = median(values[0][index] for index in valid_indices)
        if abs(reference_median) <= self._config.median_epsilon:
            raise ModelRiskInputError("reference relative-depth median is near zero")
        aligned: list[tuple[float, ...]] = []
        for current in values:
            current_median = median(current[index] for index in valid_indices)
            if abs(current_median) <= self._config.median_epsilon:
                raise ModelRiskInputError("relative-depth median is near zero")
            scale = reference_median / current_median
            aligned.append(tuple(scale * value for value in current))
        return aligned

    def _pixel_risks(
        self,
        arrays: list[tuple[float, ...]],
        valid_indices: list[int],
    ) -> list[float]:
        import numpy as np

        values = np.asarray(arrays, dtype=np.float64)[:, valid_indices]
        mean = np.sum(values, axis=0) / len(arrays)
        variance = np.sum((values - mean) ** 2, axis=0) / len(arrays)
        risks = np.sqrt(variance) / (np.abs(mean) + self._config.epsilon)
        if not np.all(np.isfinite(risks)):
            raise ModelRiskInputError("depth disagreement must be finite")
        return [float(value) for value in risks]


def _depth_context(
    context: ModelRiskContext,
) -> tuple[DepthOutput, DepthCapabilities]:
    if not isinstance(context, ModelRiskContext):
        raise ModelRiskInputError("context must be a ModelRiskContext")
    if not isinstance(context.prediction, DepthOutput) or not isinstance(
        context.capabilities,
        DepthCapabilities,
    ):
        raise ModelRiskInputError("depth scorer requires depth context")
    return context.prediction, context.capabilities


def _validate_calibration(
    context: ModelRiskContext,
    calibration: CalibrationIdentity,
) -> None:
    if (
        calibration.model != context.identity
        or calibration.method != DEPTH_TTA_METHOD
    ):
        raise ModelRiskInputError("calibration identity does not match model-risk context")


def _inverse_dense(array: DenseArray, pass_result: TTAPass) -> DenseArray:
    if pass_result.transform.kind is not TTATransformKind.HORIZONTAL_FLIP:
        return array
    rows, columns = array.shape
    values: list[float] = []
    for row in range(rows):
        start = row * columns
        values.extend(reversed(array.values[start : start + columns]))
    return DenseArray(shape=array.shape, values=tuple(values))


def _uncalibrated(context: ModelRiskContext) -> UncertaintyResult:
    return build_non_scoring_result(
        context,
        method=DEPTH_TTA_METHOD,
        status=UncertaintyStatus.UNCALIBRATED,
        diagnostic_code="depth_calibration_unavailable",
    )


def _error(context: ModelRiskContext, code: str) -> UncertaintyResult:
    return build_non_scoring_result(
        context,
        method=DEPTH_TTA_METHOD,
        status=UncertaintyStatus.ERROR,
        diagnostic_code=code,
    )


def _finite(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{field_name} must be numeric")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{field_name} must be finite")
    return converted


__all__ = ["DepthTTAConfig", "DepthTTAUncertaintyAdapter"]
