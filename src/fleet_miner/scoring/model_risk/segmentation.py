"""SegFormer Pixel Entropy and frozen GMM-All integration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from numbers import Real

from fleet_miner.domain.enums import UncertaintyStatus
from fleet_miner.domain.models import ArtifactReference, SegmentationOutput, UncertaintyResult
from fleet_miner.inference.models import SegmentationCapabilities
from fleet_miner.scoring.model_risk.contracts import (
    CalibrationIdentity,
    DenseArray,
    DenseArtifactReader,
    ECDFProvider,
    GMMScoreProvider,
    ModelRiskContext,
    SpatialFeatureExtractor,
)
from fleet_miner.scoring.normalization import FrozenECDFNormalizer, NormalizationError
from fleet_miner.scoring.uncertainty import (
    ModelRiskExecutionError,
    ModelRiskInputError,
    build_non_scoring_result,
    build_ok_result,
)

SEGMENTATION_METHOD = "pixel_entropy_gmm_all"


class SegmentationSignalSource(StrEnum):
    LOGITS = "logits"
    PROBABILITIES = "probabilities"


@dataclass(frozen=True, slots=True)
class SegmentationRiskConfig:
    signal_source: SegmentationSignalSource
    class_axis: int = 0
    probability_tolerance: float = 1e-6

    def __post_init__(self) -> None:
        if not isinstance(self.signal_source, SegmentationSignalSource):
            raise TypeError("signal_source must be a SegmentationSignalSource")
        if type(self.class_axis) is not int:
            raise TypeError("class_axis must be an integer")
        if isinstance(self.probability_tolerance, bool) or not isinstance(
            self.probability_tolerance,
            Real,
        ):
            raise TypeError("probability_tolerance must be numeric")
        tolerance = float(self.probability_tolerance)
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("probability_tolerance must be finite and positive")


class PixelEntropyCalculator:
    """Compute a normalized entropy map from logits or probabilities."""

    def compute(
        self,
        array: DenseArray,
        *,
        source: SegmentationSignalSource,
        class_axis: int,
        probability_tolerance: float,
    ) -> DenseArray:
        if not isinstance(array, DenseArray):
            raise ModelRiskInputError("dense input must be a DenseArray")
        import numpy as np

        values = np.asarray(array.values, dtype=np.float64).reshape(array.shape)
        result = self.compute_numpy(
            values,
            source=source,
            class_axis=class_axis,
            probability_tolerance=probability_tolerance,
        )
        return DenseArray(
            shape=tuple(int(size) for size in result.shape),
            values=tuple(float(value) for value in result.reshape(-1)),
        )

    def compute_numpy(
        self,
        array,
        *,
        source: SegmentationSignalSource,
        class_axis: int,
        probability_tolerance: float,
    ):
        """Compute normalized entropy without materializing Python floats."""
        import numpy as np

        values = np.asarray(array)
        if values.dtype.kind not in "fiu":
            raise ModelRiskInputError("dense input must be numeric")
        if values.ndim < 2:
            raise ModelRiskInputError("segmentation dense input requires class and spatial axes")
        axis = class_axis if class_axis >= 0 else values.ndim + class_axis
        if axis < 0 or axis >= values.ndim:
            raise ModelRiskInputError("class_axis is outside dense input shape")
        class_count = values.shape[axis]
        if class_count <= 1:
            raise ModelRiskInputError("pixel entropy requires more than one class")
        if source is SegmentationSignalSource.LOGITS:
            maximum = np.max(values, axis=axis, keepdims=True)
            probabilities = np.exp(values - maximum)
            probabilities /= np.sum(probabilities, axis=axis, keepdims=True)
        elif source is SegmentationSignalSource.PROBABILITIES:
            if np.any((values < 0) | (values > 1)):
                raise ModelRiskInputError("pixel probabilities must be between zero and one")
            if not np.allclose(
                np.sum(values, axis=axis),
                1.0,
                rtol=probability_tolerance,
                atol=probability_tolerance,
            ):
                raise ModelRiskInputError("pixel probabilities must sum to one")
            probabilities = values
        else:
            raise ModelRiskInputError("unsupported segmentation signal source")
        logarithms = np.zeros_like(probabilities, dtype=np.result_type(probabilities, np.float64))
        np.log(probabilities, out=logarithms, where=probabilities > 0)
        return -np.sum(probabilities * logarithms, axis=axis) / math.log(class_count)

    @staticmethod
    def _probabilities(
        array: DenseArray,
        source: SegmentationSignalSource,
        class_axis: int,
        spatial_coordinates: tuple[int, ...],
        strides: tuple[int, ...],
        class_count: int,
        tolerance: float,
    ) -> tuple[float, ...]:
        values: list[float] = []
        for class_index in range(class_count):
            coordinates = list(spatial_coordinates)
            coordinates.insert(class_axis, class_index)
            flat_index = sum(
                coordinate * stride
                for coordinate, stride in zip(coordinates, strides, strict=True)
            )
            values.append(array.values[flat_index])
        if source is SegmentationSignalSource.LOGITS:
            maximum = max(values)
            exponentials = [math.exp(value - maximum) for value in values]
            denominator = sum(exponentials)
            return tuple(value / denominator for value in exponentials)
        if source is not SegmentationSignalSource.PROBABILITIES:
            raise ModelRiskInputError("unsupported segmentation signal source")
        if any(value < 0 or value > 1 for value in values):
            raise ModelRiskInputError("pixel probabilities must be between zero and one")
        if not math.isclose(sum(values), 1.0, rel_tol=tolerance, abs_tol=tolerance):
            raise ModelRiskInputError("pixel probabilities must sum to one")
        return tuple(values)


class SegFormerGMMAllUncertaintyAdapter:
    method = SEGMENTATION_METHOD

    def __init__(
        self,
        *,
        config: SegmentationRiskConfig,
        reader: DenseArtifactReader,
        calibration: CalibrationIdentity | None,
        feature_extractor: SpatialFeatureExtractor | None,
        gmm_provider: GMMScoreProvider | None,
        ecdf_provider: ECDFProvider | None,
        entropy_calculator: PixelEntropyCalculator | None = None,
    ) -> None:
        self._config = config
        self._reader = reader
        self._calibration = calibration
        self._feature_extractor = feature_extractor
        self._gmm_provider = gmm_provider
        self._ecdf_provider = ecdf_provider
        self._entropy_calculator = entropy_calculator or PixelEntropyCalculator()

    def estimate(self, context: ModelRiskContext) -> UncertaintyResult:
        output, capabilities = _segmentation_context(context)
        reference = self._reference(output, capabilities)
        if reference is None:
            return build_non_scoring_result(
                context,
                method=self.method,
                status=UncertaintyStatus.UNSUPPORTED,
                diagnostic_code="segmentation_signal_capability_unavailable",
            )
        native = callable(getattr(self._reader, "read_numpy", None))
        try:
            dense = self._reader.read_numpy(reference) if native else self._reader.read(reference)
        except ModelRiskExecutionError:
            return _error(context, "dense_artifact_read_failed")
        if not native and not isinstance(dense, DenseArray):
            return _error(context, "malformed_dense_artifact")
        try:
            entropy_method = (
                self._entropy_calculator.compute_numpy
                if native and callable(getattr(self._entropy_calculator, "compute_numpy", None))
                else self._entropy_calculator.compute
            )
            entropy_map = entropy_method(
                dense,
                source=self._config.signal_source,
                class_axis=self._config.class_axis,
                probability_tolerance=self._config.probability_tolerance,
            )
        except (ModelRiskInputError, TypeError, ValueError, ArithmeticError):
            return _error(context, "invalid_segmentation_probabilities")
        entropy_size = entropy_map.size if native else len(entropy_map.values)
        if not entropy_size:
            return build_non_scoring_result(
                context,
                method=self.method,
                status=UncertaintyStatus.NO_PREDICTION,
                diagnostic_code="no_usable_segmentation_pixels",
            )
        if (
            self._calibration is None
            or self._feature_extractor is None
            or self._gmm_provider is None
            or self._ecdf_provider is None
        ):
            return _uncalibrated(context)
        try:
            _validate_calibration(context, self._calibration)
            if getattr(self._feature_extractor, "requires_context", False):
                mask = self._reader.read_numpy(output.mask_ref) if native else self._reader.read(output.mask_ref)
                if native and callable(getattr(self._feature_extractor, "extract_numpy_with_context", None)):
                    features = self._feature_extractor.extract_numpy_with_context(entropy_map, mask)
                else:
                    features = self._feature_extractor.extract_with_context(entropy_map, mask)
            else:
                features = self._feature_extractor.extract(entropy_map)
            feature_values = _features(features)
            raw = self._gmm_provider.score_nll(feature_values, self._calibration)
            if raw is None:
                return _uncalibrated(context)
            raw_value = _finite(raw, "gmm nll")
            normalizer = self._ecdf_provider.get(self._calibration)
            if normalizer is None:
                return _uncalibrated(context)
            if not isinstance(normalizer, FrozenECDFNormalizer):
                return _error(context, "invalid_segmentation_ecdf_provider")
            normalized = normalizer.normalize(raw_value)
        except ModelRiskExecutionError:
            return _error(context, "segmentation_calibration_provider_failed")
        except (ModelRiskInputError, NormalizationError, TypeError, ValueError):
            return _error(context, "invalid_segmentation_calibration_output")
        return build_ok_result(
            context,
            method=self.method,
            raw=raw_value,
            normalized=normalized.normalized,
            components={
                "calibration_id": self._calibration.calibration_id,
                "entropy_pixel_count": entropy_size,
                "feature_count": len(feature_values),
                "signal_source": self._config.signal_source.value,
            },
        )

    def _reference(
        self,
        output: SegmentationOutput,
        capabilities: SegmentationCapabilities,
    ) -> ArtifactReference | None:
        if self._config.signal_source is SegmentationSignalSource.LOGITS:
            if not capabilities.pixel_logits_available:
                return None
            return output.logits_ref
        if not capabilities.probability_map_available:
            return None
        return output.probability_map_ref


def _segmentation_context(
    context: ModelRiskContext,
) -> tuple[SegmentationOutput, SegmentationCapabilities]:
    if not isinstance(context, ModelRiskContext):
        raise ModelRiskInputError("context must be a ModelRiskContext")
    if not isinstance(context.prediction, SegmentationOutput) or not isinstance(
        context.capabilities,
        SegmentationCapabilities,
    ):
        raise ModelRiskInputError("segmentation scorer requires segmentation context")
    return context.prediction, context.capabilities


def _validate_calibration(
    context: ModelRiskContext,
    calibration: CalibrationIdentity,
) -> None:
    if (
        calibration.model != context.identity
        or calibration.method != SEGMENTATION_METHOD
    ):
        raise ModelRiskInputError("calibration identity does not match model-risk context")


def _uncalibrated(context: ModelRiskContext) -> UncertaintyResult:
    return build_non_scoring_result(
        context,
        method=SEGMENTATION_METHOD,
        status=UncertaintyStatus.UNCALIBRATED,
        diagnostic_code="segmentation_calibration_unavailable",
    )


def _error(context: ModelRiskContext, code: str) -> UncertaintyResult:
    return build_non_scoring_result(
        context,
        method=SEGMENTATION_METHOD,
        status=UncertaintyStatus.ERROR,
        diagnostic_code=code,
    )


def _finite(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ModelRiskInputError(f"{field_name} must be numeric")
    converted = float(value)
    if not math.isfinite(converted):
        raise ModelRiskInputError(f"{field_name} must be finite")
    return converted


def _features(value: object) -> tuple[float, ...]:
    if type(value) is not tuple or not value:
        raise ModelRiskInputError("spatial features must be a non-empty tuple")
    return tuple(_finite(item, "spatial feature") for item in value)


def _strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    result: list[int] = []
    for index in range(len(shape)):
        result.append(math.prod(shape[index + 1 :]))
    return tuple(result)


def _coordinates(index: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    coordinates: list[int] = []
    remainder = index
    for stride in _strides(shape):
        coordinate = 0 if stride == 0 else remainder // stride
        remainder = 0 if stride == 0 else remainder % stride
        coordinates.append(coordinate)
    return tuple(coordinates)


__all__ = [
    "PixelEntropyCalculator",
    "SegFormerGMMAllUncertaintyAdapter",
    "SegmentationRiskConfig",
    "SegmentationSignalSource",
]
