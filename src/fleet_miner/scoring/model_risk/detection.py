"""Detection-specific Model Risk: LIUS and DETR TTA disagreement."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from statistics import median

from fleet_miner.domain.enums import BBoxUnit, UncertaintyStatus
from fleet_miner.domain.models import DetectionOutput, PredictionRecord, UncertaintyResult
from fleet_miner.inference.models import DetectionCapabilities, DetectionSuppressionMode
from fleet_miner.scoring.model_risk.contracts import (
    CalibrationIdentity,
    LIUSCalibrationProvider,
    LIUSClassParameters,
    ModelRiskContext,
    PreNMSDetectionBatch,
    PreNMSProvider,
    TTAExecutor,
    TTAPass,
    TTAPolicy,
    TTATransformKind,
)
from fleet_miner.scoring.uncertainty import (
    ModelRiskExecutionError,
    ModelRiskInputError,
    build_non_scoring_result,
    build_ok_result,
)

LIUS_METHOD = "lius"
DETECTION_TTA_METHOD = "tta_detection_disagreement"


def _finite(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field_name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite")
    return result


def _positive_integer(value: object, field_name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")
    return value


def _weights(values: tuple[float, ...], field_name: str) -> tuple[float, ...]:
    converted = tuple(_finite(value, field_name) for value in values)
    if any(value < 0 for value in converted):
        raise ValueError(f"{field_name} must be non-negative")
    if not math.isclose(sum(converted), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"{field_name} must sum to one")
    return converted


def _error(context: ModelRiskContext, method: str, code: str) -> UncertaintyResult:
    return build_non_scoring_result(
        context,
        method=method,
        status=UncertaintyStatus.ERROR,
        diagnostic_code=code,
    )


@dataclass(frozen=True, slots=True)
class LIUSConfig:
    tau_tp: float = 0.50
    top_m: int = 3
    logit_epsilon: float = 1e-6

    def __post_init__(self) -> None:
        tau = _finite(self.tau_tp, "tau_tp")
        epsilon = _finite(self.logit_epsilon, "logit_epsilon")
        if not 0 <= tau <= 1:
            raise ValueError("tau_tp must be between zero and one")
        if not 0 < epsilon < 0.5:
            raise ValueError("logit_epsilon must be between zero and 0.5")
        _positive_integer(self.top_m, "top_m")


class LIUSUncertaintyAdapter:
    method = LIUS_METHOD

    def __init__(
        self,
        *,
        config: LIUSConfig,
        pre_nms_provider: PreNMSProvider | None,
        calibration_provider: LIUSCalibrationProvider | None,
        calibration: CalibrationIdentity | None,
    ) -> None:
        self._config = config
        self._pre_nms_provider = pre_nms_provider
        self._calibration_provider = calibration_provider
        self._calibration = calibration

    def estimate(self, context: ModelRiskContext) -> UncertaintyResult:
        output, capabilities = _detection_context(context)
        if (
            capabilities.suppression_mode is not DetectionSuppressionMode.NMS_BASED
            or not capabilities.pre_nms_output_available
            or self._pre_nms_provider is None
        ):
            return build_non_scoring_result(
                context,
                method=self.method,
                status=UncertaintyStatus.UNSUPPORTED,
                diagnostic_code="pre_nms_capability_unavailable",
            )
        if not output.instances:
            return build_non_scoring_result(
                context,
                method=self.method,
                status=UncertaintyStatus.NO_DETECTION,
                diagnostic_code="no_detections",
            )
        if self._calibration is None or self._calibration_provider is None:
            return build_non_scoring_result(
                context,
                method=self.method,
                status=UncertaintyStatus.UNCALIBRATED,
                diagnostic_code="lius_calibration_unavailable",
            )
        _validate_calibration(context, self._calibration, self.method)
        try:
            batch = self._pre_nms_provider.collect(context.frame, output)
        except ModelRiskExecutionError:
            return _error(context, self.method, "pre_nms_provider_failed")
        if not isinstance(batch, PreNMSDetectionBatch):
            return _error(context, self.method, "malformed_pre_nms_batch")
        if batch.frame_id != context.frame.frame_id:
            return _error(context, self.method, "pre_nms_frame_mismatch")
        by_index = {item.instance_index: item.pre_nms_count for item in batch.evidence}
        by_prediction_id = {
            item.prediction_id: item.pre_nms_count
            for item in batch.evidence
            if item.prediction_id is not None
        }
        if by_prediction_id:
            expected_ids = [item.prediction_id for item in output.instances]
            if any(value is None for value in expected_ids) or set(by_prediction_id) != set(expected_ids):
                return _error(context, self.method, "pre_nms_prediction_id_coverage_mismatch")
        elif len(by_index) != len(batch.evidence) or set(by_index) != set(range(len(output.instances))):
            return _error(context, self.method, "pre_nms_evidence_coverage_mismatch")

        object_scores: list[float] = []
        instance_scores: list[dict[str, str | int | float | bool | None]] = []
        for index, prediction in enumerate(output.instances):
            try:
                parameters = self._calibration_provider.get(
                    self._calibration,
                    prediction.class_id,
                )
            except ModelRiskExecutionError:
                return _error(context, self.method, "lius_calibration_provider_failed")
            if parameters is None:
                return build_non_scoring_result(
                    context,
                    method=self.method,
                    status=UncertaintyStatus.UNCALIBRATED,
                    diagnostic_code="lius_class_calibration_unavailable",
                    components={"missing_class_id": prediction.class_id},
                )
            if not isinstance(parameters, LIUSClassParameters):
                return _error(context, self.method, "malformed_lius_class_calibration")
            if (
                parameters.class_id != prediction.class_id
                or parameters.calibration != self._calibration
            ):
                return _error(context, self.method, "lius_calibration_identity_mismatch")
            pre_nms_count = (
                by_prediction_id[prediction.prediction_id]
                if by_prediction_id and prediction.prediction_id is not None
                else by_index[index]
            )
            confidence = min(
                max(float(prediction.confidence), self._config.logit_epsilon),
                1.0 - self._config.logit_epsilon,
            )
            x1 = math.log1p(pre_nms_count)
            x2 = math.log(confidence / (1.0 - confidence))
            linear = parameters.beta0 + parameters.beta1 * x1 + parameters.beta2 * x2
            probability = _sigmoid(linear)
            uncertainty = _binary_entropy(probability) / math.log(2.0)
            object_scores.append(uncertainty)
            instance_scores.append(
                {
                    "instance_index": index,
                    "class_id": prediction.class_id,
                    "pre_nms_count": pre_nms_count,
                    "p_tp": probability,
                    "uncertainty": uncertainty,
                }
            )
        frame_score = _top_mean(object_scores, self._config.top_m)
        return build_ok_result(
            context,
            method=self.method,
            raw=frame_score,
            normalized=frame_score,
            instance_scores=instance_scores,
            components={
                "calibration_id": self._calibration.calibration_id,
                "tau_tp": self._config.tau_tp,
                "top_m": self._config.top_m,
            },
        )


@dataclass(frozen=True, slots=True)
class DetectionTTAConfig:
    policy: TTAPolicy
    lambda_loc: float = 0.5
    lambda_cls: float = 0.5
    max_match_cost: float = 0.5
    alpha: float = 0.4
    beta: float = 0.4
    gamma: float = 0.2
    top_m: int = 3
    probability_tolerance: float = 1e-6

    def __post_init__(self) -> None:
        if not isinstance(self.policy, TTAPolicy):
            raise TypeError("policy must be a TTAPolicy")
        matching = _weights((self.lambda_loc, self.lambda_cls), "matching weights")
        components = _weights((self.alpha, self.beta, self.gamma), "component weights")
        for field_name, value in zip(("lambda_loc", "lambda_cls"), matching, strict=True):
            object.__setattr__(self, field_name, value)
        for field_name, value in zip(("alpha", "beta", "gamma"), components, strict=True):
            object.__setattr__(self, field_name, value)
        max_cost = _finite(self.max_match_cost, "max_match_cost")
        if max_cost < 0:
            raise ValueError("max_match_cost must be non-negative")
        tolerance = _finite(self.probability_tolerance, "probability_tolerance")
        if tolerance <= 0:
            raise ValueError("probability_tolerance must be positive")
        _positive_integer(self.top_m, "top_m")


@dataclass(frozen=True, slots=True)
class _Observation:
    class_id: int
    bbox: tuple[float, float, float, float]
    probabilities: tuple[float, ...]


class DetectionTTAUncertaintyAdapter:
    method = DETECTION_TTA_METHOD
    config_version = "tta-policy-v1-original-flip-brightness-1.1-contrast-1.1"

    def __init__(self, *, config: DetectionTTAConfig, executor: TTAExecutor) -> None:
        self._config = config
        self._executor = executor

    def estimate(self, context: ModelRiskContext) -> UncertaintyResult:
        output, capabilities = _detection_context(context)
        if (
            capabilities.suppression_mode is not DetectionSuppressionMode.NMS_FREE
            or not capabilities.tta_compatible
            or not capabilities.class_probabilities_available
        ):
            return build_non_scoring_result(
                context,
                method=self.method,
                status=UncertaintyStatus.UNSUPPORTED,
                diagnostic_code="detection_tta_capability_unavailable",
            )
        if not output.instances:
            return build_non_scoring_result(
                context,
                method=self.method,
                status=UncertaintyStatus.NO_DETECTION,
                diagnostic_code="no_detections",
            )
        try:
            passes = self._executor.run(
                context.frame, self._config.policy, canonical_prediction=context.prediction,
            )
        except ModelRiskExecutionError:
            return _error(context, self.method, "tta_executor_failed")
        try:
            observations, ontology = self._observations(context, passes)
            groups = self._match(observations)
            return self._result(context, groups, ontology, len(passes))
        except (TypeError, ValueError, ModelRiskInputError):
            return _error(context, self.method, "invalid_detection_tta_output")

    def _observations(
        self,
        context: ModelRiskContext,
        passes: object,
    ) -> tuple[list[list[_Observation]], tuple[str, ...]]:
        if type(passes) is not tuple or len(passes) != len(self._config.policy.transforms):
            raise ValueError("executor must return one pass per configured transform")
        if any(not isinstance(item, TTAPass) for item in passes):
            raise TypeError("executor returned a foreign TTA pass")
        expected = self._config.policy.transforms
        if tuple(item.transform for item in passes) != expected:
            raise ValueError("executor pass transforms do not match configured policy")
        original_index = next(
            index
            for index, item in enumerate(passes)
            if item.transform.kind is TTATransformKind.ORIGINAL
        )
        if passes[original_index].output != context.prediction:
            raise ValueError("original TTA pass must match canonical prediction")

        ontology: tuple[str, ...] | None = None
        result: list[list[_Observation]] = []
        for item in passes:
            if not isinstance(item.output, DetectionOutput):
                raise TypeError("detection TTA pass must contain DetectionOutput")
            current: list[_Observation] = []
            for prediction in item.output.instances:
                probabilities, names = self._probabilities(prediction)
                if ontology is None:
                    ontology = names
                elif ontology != names:
                    raise ValueError("class ontology differs across TTA predictions")
                current.append(
                    _Observation(
                        class_id=prediction.class_id,
                        bbox=_inverse_bbox(prediction, item),
                        probabilities=probabilities,
                    )
                )
            current.sort(key=lambda value: (value.class_id, value.bbox, value.probabilities))
            result.append(current)
        if ontology is None or len(ontology) <= 1:
            raise ValueError("TTA classification requires at least two classes")
        if original_index != 0:
            original = result.pop(original_index)
            result.insert(0, original)
        return result, ontology

    def _probabilities(
        self,
        prediction: PredictionRecord,
    ) -> tuple[tuple[float, ...], tuple[str, ...]]:
        mapping = prediction.class_probabilities
        if not mapping:
            raise ValueError("class probabilities are required")
        names = tuple(sorted(mapping))
        values = tuple(_finite(mapping[name], "class probability") for name in names)
        if any(value < 0 or value > 1 for value in values):
            raise ValueError("class probabilities must be between zero and one")
        if not math.isclose(
            sum(values),
            1.0,
            rel_tol=self._config.probability_tolerance,
            abs_tol=self._config.probability_tolerance,
        ):
            raise ValueError("class probabilities must sum to one")
        return values, names

    def _match(self, passes: list[list[_Observation]]) -> list[list[_Observation]]:
        groups = [[item] for item in passes[0]]
        for candidates in passes[1:]:
            pairs: list[tuple[float, int, int]] = []
            for group_index, group in enumerate(groups):
                consensus_box = _median_box([item.bbox for item in group])
                consensus_probabilities = _mean_vectors(
                    [item.probabilities for item in group]
                )
                for candidate_index, candidate in enumerate(candidates):
                    class_distance = 0.5 * sum(
                        abs(left - right)
                        for left, right in zip(
                            consensus_probabilities,
                            candidate.probabilities,
                            strict=True,
                        )
                    )
                    cost = self._config.lambda_loc * (1.0 - _iou(consensus_box, candidate.bbox))
                    cost += self._config.lambda_cls * class_distance
                    over_threshold = cost > self._config.max_match_cost and not math.isclose(
                        cost,
                        self._config.max_match_cost,
                        rel_tol=1e-12,
                        abs_tol=1e-12,
                    )
                    if not over_threshold:
                        pairs.append((cost, group_index, candidate_index))
            used_groups: set[int] = set()
            used_candidates: set[int] = set()
            for _, group_index, candidate_index in sorted(pairs):
                if group_index in used_groups or candidate_index in used_candidates:
                    continue
                groups[group_index].append(candidates[candidate_index])
                used_groups.add(group_index)
                used_candidates.add(candidate_index)
            for candidate_index, candidate in enumerate(candidates):
                if candidate_index not in used_candidates:
                    groups.append([candidate])
        return groups

    def _result(
        self,
        context: ModelRiskContext,
        groups: list[list[_Observation]],
        ontology: tuple[str, ...],
        pass_count: int,
    ) -> UncertaintyResult:
        risks: list[float] = []
        details: list[dict[str, str | int | float | bool | None]] = []
        for group_index, group in enumerate(groups):
            mean_probabilities = _mean_vectors([item.probabilities for item in group])
            class_risk = -sum(
                probability * math.log(probability)
                for probability in mean_probabilities
                if probability > 0
            ) / math.log(len(ontology))
            consensus = _median_box([item.bbox for item in group])
            localization_risk = 1.0 - sum(
                _iou(item.bbox, consensus) for item in group
            ) / len(group)
            presence_risk = 1.0 - len(group) / pass_count
            risk = (
                self._config.alpha * class_risk
                + self._config.beta * localization_risk
                + self._config.gamma * presence_risk
            )
            risks.append(risk)
            details.append(
                {
                    "group_index": group_index,
                    "matched_passes": len(group),
                    "classification": class_risk,
                    "localization": localization_risk,
                    "presence": presence_risk,
                    "uncertainty": risk,
                }
            )
        frame_score = _top_mean(risks, self._config.top_m)
        return build_ok_result(
            context,
            method=self.method,
            raw=frame_score,
            normalized=frame_score,
            instance_scores=details,
            components={
                "tta_passes": pass_count,
                "matched_groups": len(groups),
                "top_m": self._config.top_m,
            },
        )


def _detection_context(
    context: ModelRiskContext,
) -> tuple[DetectionOutput, DetectionCapabilities]:
    if not isinstance(context, ModelRiskContext):
        raise ModelRiskInputError("context must be a ModelRiskContext")
    if not isinstance(context.prediction, DetectionOutput) or not isinstance(
        context.capabilities,
        DetectionCapabilities,
    ):
        raise ModelRiskInputError("detection scorer requires detection context")
    return context.prediction, context.capabilities


def _validate_calibration(
    context: ModelRiskContext,
    calibration: CalibrationIdentity,
    method: str,
) -> None:
    if (
        calibration.model != context.identity
        or calibration.method != method
    ):
        raise ModelRiskInputError("calibration identity does not match model-risk context")


def _sigmoid(value: float) -> float:
    if value >= 0:
        exponent = math.exp(-value)
        return 1.0 / (1.0 + exponent)
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def _binary_entropy(probability: float) -> float:
    if probability <= 0 or probability >= 1:
        return 0.0
    return -probability * math.log(probability) - (1.0 - probability) * math.log(
        1.0 - probability
    )


def _top_mean(values: list[float], top_m: int) -> float:
    selected = sorted(values, reverse=True)[: min(top_m, len(values))]
    if not selected:
        raise ModelRiskInputError("cannot aggregate an empty score collection")
    return sum(selected) / len(selected)


def _inverse_bbox(
    prediction: PredictionRecord,
    pass_result: TTAPass,
) -> tuple[float, float, float, float]:
    bbox = tuple(float(value) for value in prediction.bbox)
    if pass_result.transform.kind is not TTATransformKind.HORIZONTAL_FLIP:
        return bbox
    if prediction.bbox_unit is BBoxUnit.NORMALIZED:
        extent = 1.0
    elif prediction.bbox_unit is BBoxUnit.PIXEL:
        extent = float(pass_result.canvas_width)
    else:
        raise ValueError("unsupported bbox unit")
    return (extent - bbox[2], bbox[1], extent - bbox[0], bbox[3])


def _iou(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    intersection_width = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    intersection_height = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    intersection = intersection_width * intersection_height
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return 0.0 if union <= 0 else intersection / union


def _median_box(
    boxes: list[tuple[float, float, float, float]],
) -> tuple[float, float, float, float]:
    return tuple(median(values) for values in zip(*boxes, strict=True))  # type: ignore[return-value]


def _mean_vectors(vectors: list[tuple[float, ...]]) -> tuple[float, ...]:
    return tuple(
        sum(values) / len(vectors) for values in zip(*vectors, strict=True)
    )


__all__ = [
    "DetectionTTAConfig",
    "DetectionTTAUncertaintyAdapter",
    "LIUSConfig",
    "LIUSUncertaintyAdapter",
]
