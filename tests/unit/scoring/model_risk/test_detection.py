import math

import pytest

from fleet_miner.domain.enums import (
    BBoxFormat,
    BBoxUnit,
    PerceptionTask,
    UncertaintyStatus,
)
from fleet_miner.domain.models import DetectionOutput, FrameRecord, PredictionRecord
from fleet_miner.inference.models import DetectionCapabilities, DetectionSuppressionMode
from fleet_miner.scoring.model_risk.calibration import (
    CalibrationArtifactIdentity,
    FrozenCalibrationProviders,
    LIUSCalibrationBuilder,
    LIUSCalibrationExample,
)
from fleet_miner.scoring.model_risk.contracts import (
    CalibrationIdentity,
    LIUSClassParameters,
    ModelRiskContext,
    ModelRiskIdentity,
    PreNMSDetectionBatch,
    PreNMSInstanceEvidence,
    TTAPass,
    TTAPolicy,
    TTATransform,
    TTATransformKind,
)
from fleet_miner.scoring.model_risk.detection import (
    DetectionTTAConfig,
    DetectionTTAUncertaintyAdapter,
    LIUSConfig,
    LIUSUncertaintyAdapter,
)


def _identity() -> ModelRiskIdentity:
    return ModelRiskIdentity("detector-a", "1", "hash-a", "risk-v1")


def _frame() -> FrameRecord:
    return FrameRecord(
        dataset_id="dataset-a",
        frame_id="frame-a",
        native_id="native-a",
        image_uri="frame-a.jpg",
    )


def _prediction(
    *,
    class_id: int = 0,
    confidence: float = 0.5,
    bbox: tuple[float, float, float, float] = (0.1, 0.1, 0.3, 0.3),
    probabilities: dict[str, float] | None = None,
) -> PredictionRecord:
    return PredictionRecord(
        class_id=class_id,
        class_name=f"class-{class_id}",
        confidence=confidence,
        bbox=bbox,
        bbox_format=BBoxFormat.XYXY,
        bbox_unit=BBoxUnit.NORMALIZED,
        class_probabilities=probabilities,
    )


def _context(
    output: DetectionOutput,
    *,
    suppression: DetectionSuppressionMode,
    pre_nms: bool = False,
    probabilities: bool = False,
    tta: bool = False,
) -> ModelRiskContext:
    return ModelRiskContext(
        frame=_frame(),
        prediction=output,
        capabilities=DetectionCapabilities(
            suppression_mode=suppression,
            pre_nms_output_available=pre_nms,
            class_probabilities_available=probabilities,
            tta_compatible=tta,
        ),
        identity=_identity(),
    )


def _calibration(method: str) -> CalibrationIdentity:
    return CalibrationIdentity("cal-a", "dataset-a", method, _identity())


class FakePreNMSProvider:
    def __init__(self, counts: tuple[int, ...]) -> None:
        self.counts = counts

    def collect(self, frame: FrameRecord, prediction: DetectionOutput) -> PreNMSDetectionBatch:
        return PreNMSDetectionBatch(
            frame_id=frame.frame_id,
            evidence=tuple(
                PreNMSInstanceEvidence(index, count)
                for index, count in enumerate(self.counts)
            ),
        )


class FakeLIUSCalibrationProvider:
    def __init__(self, calibration: CalibrationIdentity, missing: set[int] | None = None) -> None:
        self.calibration = calibration
        self.missing = missing or set()

    def get(
        self,
        calibration: CalibrationIdentity,
        class_id: int,
    ) -> LIUSClassParameters | None:
        if class_id in self.missing:
            return None
        return LIUSClassParameters(
            class_id=class_id,
            beta0=0.0,
            beta1=0.0,
            beta2=0.0,
            ontology_version="classes-v1",
            calibration=calibration,
        )


class FakeTTAExecutor:
    def __init__(self, passes: tuple[TTAPass, ...]) -> None:
        self.passes = passes
        self.calls = 0

    def run(self, frame: FrameRecord, policy: TTAPolicy, *, canonical_prediction) -> tuple[TTAPass, ...]:
        self.calls += 1
        return self.passes


def _policy() -> TTAPolicy:
    return TTAPolicy(
        (
            TTATransform(TTATransformKind.ORIGINAL),
            TTATransform(TTATransformKind.HORIZONTAL_FLIP),
        )
    )


def test_lius_uses_frozen_class_calibrator_and_normalized_binary_entropy() -> None:
    output = DetectionOutput(
        task_type=PerceptionTask.DETECTION,
        instances=[_prediction(confidence=0.0), _prediction(class_id=1, confidence=1.0)],
    )
    calibration = _calibration("lius")
    adapter = LIUSUncertaintyAdapter(
        config=LIUSConfig(top_m=1),
        pre_nms_provider=FakePreNMSProvider((0, 9)),
        calibration_provider=FakeLIUSCalibrationProvider(calibration),
        calibration=calibration,
    )

    result = adapter.estimate(
        _context(output, suppression=DetectionSuppressionMode.NMS_BASED, pre_nms=True)
    )

    assert result.status is UncertaintyStatus.OK
    assert result.frame_score_raw == pytest.approx(1.0)
    assert result.frame_score_normalized == pytest.approx(1.0)
    assert result.components == {"calibration_id": "cal-a", "tau_tp": 0.5, "top_m": 1}
    assert [item["pre_nms_count"] for item in result.instance_scores] == [0, 9]


def test_lius_consumes_fitted_artifact_without_refitting() -> None:
    artifact_identity = CalibrationArtifactIdentity(
        task=PerceptionTask.DETECTION,
        dataset_id="dataset-a",
        method="lius",
        model=_identity(),
        checkpoint_ref="checkpoint-a",
        split_hash="split-a",
        calibration_config_version="cal-v1",
    )
    artifact = LIUSCalibrationBuilder().fit(
        identity=artifact_identity,
        examples=(
            LIUSCalibrationExample(0, 0.9, 3, 0.7),
            LIUSCalibrationExample(0, 0.2, 0, 0.1),
        ),
        tau_tp=0.5,
    )
    output = DetectionOutput(
        task_type=PerceptionTask.DETECTION,
        instances=[_prediction(class_id=0, confidence=0.7)],
    )
    result = LIUSUncertaintyAdapter(
        config=LIUSConfig(),
        pre_nms_provider=FakePreNMSProvider((2,)),
        calibration_provider=FrozenCalibrationProviders(artifact),
        calibration=artifact.identity.to_model_risk_identity(),
    ).estimate(_context(output, suppression=DetectionSuppressionMode.NMS_BASED, pre_nms=True))

    assert result.status is UncertaintyStatus.OK
    assert result.components["calibration_id"] == artifact.identity.artifact_id


def test_lius_reports_unsupported_no_detection_and_uncalibrated_explicitly() -> None:
    detected = DetectionOutput(
        task_type=PerceptionTask.DETECTION,
        instances=[_prediction()],
    )
    calibration = _calibration("lius")
    provider = FakeLIUSCalibrationProvider(calibration)
    unsupported = LIUSUncertaintyAdapter(
        config=LIUSConfig(),
        pre_nms_provider=FakePreNMSProvider((1,)),
        calibration_provider=provider,
        calibration=calibration,
    ).estimate(_context(detected, suppression=DetectionSuppressionMode.NMS_BASED))
    no_detection = LIUSUncertaintyAdapter(
        config=LIUSConfig(),
        pre_nms_provider=FakePreNMSProvider(()),
        calibration_provider=provider,
        calibration=calibration,
    ).estimate(
        _context(
            DetectionOutput(task_type=PerceptionTask.DETECTION),
            suppression=DetectionSuppressionMode.NMS_BASED,
            pre_nms=True,
        )
    )
    uncalibrated = LIUSUncertaintyAdapter(
        config=LIUSConfig(),
        pre_nms_provider=FakePreNMSProvider((1,)),
        calibration_provider=None,
        calibration=None,
    ).estimate(
        _context(detected, suppression=DetectionSuppressionMode.NMS_BASED, pre_nms=True)
    )

    assert unsupported.status is UncertaintyStatus.UNSUPPORTED
    assert no_detection.status is UncertaintyStatus.NO_DETECTION
    assert uncalibrated.status is UncertaintyStatus.UNCALIBRATED
    assert all(
        result.frame_score_raw is None and result.frame_score_normalized is None
        for result in (unsupported, no_detection, uncalibrated)
    )


def test_lius_missing_class_calibration_and_bad_evidence_are_explicit() -> None:
    output = DetectionOutput(
        task_type=PerceptionTask.DETECTION,
        instances=[_prediction(class_id=3)],
    )
    calibration = _calibration("lius")
    context = _context(output, suppression=DetectionSuppressionMode.NMS_BASED, pre_nms=True)
    missing = LIUSUncertaintyAdapter(
        config=LIUSConfig(),
        pre_nms_provider=FakePreNMSProvider((2,)),
        calibration_provider=FakeLIUSCalibrationProvider(calibration, {3}),
        calibration=calibration,
    ).estimate(context)
    malformed = LIUSUncertaintyAdapter(
        config=LIUSConfig(),
        pre_nms_provider=FakePreNMSProvider(()),
        calibration_provider=FakeLIUSCalibrationProvider(calibration),
        calibration=calibration,
    ).estimate(context)

    assert missing.status is UncertaintyStatus.UNCALIBRATED
    assert malformed.status is UncertaintyStatus.ERROR


def test_detection_tta_inverse_flip_and_components_are_deterministic() -> None:
    probabilities = {"car": 0.9, "truck": 0.1}
    original_output = DetectionOutput(
        task_type=PerceptionTask.DETECTION,
        instances=[_prediction(probabilities=probabilities)],
    )
    flipped_output = DetectionOutput(
        task_type=PerceptionTask.DETECTION,
        instances=[
            _prediction(
                bbox=(0.7, 0.1, 0.9, 0.3),
                probabilities=probabilities,
            )
        ],
    )
    policy = _policy()
    passes = (
        TTAPass(policy.transforms[0], original_output, 100, 50),
        TTAPass(policy.transforms[1], flipped_output, 100, 50),
    )
    executor = FakeTTAExecutor(passes)
    adapter = DetectionTTAUncertaintyAdapter(
        config=DetectionTTAConfig(policy=policy),
        executor=executor,
    )
    context = _context(
        original_output,
        suppression=DetectionSuppressionMode.NMS_FREE,
        probabilities=True,
        tta=True,
    )

    first = adapter.estimate(context)
    second = adapter.estimate(context)
    expected_class = -(0.9 * math.log(0.9) + 0.1 * math.log(0.1)) / math.log(2)

    assert first == second
    assert first.status is UncertaintyStatus.OK
    assert first.instance_scores[0]["classification"] == pytest.approx(expected_class)
    assert first.instance_scores[0]["localization"] == pytest.approx(0.0)
    assert first.instance_scores[0]["presence"] == pytest.approx(0.0)
    assert first.frame_score_normalized == pytest.approx(0.4 * expected_class)
    assert executor.calls == 2


def test_detection_tta_presence_and_configurable_matching_threshold() -> None:
    probabilities = {"car": 0.8, "truck": 0.2}
    original_output = DetectionOutput(
        task_type=PerceptionTask.DETECTION,
        instances=[_prediction(probabilities=probabilities)],
    )
    empty_output = DetectionOutput(task_type=PerceptionTask.DETECTION)
    policy = _policy()
    executor = FakeTTAExecutor(
        (
            TTAPass(policy.transforms[0], original_output, 100, 50),
            TTAPass(policy.transforms[1], empty_output, 100, 50),
        )
    )
    config = DetectionTTAConfig(
        policy=policy,
        lambda_loc=0.25,
        lambda_cls=0.75,
        max_match_cost=0.2,
    )
    result = DetectionTTAUncertaintyAdapter(config=config, executor=executor).estimate(
        _context(
            original_output,
            suppression=DetectionSuppressionMode.NMS_FREE,
            probabilities=True,
            tta=True,
        )
    )

    assert config.lambda_loc == 0.25
    assert config.lambda_cls == 0.75
    assert config.max_match_cost == 0.2
    assert result.instance_scores[0]["presence"] == pytest.approx(0.5)


def test_detection_tta_class_distance_and_entropy_use_probability_vectors() -> None:
    original_output = DetectionOutput(
        task_type=PerceptionTask.DETECTION,
        instances=[_prediction(probabilities={"car": 1.0, "truck": 0.0})],
    )
    second_output = DetectionOutput(
        task_type=PerceptionTask.DETECTION,
        instances=[
            _prediction(
                bbox=(0.7, 0.1, 0.9, 0.3),
                probabilities={"car": 0.0, "truck": 1.0},
            )
        ],
    )
    policy = _policy()
    executor = FakeTTAExecutor(
        (
            TTAPass(policy.transforms[0], original_output, 100, 50),
            TTAPass(policy.transforms[1], second_output, 100, 50),
        )
    )
    result = DetectionTTAUncertaintyAdapter(
        config=DetectionTTAConfig(policy=policy, max_match_cost=0.5),
        executor=executor,
    ).estimate(
        _context(
            original_output,
            suppression=DetectionSuppressionMode.NMS_FREE,
            probabilities=True,
            tta=True,
        )
    )

    assert result.status is UncertaintyStatus.OK
    assert result.components["matched_groups"] == 1
    assert result.instance_scores[0]["classification"] == pytest.approx(1.0)
    assert result.frame_score_normalized == pytest.approx(0.4)


def test_detection_tta_cost_above_matching_threshold_does_not_match() -> None:
    original_output = DetectionOutput(
        task_type=PerceptionTask.DETECTION,
        instances=[_prediction(probabilities={"car": 1.0, "truck": 0.0})],
    )
    second_output = DetectionOutput(
        task_type=PerceptionTask.DETECTION,
        instances=[
            _prediction(
                bbox=(0.7, 0.1, 0.9, 0.3),
                probabilities={"car": 0.0, "truck": 1.0},
            )
        ],
    )
    policy = _policy()
    executor = FakeTTAExecutor(
        (
            TTAPass(policy.transforms[0], original_output, 100, 50),
            TTAPass(policy.transforms[1], second_output, 100, 50),
        )
    )
    result = DetectionTTAUncertaintyAdapter(
        config=DetectionTTAConfig(policy=policy, max_match_cost=0.49),
        executor=executor,
    ).estimate(
        _context(
            original_output,
            suppression=DetectionSuppressionMode.NMS_FREE,
            probabilities=True,
            tta=True,
        )
    )

    assert result.status is UncertaintyStatus.OK
    assert result.components["matched_groups"] == 2


def test_detection_tta_no_detection_and_invalid_probability_output_are_explicit() -> None:
    policy = _policy()
    empty = DetectionOutput(task_type=PerceptionTask.DETECTION)
    no_detection = DetectionTTAUncertaintyAdapter(
        config=DetectionTTAConfig(policy=policy),
        executor=FakeTTAExecutor(()),
    ).estimate(
        _context(
            empty,
            suppression=DetectionSuppressionMode.NMS_FREE,
            probabilities=True,
            tta=True,
        )
    )
    invalid_output = DetectionOutput(
        task_type=PerceptionTask.DETECTION,
        instances=[_prediction(probabilities={"car": 0.2, "truck": 0.2})],
    )
    passes = (
        TTAPass(policy.transforms[0], invalid_output, 100, 50),
        TTAPass(policy.transforms[1], invalid_output, 100, 50),
    )
    invalid = DetectionTTAUncertaintyAdapter(
        config=DetectionTTAConfig(policy=policy),
        executor=FakeTTAExecutor(passes),
    ).estimate(
        _context(
            invalid_output,
            suppression=DetectionSuppressionMode.NMS_FREE,
            probabilities=True,
            tta=True,
        )
    )

    assert no_detection.status is UncertaintyStatus.NO_DETECTION
    assert invalid.status is UncertaintyStatus.ERROR


@pytest.mark.parametrize(
    ("probabilities", "tta"),
    [(False, True), (True, False)],
)
def test_detection_tta_requires_explicit_capabilities(
    probabilities: bool,
    tta: bool,
) -> None:
    output = DetectionOutput(
        task_type=PerceptionTask.DETECTION,
        instances=[_prediction(probabilities={"car": 0.5, "truck": 0.5})],
    )
    policy = _policy()
    adapter = DetectionTTAUncertaintyAdapter(
        config=DetectionTTAConfig(policy=policy),
        executor=FakeTTAExecutor(()),
    )

    result = adapter.estimate(
        _context(
            output,
            suppression=DetectionSuppressionMode.NMS_FREE,
            probabilities=probabilities,
            tta=tta,
        )
    )

    assert result.status is UncertaintyStatus.UNSUPPORTED
    assert result.frame_score_normalized is None


def test_detection_tta_rejects_invalid_config_weights() -> None:
    with pytest.raises(ValueError, match="sum to one"):
        DetectionTTAConfig(policy=_policy(), lambda_loc=0.2, lambda_cls=0.2)
