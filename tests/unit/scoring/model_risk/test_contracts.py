from dataclasses import FrozenInstanceError

import pytest

from fleet_miner.domain.enums import PerceptionTask
from fleet_miner.domain.models import DetectionOutput, FrameRecord
from fleet_miner.inference.models import (
    DetectionCapabilities,
    DetectionSuppressionMode,
    SegmentationCapabilities,
)
from fleet_miner.scoring.model_risk.contracts import (
    CalibrationIdentity,
    DenseArray,
    ModelRiskContext,
    ModelRiskIdentity,
    PreNMSDetectionBatch,
    PreNMSInstanceEvidence,
    TTAPolicy,
    TTATransform,
    TTATransformKind,
)


def _identity() -> ModelRiskIdentity:
    return ModelRiskIdentity(
        model_id="model-a",
        model_version="1",
        config_hash="hash-a",
        method_config_version="risk-v1",
    )


def _frame() -> FrameRecord:
    return FrameRecord(
        dataset_id="dataset-a",
        frame_id="frame-a",
        native_id="native-a",
        image_uri="frame-a.jpg",
    )


def test_model_risk_context_reuses_canonical_models_and_is_immutable() -> None:
    context = ModelRiskContext(
        frame=_frame(),
        prediction=DetectionOutput(task_type=PerceptionTask.DETECTION),
        capabilities=DetectionCapabilities(
            suppression_mode=DetectionSuppressionMode.NMS_FREE,
            pre_nms_output_available=False,
            class_probabilities_available=True,
            tta_compatible=True,
        ),
        identity=_identity(),
    )

    assert isinstance(context.frame, FrameRecord)
    assert isinstance(context.prediction, DetectionOutput)
    with pytest.raises(FrozenInstanceError):
        context.identity = _identity()  # type: ignore[misc]


def test_context_rejects_task_mismatch() -> None:
    with pytest.raises(ValueError, match="prediction task"):
        ModelRiskContext(
            frame=_frame(),
            prediction=DetectionOutput(task_type=PerceptionTask.DETECTION),
            capabilities=SegmentationCapabilities(
                pixel_logits_available=True,
                probability_map_available=False,
            ),
            identity=_identity(),
        )


def test_dense_array_validates_shape_values_and_finite_numbers() -> None:
    assert DenseArray(shape=(2, 2), values=(1, 2, 3, 4)).values == (1.0, 2.0, 3.0, 4.0)
    assert DenseArray(shape=(2, 0), values=()).values == ()
    with pytest.raises(ValueError, match="match shape"):
        DenseArray(shape=(2, 2), values=(1.0,))
    with pytest.raises(ValueError, match="must be finite"):
        DenseArray(shape=(1,), values=(float("nan"),))


def test_tta_policy_requires_one_original_and_explicit_photometric_factor() -> None:
    original = TTATransform(TTATransformKind.ORIGINAL)
    flip = TTATransform(TTATransformKind.HORIZONTAL_FLIP)
    brightness = TTATransform(TTATransformKind.BRIGHTNESS, factor=1.1)

    assert TTAPolicy((original, flip, brightness)).transforms[2].factor == 1.1
    with pytest.raises(ValueError, match="exactly one original"):
        TTAPolicy((flip, brightness))
    with pytest.raises((TypeError, ValueError), match="factor"):
        TTATransform(TTATransformKind.CONTRAST)
    with pytest.raises(ValueError, match="must not define factor"):
        TTATransform(TTATransformKind.HORIZONTAL_FLIP, factor=1.0)


def test_pre_nms_evidence_and_calibration_identity_are_strict() -> None:
    evidence = PreNMSInstanceEvidence(instance_index=0, pre_nms_count=7)
    batch = PreNMSDetectionBatch(frame_id="frame-a", evidence=(evidence,))
    calibration = CalibrationIdentity(
        calibration_id="cal-a",
        dataset_id="dataset-a",
        method="lius",
        model=_identity(),
    )

    assert batch.evidence == (evidence,)
    assert calibration.model == _identity()
    with pytest.raises(ValueError, match="pre_nms_count"):
        PreNMSInstanceEvidence(instance_index=0, pre_nms_count=-1)
    with pytest.raises(ValueError, match="calibration_id"):
        CalibrationIdentity(
            calibration_id=" ",
            dataset_id="dataset-a",
            method="lius",
            model=_identity(),
        )
