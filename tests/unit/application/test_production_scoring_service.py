from types import SimpleNamespace

import pytest

from fleet_miner.application.orchestrator import ModelRiskUnavailableError, OrchestrationStage, PipelineContext
from fleet_miner.application.ports import (
    CreateRunCommand,
    EncoderConfigCommand,
    ModelConfigCommand,
    PrivacyConfigCommand,
    QualityConfigCommand,
    SelectionConfigCommand,
    SelectionConstraintsCommand,
    SelectionWeightsCommand,
)
from fleet_miner.application.production_services import ProductionScoringService, is_lius_class_calibration_gap
from fleet_miner.domain.enums import PerceptionTask, SelectionStrategy, UncertaintyStatus
from fleet_miner.domain.models import DetectionOutput, FrameRecord, UncertaintyResult
from fleet_miner.inference.embedding import EmbeddingResult, EncoderMetadata
from fleet_miner.inference.models import DetectionCapabilities, DetectionSuppressionMode


class _UncertaintyAdapter:
    config_version = "test-v1"
    method = "lius"

    def estimate(self, _context: object) -> UncertaintyResult:
        return UncertaintyResult(
            task_type=PerceptionTask.DETECTION,
            method="test-risk",
            status=UncertaintyStatus.OK,
            frame_score_raw=0.4,
            frame_score_normalized=0.4,
        )


class _UncertaintyResolver:
    def resolve(self, **_kwargs: object) -> _UncertaintyAdapter:
        return _UncertaintyAdapter()


class _FixedUncertaintyAdapter:
    config_version = "test-v1"

    def __init__(self, result: UncertaintyResult) -> None:
        self._result = result

    def estimate(self, _context: object) -> UncertaintyResult:
        return self._result


class _FixedUncertaintyResolver:
    def __init__(self, result: UncertaintyResult) -> None:
        self._result = result

    def resolve(self, **_kwargs: object) -> _FixedUncertaintyAdapter:
        return _FixedUncertaintyAdapter(self._result)


class _ProgressRecorder:
    def __init__(self) -> None:
        self.events: list[tuple[str, object]] = []

    def set_substage(self, substage: str, **_kwargs: object) -> None:
        self.events.append(("substage", substage))

    def advance(self, completed_units: int, **_kwargs: object) -> None:
        self.events.append(("advance", completed_units))

    def complete(self) -> None:
        self.events.append(("complete", None))


class _LifecycleProgressSource:
    def bind_for_run(self, *, progress_callback=None, **_kwargs: object):
        assert progress_callback is not None
        progress_callback(
            substage="scoring_reference_detection",
            current_frame_id="reference-1",
            current_frame_index=1,
            current_frame_total=3,
        )
        return None


def test_u_only_scoring_does_not_require_rarity_normalizer() -> None:
    frame = FrameRecord(dataset_id="dataset", frame_id="frame", native_id="frame", image_uri="memory://frame")
    command = CreateRunCommand(
        name="U only",
        dataset_id="dataset",
        model=ModelConfigCommand(
            model_version="v11", device="CPU", batch_size=1,
            perception_task=PerceptionTask.DETECTION, model_id="yolo11s", model_family="YOLO",
        ),
        encoder=EncoderConfigCommand("encoder", "v1", 2, True),
        quality=QualityConfigCommand(),
        privacy=PrivacyConfigCommand(mode="PUBLIC_DATA", fail_closed=True),
        selection=SelectionConfigCommand(
            strategy=SelectionStrategy.HYBRID, top_k=1, seed=1, config_version="test-v1",
            weights=SelectionWeightsCommand(uncertainty=1, novelty=0, rarity=0, quality=0),
            constraints=SelectionConstraintsCommand(),
        ),
    )
    embedding = EmbeddingResult(
        dataset_id="dataset", frame_id="frame", vector=(1.0, 0.0),
        metadata=EncoderMetadata("encoder", "v1", "config", expected_dimension=2),
    )
    progress = _ProgressRecorder()
    context = PipelineContext(
        "run",
        command,
        SimpleNamespace(
            capabilities=DetectionCapabilities(
                suppression_mode=DetectionSuppressionMode.NMS_BASED,
                pre_nms_output_available=True,
                class_probabilities_available=False,
                tta_compatible=False,
            )
        ),
        {},
        progress,
    )

    result = ProductionScoringService(
        uncertainty_resolver=_UncertaintyResolver(),
        calibration_lifecycle_service=_LifecycleProgressSource(),
    )(
        context,
        (frame,),
        {
            OrchestrationStage.PERCEPTION: {"predictions": {"frame": DetectionOutput(task_type=PerceptionTask.DETECTION, instances=[])}},
            OrchestrationStage.EMBEDDING: {"embeddings": {"frame": embedding}},
        },
        known_memory=None,
    )

    assert result.frames[0].rarity is None
    assert progress.events == [
        ("substage", "scoring_reference_detection"),
        ("substage", "scoring_detection_lius"),
        ("advance", 1),
        ("complete", None),
    ]


def test_lius_gap_classifier_is_narrow() -> None:
    gap = UncertaintyResult(
        task_type=PerceptionTask.DETECTION, method="lius", status=UncertaintyStatus.UNCALIBRATED,
        components={"diagnostic_code": "lius_class_calibration_unavailable", "missing_class_id": 23},
    )
    assert is_lius_class_calibration_gap(gap) is True
    assert is_lius_class_calibration_gap(gap.model_copy(update={"method": "test-risk"})) is False


@pytest.mark.parametrize(
    ("status", "components", "code", "retryable"),
    [
        (UncertaintyStatus.UNCALIBRATED, {"diagnostic_code": "calibration_unavailable"}, "MODEL_RISK_UNCALIBRATED", False),
        (UncertaintyStatus.UNSUPPORTED, {"diagnostic_code": "unsupported"}, "MODEL_RISK_UNSUPPORTED", False),
        (UncertaintyStatus.ERROR, {"diagnostic_code": "runtime_error"}, "MODEL_RISK_EXECUTION_ERROR", True),
    ],
)
def test_required_u_preserves_model_risk_failure_truth(status, components, code, retryable) -> None:
    frame = FrameRecord(dataset_id="dataset", frame_id="frame", native_id="frame", image_uri="memory://frame")
    command = CreateRunCommand(
        name="required U", dataset_id="dataset",
        model=ModelConfigCommand(model_version="v11", device="CPU", batch_size=1, perception_task=PerceptionTask.DETECTION, model_id="yolo11s", model_family="YOLO"),
        encoder=EncoderConfigCommand("encoder", "v1", 2, True), quality=QualityConfigCommand(),
        privacy=PrivacyConfigCommand(mode="PUBLIC_DATA", fail_closed=True),
        selection=SelectionConfigCommand(strategy=SelectionStrategy.HYBRID, top_k=1, seed=1, config_version="test-v1", weights=SelectionWeightsCommand(uncertainty=1, novelty=0, rarity=0, quality=0), constraints=SelectionConstraintsCommand()),
    )
    embedding = EmbeddingResult(dataset_id="dataset", frame_id="frame", vector=(1.0, 0.0), metadata=EncoderMetadata("encoder", "v1", "config", expected_dimension=2))
    context = PipelineContext("run", command, SimpleNamespace(capabilities=DetectionCapabilities(DetectionSuppressionMode.NMS_BASED, True, False, False)), {})
    risk = UncertaintyResult(task_type=PerceptionTask.DETECTION, method="test-risk", status=status, components=components)

    with pytest.raises(ModelRiskUnavailableError) as error:
        ProductionScoringService(uncertainty_resolver=_FixedUncertaintyResolver(risk))(
            context,
            (frame,),
            {OrchestrationStage.PERCEPTION: {"predictions": {"frame": DetectionOutput(task_type=PerceptionTask.DETECTION, instances=[])}}, OrchestrationStage.EMBEDDING: {"embeddings": {"frame": embedding}}},
            known_memory=None,
        )

    assert error.value.failure_code == code
    assert error.value.retryable is retryable
