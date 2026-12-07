from pathlib import Path
from types import SimpleNamespace

import fleet_miner.application.calibration_lifecycle as calibration_lifecycle
from fleet_miner.application.calibration_lifecycle import ProductionCalibrationLifecycleService
from fleet_miner.application.model_verification import ModelVerificationResult
from fleet_miner.domain.enums import DatasetOrganization, DepthType, PerceptionTask
from fleet_miner.domain.models import AnnotationProvenance, ArtifactReference, DatasetPartition, DepthOutput, FrameRecord
from fleet_miner.inference.models import DepthCapabilities
from fleet_miner.scoring.model_risk.calibration import (
    LIUSCalibrationBuilder,
    LIUSCalibrationExample,
    LocalCalibrationRepository,
)


class _Datasets:
    def __init__(self, frames):
        self._frames = frames

    def list_frame_records(self, _dataset_id):
        return self._frames


class _Partitions:
    def __init__(self, partition):
        self._partition = partition

    def get(self, _partition_id):
        return self._partition


def _verification(model_id: str, task: PerceptionTask, method: str, required: bool) -> ModelVerificationResult:
    return ModelVerificationResult(
        verified=True, model_id=model_id, task=task, architecture="fixture", variant="fixture",
        checkpoint_status="ready", checkpoint_kind="local", checkpoint_layout="fixture",
        requested_device="cpu", resolved_device="cpu", declared_capabilities={}, verified_capabilities={},
        uncertainty_method=method, calibration_required=required, verification_version="verify/v1",
        verification_fingerprint="checkpoint-fingerprint", resolved_checkpoint_ref="C:/model.fixture",
    )


def test_lifecycle_inspection_reuses_only_the_exact_g3_artifact(tmp_path: Path) -> None:
    frame = FrameRecord(dataset_id="dataset", frame_id="labeled", native_id="labeled", image_uri="labeled.png", ground_truth_refs={PerceptionTask.DETECTION: ()})
    partition = DatasetPartition(
        perception_task=PerceptionTask.DETECTION, organization=DatasetOrganization.MIXED,
        current_dataset_id="dataset", labeled_frame_ids=("labeled",), unlabeled_frame_ids=("unlabeled",),
        annotation_provenance=AnnotationProvenance(source_kind="test"),
    )
    service = ProductionCalibrationLifecycleService(
        datasets=_Datasets([frame]), partitions=_Partitions(partition), runs=None,
        repository=LocalCalibrationRepository(tmp_path),
    )
    command = SimpleNamespace(
        partition_id=partition.partition_id,
        model=SimpleNamespace(perception_task=PerceptionTask.DETECTION, model_family="YOLO", model_version="v11", model_id="yolo11s", uncertainty_method="lius"),
    )
    verification = _verification("yolo11s", PerceptionTask.DETECTION, "lius", True)
    pending = service.inspect(command, verification)
    assert pending.status == "pending_build"
    assert pending.identity is not None

    artifact = LIUSCalibrationBuilder().fit(
        identity=pending.identity,
        examples=(LIUSCalibrationExample(0, 0.9, 3, 0.8), LIUSCalibrationExample(0, 0.2, 0, 0.1)),
        tau_tp=0.5,
    )
    service._repository.save(artifact)
    ready = service.inspect(command, verification)
    assert ready.status == "ready"
    assert ready.artifact_id == artifact.identity.artifact_id


def test_detr_lifecycle_is_not_required_without_an_artifact(tmp_path: Path) -> None:
    service = ProductionCalibrationLifecycleService(datasets=None, partitions=None, runs=None, repository=LocalCalibrationRepository(tmp_path))
    command = SimpleNamespace(
        model=SimpleNamespace(perception_task=PerceptionTask.DETECTION, model_family="DETR", model_version="detr", model_id="detr-resnet-50", uncertainty_method="tta_detection_disagreement"),
    )
    assert service.inspect(command, _verification("detr-resnet-50", PerceptionTask.DETECTION, "tta_detection_disagreement", False)).status == "not_required"


def test_depth_reference_build_reports_prepare_and_completed_tta_passes(monkeypatch, tmp_path: Path) -> None:
    events = []

    class _Executor:
        def __init__(self, *, progress_callback=None, **_kwargs) -> None:
            self.progress_callback = progress_callback

    class _Adapter:
        def __init__(self, *, executor, **_kwargs) -> None:
            self.executor = executor

        def raw_score(self, context) -> float:
            for pass_index in range(1, 5):
                self.executor.progress_callback(context.frame, pass_index, 4)
            return 0.2

    class _Builder:
        def fit(self, **_kwargs):
            return "artifact"

    monkeypatch.setattr(calibration_lifecycle, "ProductionDepthTTAExecutor", _Executor)
    monkeypatch.setattr(calibration_lifecycle, "DepthTTAUncertaintyAdapter", _Adapter)
    monkeypatch.setattr(calibration_lifecycle, "DepthCalibrationBuilder", _Builder)
    frames = tuple(FrameRecord(dataset_id="dataset", frame_id=f"reference-{index}", native_id=str(index), image_uri="image.png") for index in (1, 2))
    prediction = DepthOutput(
        task_type=PerceptionTask.DEPTH,
        depth_map_ref=ArtifactReference(uri="depth", artifact_type="depth-map"),
        depth_type=DepthType.RELATIVE,
        valid_mask_ref=ArtifactReference(uri="mask", artifact_type="depth-valid-mask"),
        height=1,
        width=1,
    )
    service = ProductionCalibrationLifecycleService(datasets=None, partitions=None, runs=None, repository=LocalCalibrationRepository(tmp_path))

    result = service._build_depth(
        SimpleNamespace(model=SimpleNamespace()), frames,
        SimpleNamespace(
            capabilities=DepthCapabilities(
                depth_types=frozenset({DepthType.RELATIVE}),
                valid_mask_available=True,
                tta_compatible=True,
            ),
            predict=lambda _frame: prediction,
        ),
        progress_callback=lambda **detail: events.append(detail),
    )

    assert result == "artifact"
    assert [(item["substage"], item["current_frame_index"], item.get("substage_completed_units")) for item in events] == [
        ("scoring_reference_depth_prepare", 1, None),
        ("scoring_reference_depth_tta", 1, 0),
        ("scoring_reference_depth_tta", 1, 1),
        ("scoring_reference_depth_tta", 1, 2),
        ("scoring_reference_depth_tta", 1, 3),
        ("scoring_reference_depth_tta", 1, 4),
        ("scoring_reference_depth_prepare", 2, None),
        ("scoring_reference_depth_tta", 2, 0),
        ("scoring_reference_depth_tta", 2, 1),
        ("scoring_reference_depth_tta", 2, 2),
        ("scoring_reference_depth_tta", 2, 3),
        ("scoring_reference_depth_tta", 2, 4),
    ]
    assert all(item["current_frame_total"] == 2 for item in events)
