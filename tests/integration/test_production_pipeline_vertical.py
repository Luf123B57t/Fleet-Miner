"""Offline vertical acceptance for the seven-stage production pipeline."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from fleet_miner.application.bootstrap import build_application_services
from fleet_miner.application.calibration_lifecycle import CalibrationLifecycleResolution
from fleet_miner.application.model_verification import MODEL_VERIFICATION_VERSION, ModelVerificationResult
from fleet_miner.application.ports import (
    CreateRunCommand,
    DatasetIndexCommand,
    EncoderConfigCommand,
    ModelConfigCommand,
    PrivacyConfigCommand,
    QualityConfigCommand,
    SelectionConfigCommand,
    SelectionConstraintsCommand,
    SelectionWeightsCommand,
)
from fleet_miner.application.production_profiles import get_production_profile
from fleet_miner.config import Settings
from fleet_miner.domain.enums import (
    AnnotationResolutionOutcome,
    BBoxFormat,
    BBoxUnit,
    DatasetOrganization,
    DepthType,
    PerceptionTask,
    RunStatus,
    SelectionStrategy,
    UncertaintyStatus,
)
from fleet_miner.domain.identity import assign_prediction_ids
from fleet_miner.domain.models import (
    AnnotationProvenance,
    AnnotationResolutionResult,
    DatasetPartition,
    DetectionOutput,
    FrameRecord,
    PredictionRecord,
)
from fleet_miner.inference.depth import DepthAnythingPerceptionAdapter, _DepthBackendResult
from fleet_miner.inference.detector import _local_image_loader
from fleet_miner.inference.detr import DETRPerceptionAdapter, _DETRDetectionCandidate
from fleet_miner.inference.embedding import EmbeddingExtractor, EncoderMetadata
from fleet_miner.inference.models import DetectionCapabilities, DetectionSuppressionMode
from fleet_miner.inference.segmentation import SegFormerPerceptionAdapter, _SegmentationBackendResult
from fleet_miner.scoring.model_risk.calibration import (
    CalibrationArtifactIdentity,
    DepthCalibrationBuilder,
    LIUSCalibrationBuilder,
    LIUSCalibrationExample,
    LocalCalibrationRepository,
    SegmentationCalibrationBuilder,
)
from fleet_miner.scoring.model_risk.contracts import ModelRiskIdentity
from fleet_miner.scoring.model_risk.production_tta import TTA_POLICY_V1_CONFIG_VERSION
from fleet_miner.scoring.model_risk.segmentation import PixelEntropyCalculator, SegmentationSignalSource
from fleet_miner.scoring.model_risk.segmentation_features import (
    SEG_GMM_ALL_SCHEMA_V1,
    NpyDenseArtifactReader,
    SegmentationGMMAllFeatureExtractor,
)
from fleet_miner.storage.artifacts import PipelineArtifactWriter
from fleet_miner.storage.database import close_database, connect_database
from fleet_miner.storage.repositories import (
    AIOutputRepository,
    DatasetPartitionRepository,
    DatasetRepository,
    RunRepository,
)
from tests.helpers.production_pipeline_fixtures import write_npy_artifact

ENCODER_NAME = "OpenCLIP-ViT-B-32"
ENCODER_VERSION = "v1"
ENCODER_DIMENSION = 512
ENCODER_HASH = "vertical-openclip-config-v1"
MODEL_HASH = "vertical-model-config-v1"


class _EmbeddingBackend:
    metadata = EncoderMetadata(ENCODER_NAME, ENCODER_VERSION, ENCODER_HASH, ENCODER_DIMENSION)

    def encode_batch(self, images):
        vectors = []
        for image in images:
            pixel = image.getpixel((0, 0))
            index = (pixel[0] + pixel[1] * 3 + pixel[2] * 7) % ENCODER_DIMENSION
            magnitude = 0.2 + (index % 5) * 0.15
            vector = [0.0] * ENCODER_DIMENSION
            vector[0] = 1.0
            vector[index] = magnitude
            vector[(index + 97) % ENCODER_DIMENSION] = magnitude / 2
            vectors.append(vector)
        return vectors


@dataclass
class VerticalPerceptionProvider:
    adapter: object

    def resolve(self, _model):
        return self.adapter


class _LegacyCalibrationLifecycle:
    """Keep the pre-G3 vertical fixture on its explicit legacy artifacts."""

    def inspect(self, _command, _verification):
        return CalibrationLifecycleResolution("not_required", None)

    def bind_for_run(self, **_kwargs):
        return CalibrationLifecycleResolution("not_required", None)


class _YOLOPerceptionAdapter:
    task_type = PerceptionTask.DETECTION
    model_id = "yolo11s"
    model_family = "YOLO"
    model_version = "v1"

    def __init__(self, checkpoint_ref: str) -> None:
        self.checkpoint_ref = checkpoint_ref
        self.capabilities = DetectionCapabilities(
            suppression_mode=DetectionSuppressionMode.NMS_BASED,
            pre_nms_output_available=True,
            class_probabilities_available=False,
            tta_compatible=False,
        )
        self.last_pre_nms_proposals = ()

    def predict(self, frame: FrameRecord) -> DetectionOutput:
        prediction = PredictionRecord(
            class_id=0, class_name="car", confidence=0.72,
            bbox=(8.0, 8.0, 40.0, 40.0), bbox_format=BBoxFormat.XYXY,
            bbox_unit=BBoxUnit.PIXEL,
        )
        instances = assign_prediction_ids(
            frame_id=frame.frame_id,
            model_identity=f"YOLO:yolo11s:v1:{self.checkpoint_ref}",
            predictions=(prediction,),
        )
        self.last_pre_nms_proposals = (
            ((8.0, 8.0, 40.0, 40.0), 0.72),
            ((9.0, 9.0, 39.0, 39.0), 0.61),
        )
        return DetectionOutput(task_type=PerceptionTask.DETECTION, instances=list(instances))


class _DETRBackend:
    def predict(self, image: Image.Image):
        brightness = sum(image.getpixel((0, 0))) / (3 * 255)
        car = min(0.9, max(0.1, 0.55 + 0.25 * brightness))
        return (_DETRDetectionCandidate(
            class_id=0, class_name="car", confidence=car,
            bbox_xyxy=(8.0, 8.0, 40.0, 40.0), bbox_unit=BBoxUnit.PIXEL,
            class_probabilities={"car": car, "truck": 1.0 - car},
        ),)


class _SegmentationBackend:
    def __init__(self, refs: tuple[object, object]) -> None:
        self._mask_ref, self._probability_ref = refs

    def predict(self, _image: Image.Image):
        return _SegmentationBackendResult(
            mask_ref=self._mask_ref, logits_ref=None,
            probability_map_ref=self._probability_ref, height=64, width=64,
        )


class _DepthBackend:
    def __init__(self, root: Path) -> None:
        self._root = root

    def predict(self, image: Image.Image):
        brightness = sum(image.getpixel((0, 0))) / (3 * 255)
        grid = np.add.outer(np.arange(64, dtype=np.float32), np.arange(64, dtype=np.float32))
        depth = 1.0 + grid / 128.0 + brightness * (np.arange(64, dtype=np.float32)[None, :] / 80.0)
        stem = self._root / f"depth-{hashlib.sha256(image.tobytes()).hexdigest()}"
        return _DepthBackendResult(
            depth_map_ref=write_npy_artifact(path=stem.with_suffix(".npy"), array=depth, artifact_type="depth-map"),
            depth_type=DepthType.RELATIVE,
            valid_mask_ref=write_npy_artifact(path=stem.with_name(f"{stem.name}-mask.npy"), array=np.ones((64, 64), dtype=np.uint8), artifact_type="depth-valid-mask"),
            height=64, width=64,
        )


def _images(root: Path) -> None:
    root.mkdir()
    for index in range(5):
        array = np.zeros((64, 64, 3), dtype=np.uint8)
        y, x = np.indices((64, 64))
        array[..., 0] = (40 + index * 35 + ((x // 4 + y // 4) % 2) * 130).astype(np.uint8)
        array[..., 1] = (60 + ((x * 5 + y * 3 + index * 17) % 140)).astype(np.uint8)
        array[..., 2] = (80 + ((x * 7 + y * 2 + index * 13) % 120)).astype(np.uint8)
        Image.fromarray(array, "RGB").save(root / f"frame-{index}.png")


def _checkpoint(root: Path, family: str) -> Path:
    root.mkdir()
    if family == "YOLO":
        path = root / "yolo11s.pt"
        path.write_bytes(b"vertical-yolo-placeholder")
        return path
    path = root / family.replace(" ", "-")
    path.mkdir()
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"vertical-transformers-placeholder")
    return path


def _known_memory(path: Path) -> str:
    vector = [0.0] * ENCODER_DIMENSION
    vector[0] = 1.0
    payload = {
        "schema_version": "known-memory/1", "reference_set_id": "vertical-known",
        "reference_set_version": "v1", "encoder_name": ENCODER_NAME,
        "encoder_version": ENCODER_VERSION, "encoder_config_hash": ENCODER_HASH,
        "embedding_dimension": ENCODER_DIMENSION, "dtype": "float32", "normalization": "l2",
        "entries": [{"dataset_id": "known", "frame_id": "known-0", "vector": vector}],
    }
    payload["manifest_hash"] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload["manifest_hash"]


def _version(family: str) -> str:
    return {"YOLO": "v11", "DETR": "detr", "SegFormer": "b0-ade512", "Depth Anything": "v2-small"}[family]


def _model_identity(task: PerceptionTask, family: str, checkpoint: Path) -> CalibrationArtifactIdentity:
    profile = get_production_profile(task, family, _version(family))
    version = TTA_POLICY_V1_CONFIG_VERSION if family == "Depth Anything" else "production-v1"
    return CalibrationArtifactIdentity(
        task=task, dataset_id="vertical-dataset", method=profile.uncertainty_method,
        model=ModelRiskIdentity(profile.model_id, _version(family), MODEL_HASH, version),
        checkpoint_ref=str(checkpoint.resolve()), split_hash="vertical-split-v1",
        calibration_config_version=version,
    )


def _segmentation_calibration_artifacts(root: Path):
    extractor = SegmentationGMMAllFeatureExtractor()
    reader = NpyDenseArtifactReader()
    calculator = PixelEntropyCalculator()
    features = []
    refs = None
    for index, delta in enumerate((0.05, 0.10, 0.15, 0.20, 0.25)):
        y, x = np.indices((64, 64))
        p0 = 0.5 + delta * np.sin((x + index * 3) / 9.0) * np.cos((y + index) / 11.0)
        probabilities = np.stack((p0, 1.0 - p0)).astype(np.float32)
        mask = probabilities.argmax(axis=0).astype(np.int64)
        mask_ref = write_npy_artifact(path=root / f"cal-mask-{index}.npy", array=mask, artifact_type="segmentation-mask")
        probability_ref = write_npy_artifact(path=root / f"cal-prob-{index}.npy", array=probabilities, artifact_type="segmentation-probabilities")
        entropy = calculator.compute(reader.read(probability_ref), source=SegmentationSignalSource.PROBABILITIES, class_axis=0, probability_tolerance=1e-5)
        features.append(extractor.extract_with_context(entropy, reader.read(mask_ref)))
        if refs is None:
            refs = (mask_ref, probability_ref)
    assert refs is not None
    return refs[0], refs[1], tuple(features)


def _calibration(root: Path, task: PerceptionTask, family: str, checkpoint: Path):
    repository = LocalCalibrationRepository(root / "model-risk")
    identity = _model_identity(task, family, checkpoint)
    if family == "YOLO":
        repository.save(LIUSCalibrationBuilder().fit(
            identity=identity,
            examples=(LIUSCalibrationExample(0, 0.85, 3, 0.9), LIUSCalibrationExample(0, 0.25, 0, 0.1)),
            tau_tp=0.5,
        ))
        return None
    if family == "SegFormer":
        mask_ref, probability_ref, features = _segmentation_calibration_artifacts(root / "dense")
        repository.save(SegmentationCalibrationBuilder().fit(identity=identity, features=features))
        return mask_ref, probability_ref
    if family == "Depth Anything":
        repository.save(DepthCalibrationBuilder().fit(identity=identity, raw_scores=(0.01, 0.05, 0.10, 0.20)))
    return None


def _adapter(task: PerceptionTask, family: str, checkpoint: Path, root: Path, dense_refs):
    profile = get_production_profile(task, family, _version(family))
    if family == "YOLO":
        return _YOLOPerceptionAdapter(str(checkpoint))
    if family == "DETR":
        return DETRPerceptionAdapter(
            model_id=profile.model_id, model_family="DETR", model_version=_version(family), checkpoint_ref=str(checkpoint),
            class_probabilities_available=True, tta_compatible=True, backend_factory=lambda _: _DETRBackend(),
            image_loader=_local_image_loader, assign_prediction_ids_enabled=True,
        )
    if family == "SegFormer":
        return SegFormerPerceptionAdapter(
            model_id=profile.model_id, model_version=_version(family), checkpoint_ref=str(checkpoint),
            pixel_logits_available=False, probability_map_available=True,
            backend_factory=lambda _: _SegmentationBackend(dense_refs), image_loader=_local_image_loader,
        )
    return DepthAnythingPerceptionAdapter(
        model_id=profile.model_id, model_version=_version(family), checkpoint_ref=str(checkpoint),
        depth_types=frozenset({DepthType.RELATIVE}), valid_mask_available=True, tta_compatible=True,
        backend_factory=lambda _: _DepthBackend(root / "depth"), image_loader=_local_image_loader,
    )


def _command(dataset_id: str, task: PerceptionTask, family: str, checkpoint: Path, manifest: Path) -> CreateRunCommand:
    version = _version(family)
    profile = get_production_profile(task, family, version)
    config_hash = MODEL_HASH
    return CreateRunCommand(
        name=f"vertical-{family}", dataset_id=dataset_id,
        model=ModelConfigCommand(version, "CPU", 1, task, profile.model_id, family, str(checkpoint.resolve()), config_hash, uncertainty_method=profile.uncertainty_method),
        encoder=EncoderConfigCommand(ENCODER_NAME, ENCODER_VERSION, ENCODER_DIMENSION, True),
        quality=QualityConfigCommand(blur_threshold=0.0, min_brightness=0.0, max_brightness=1.0),
        privacy=PrivacyConfigCommand(mode="PUBLIC_DATA", fail_closed=True),
        selection=SelectionConfigCommand(SelectionStrategy.HYBRID, 2, 42, "hybrid-v1", SelectionWeightsCommand(0.5, 0.3, 0.2, 0.0), SelectionConstraintsCommand(cosine_duplicate_threshold=0.9999)),
        reference_set_ref=str(manifest), reference_set_hash=None,
    )


class _FixtureModelVerificationService:
    """Test-only verification seam for injected, non-checkpoint-backed adapters."""

    def require_verified_model_config(self, model: ModelConfigCommand) -> ModelVerificationResult:
        profile = get_production_profile(model.perception_task, model.model_family, model.model_version)
        return ModelVerificationResult(
            verified=True, model_id=model.model_id, task=profile.task, architecture=profile.architecture,
            variant=profile.variant, checkpoint_status="verified", checkpoint_kind=profile.checkpoint_kind,
            checkpoint_layout=profile.checkpoint_layout, requested_device="CPU", resolved_device="cpu",
            declared_capabilities=dict(profile.declared_capabilities), verified_capabilities={"fixture": True},
            uncertainty_method=profile.uncertainty_method, calibration_required=profile.calibration_required,
            verification_version=MODEL_VERIFICATION_VERSION, verification_fingerprint="fixture-checkpoint",
            resolved_checkpoint_ref=model.checkpoint_ref,
        )


def _run_vertical(tmp_path: Path, task: PerceptionTask, family: str, expected_method: str):
    images = tmp_path / "images"
    _images(images)
    checkpoint = _checkpoint(tmp_path / "checkpoints", family)
    calibration_root = tmp_path / "calibration"
    dense_refs = _calibration(calibration_root, task, family, checkpoint)
    manifest = tmp_path / "known-memory.json"
    manifest_hash = _known_memory(manifest)
    embedding_checkpoint = tmp_path / "embedding.bin"
    embedding_checkpoint.write_bytes(b"vertical-embedding-placeholder")
    settings = Settings(
        database_url=f"sqlite:///{(tmp_path / 'fleet.db').as_posix()}",
        artifact_dir=str(tmp_path / "artifacts"),
        calibration_dir=str(calibration_root),
        embedding_checkpoint_ref=str(embedding_checkpoint),
        device="cpu",
    )
    adapter = _adapter(task, family, checkpoint, tmp_path, dense_refs)
    services = build_application_services(settings, stage_overrides={"embedding_extractor": EmbeddingExtractor(_EmbeddingBackend()), "perception_provider": VerticalPerceptionProvider(adapter), "model_verification_service": _FixtureModelVerificationService(), "calibration_lifecycle_service": _LegacyCalibrationLifecycle()})
    try:
        indexed = services.ingestion_service.index_dataset(DatasetIndexCommand("vertical-dataset", str(images), "FOLDER", "front", "fleet-miner-dataset/1"), "vertical")
        command = _command(indexed.dataset.dataset_id, task, family, checkpoint, manifest)
        connection = connect_database(tmp_path / "fleet.db")
        try:
            datasets = DatasetRepository(connection)
            frames = datasets.list_frame_records(indexed.dataset.dataset_id)
            for frame in frames[:3]:
                datasets.apply_resolved_ground_truth(indexed.dataset.dataset_id, frame.frame_id, task, ())
            partition = DatasetPartition(
                perception_task=task,
                organization=DatasetOrganization.MIXED,
                current_dataset_id=indexed.dataset.dataset_id,
                labeled_frame_ids=tuple(frame.frame_id for frame in frames[:3]),
                unlabeled_frame_ids=tuple(frame.frame_id for frame in frames[3:]),
                annotation_provenance=AnnotationProvenance(source_kind="test"),
            )
            DatasetPartitionRepository(connection).save(
                partition,
                annotation_config={"source_type": "test"},
                production_eligible=True,
                evidence={
                    frame.frame_id: AnnotationResolutionResult(
                        outcome=AnnotationResolutionOutcome.VALID,
                        ground_truth_refs=(),
                        provenance=AnnotationProvenance(source_kind="test"),
                    )
                    for frame in frames[:3]
                },
            )
        finally:
            close_database(connection)
        command = replace(command, partition_id=partition.partition_id)
        run_id = f"vertical-{family.lower().replace(' ', '-')}"
        services.run_service.create_run(command, "vertical", run_id=run_id)
        locked = services.run_service.get_run_command(run_id, "vertical")
        assert command.reference_set_hash is None
        assert locked.reference_set_hash == manifest_hash
        if family == "YOLO":
            assert command.model.config_hash == MODEL_HASH
            assert locked.model.config_hash == MODEL_HASH
        services.run_service.start_run(run_id, "vertical", "start")
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            snapshot = services.run_service.get_run_status(run_id, "vertical")
            if snapshot.state in {RunStatus.COMPLETED, RunStatus.FAILED}:
                break
            time.sleep(0.05)
        assert snapshot.state is RunStatus.COMPLETED, snapshot.last_error
        connection = connect_database(tmp_path / "fleet.db")
        try:
            run_repository = RunRepository(connection)
            assert run_repository.get_run(run_id)["status"] == "COMPLETED"
            checkpoint_state = services.run_service.get_run_status(run_id, "vertical")
            assert checkpoint_state.state is RunStatus.COMPLETED
            assert tuple(stage.value for stage in services.run_service._repository.get(run_id).completed_stages) == (
                "INGESTION", "QUALITY", "PERCEPTION", "EMBEDDING", "SCORING", "SELECTION", "PERSISTENCE",
            )
            selected = AIOutputRepository(connection).list_selected_outputs(run_id)
            assert len(selected) == 2
            if family == "YOLO":
                assert run_repository.get_perception_config(run_id)["config_hash"] == MODEL_HASH
            for record in selected:
                assert record["perception_output"]["task_type"] == task.value
                assert record["uncertainty_result"]["method"] == expected_method
                assert record["uncertainty_result"]["status"] == UncertaintyStatus.OK.value
                assert record["scores"]["novelty"] is not None and record["scores"]["rarity"] is not None
                assert math.isfinite(record["scores"]["base_priority_score"])
                assert math.isfinite(record["selection"]["final_score"])
                if family == "YOLO":
                    assert record["provenance"]["config_hash"] == MODEL_HASH
                    assert record["uncertainty_result"]["config_hash"] == MODEL_HASH
            writer = PipelineArtifactWriter(Path(settings.artifact_dir) / "pipeline")
            verified = writer.verify_artifact_pair(*writer.artifact_paths(run_id, locked.schema_version), expected_records=selected, expected_run_id=run_id, expected_config_version=locked.schema_version)
            assert verified.semantic_records_validated
            return selected
        finally:
            close_database(connection)
    finally:
        services.dispatcher.shutdown()


def test_vertical_yolo_executes_real_lius(tmp_path: Path) -> None:
    selected = _run_vertical(tmp_path, PerceptionTask.DETECTION, "YOLO", "lius")
    result = selected[0]["uncertainty_result"]
    assert result["components"]["calibration_id"]
    assert result["instance_scores"][0]["pre_nms_count"] >= 1


def test_vertical_yolo_without_matching_calibration_is_g3_work(tmp_path: Path) -> None:
    images = tmp_path / "images"
    _images(images)
    checkpoint = _checkpoint(tmp_path / "checkpoints", "YOLO")
    calibration_root = tmp_path / "calibration"
    manifest = tmp_path / "known-memory.json"
    _known_memory(manifest)
    embedding_checkpoint = tmp_path / "embedding.bin"
    embedding_checkpoint.write_bytes(b"vertical-embedding-placeholder")
    settings = Settings(
        database_url=f"sqlite:///{(tmp_path / 'fleet.db').as_posix()}",
        artifact_dir=str(tmp_path / "artifacts"),
        calibration_dir=str(calibration_root),
        embedding_checkpoint_ref=str(embedding_checkpoint),
        device="cpu",
    )
    services = build_application_services(
        settings,
        stage_overrides={"embedding_extractor": EmbeddingExtractor(_EmbeddingBackend()), "model_verification_service": _FixtureModelVerificationService()},
    )
    try:
        indexed = services.ingestion_service.index_dataset(
            DatasetIndexCommand("vertical-dataset", str(images), "FOLDER", "front", "fleet-miner-dataset/1"),
            "vertical",
        )
        connection = connect_database(tmp_path / "fleet.db")
        try:
            datasets = DatasetRepository(connection)
            frames = datasets.list_frame_records(indexed.dataset.dataset_id)
            for frame in frames[:3]:
                datasets.apply_resolved_ground_truth(indexed.dataset.dataset_id, frame.frame_id, PerceptionTask.DETECTION, ())
            partition = DatasetPartition(
                perception_task=PerceptionTask.DETECTION,
                organization=DatasetOrganization.MIXED,
                current_dataset_id=indexed.dataset.dataset_id,
                labeled_frame_ids=tuple(frame.frame_id for frame in frames[:3]),
                unlabeled_frame_ids=tuple(frame.frame_id for frame in frames[3:]),
                annotation_provenance=AnnotationProvenance(source_kind="test"),
            )
            DatasetPartitionRepository(connection).save(
                partition,
                annotation_config={"source_type": "test"},
                production_eligible=True,
                evidence={},
            )
        finally:
            close_database(connection)
        run = services.run_service.create_run(
            replace(_command(indexed.dataset.dataset_id, PerceptionTask.DETECTION, "YOLO", checkpoint, manifest), partition_id=partition.partition_id),
            "vertical",
            run_id="vertical-yolo-no-calibration",
        )
        assert run.run_id == "vertical-yolo-no-calibration"
    finally:
        services.dispatcher.shutdown()


def test_vertical_detr_executes_real_tta_detection_disagreement(tmp_path: Path) -> None:
    selected = _run_vertical(tmp_path, PerceptionTask.DETECTION, "DETR", "tta_detection_disagreement")
    result = selected[0]["uncertainty_result"]
    assert result["components"]["tta_passes"] == 4
    assert result["frame_score_raw"] > 0


def test_vertical_segformer_executes_real_pixel_entropy_gmm_all(tmp_path: Path) -> None:
    selected = _run_vertical(tmp_path, PerceptionTask.SEGMENTATION, "SegFormer", "pixel_entropy_gmm_all")
    result = selected[0]["uncertainty_result"]
    assert result["components"]["feature_count"] == 16
    assert result["components"]["entropy_pixel_count"] == 4096
    assert result["components"]["calibration_id"]
    assert selected[0]["perception_output"]["probability_map_ref"]["format"] == "npy"
    assert SEG_GMM_ALL_SCHEMA_V1 == "SEG_GMM_ALL_SCHEMA_V1"


def test_vertical_depth_executes_real_tta_relative_disagreement(tmp_path: Path) -> None:
    selected = _run_vertical(tmp_path, PerceptionTask.DEPTH, "Depth Anything", "tta_relative_disagreement")
    result = selected[0]["uncertainty_result"]
    assert result["method_config_version"] == TTA_POLICY_V1_CONFIG_VERSION
    assert result["components"]["calibration_id"]
    assert result["status"] == UncertaintyStatus.OK.value
    assert result["frame_score_raw"] > 0
    assert selected[0]["perception_output"]["depth_map_ref"]["format"] == "npy"
    assert selected[0]["perception_output"]["valid_mask_ref"]["format"] == "npy"
