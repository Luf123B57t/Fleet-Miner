"""G3 lifecycle orchestration for immutable model-risk calibration artifacts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from fleet_miner.application.model_verification import ModelVerificationResult
from fleet_miner.application.production_profiles import validate_production_profile
from fleet_miner.data.annotations.yolo_txt import parse_yolo_detection_rows
from fleet_miner.domain.enums import PerceptionTask
from fleet_miner.domain.models import DepthOutput, DetectionOutput, FrameRecord, SegmentationOutput
from fleet_miner.inference.detector import _local_image_loader
from fleet_miner.scoring.model_risk.calibration import (
    CalibrationArtifact,
    CalibrationArtifactError,
    CalibrationArtifactIdentity,
    CalibrationService,
    DepthCalibrationBuilder,
    FrozenCalibrationProviders,
    LIUSCalibrationBuilder,
    LIUSCalibrationExample,
    LocalCalibrationRepository,
    SegmentationCalibrationBuilder,
)
from fleet_miner.scoring.model_risk.contracts import ModelRiskContext, ModelRiskIdentity
from fleet_miner.scoring.model_risk.depth import DepthTTAConfig, DepthTTAUncertaintyAdapter
from fleet_miner.scoring.model_risk.pre_nms import PreNMSConfig, associate_pre_nms_counts
from fleet_miner.scoring.model_risk.production_tta import ProductionDepthTTAExecutor
from fleet_miner.scoring.model_risk.segmentation import PixelEntropyCalculator, SegmentationSignalSource
from fleet_miner.scoring.model_risk.segmentation_features import (
    NpyDenseArtifactReader,
    SegmentationGMMAllFeatureExtractor,
)


class CalibrationLifecycleError(ValueError):
    """A structured failure in the G3 artifact lifecycle."""


ProgressCallback = Callable[..., None]


@dataclass(frozen=True, slots=True)
class CalibrationLifecycleResolution:
    status: str
    identity: CalibrationArtifactIdentity | None
    artifact: CalibrationArtifact | None = None
    blocker_reason: str | None = None

    @property
    def artifact_id(self) -> str | None:
        return None if self.artifact is None else self.artifact.identity.artifact_id

    @property
    def provider(self) -> FrozenCalibrationProviders | None:
        return None if self.artifact is None else FrozenCalibrationProviders(self.artifact)


class ProductionCalibrationLifecycleService:
    """Read-only inspection plus start-time L preparation for G3 production runs."""

    def __init__(self, *, datasets, partitions, runs, repository: LocalCalibrationRepository) -> None:
        self._datasets = datasets
        self._partitions = partitions
        self._runs = runs
        self._repository = repository
        self._service = CalibrationService(repository)

    def inspect(
        self, command, verification: ModelVerificationResult
    ) -> CalibrationLifecycleResolution:
        profile = validate_production_profile(
            task=command.model.perception_task,
            model_family=command.model.model_family,
            model_version=command.model.model_version,
            model_id=command.model.model_id,
            declared_uncertainty_method=command.model.uncertainty_method,
        )
        if not verification.verified:
            return CalibrationLifecycleResolution("blocked", None, blocker_reason="model verification is not valid")
        if profile.calibration_required is False:
            return CalibrationLifecycleResolution("not_required", None)
        try:
            identity = self._expected_identity(command, verification)
            artifact = self._repository.load(identity)
        except (CalibrationArtifactError, CalibrationLifecycleError, ValueError) as error:
            return CalibrationLifecycleResolution("blocked", None, blocker_reason=str(error))
        if artifact is None:
            return CalibrationLifecycleResolution("pending_build", identity)
        return CalibrationLifecycleResolution("ready", identity, artifact)

    def bind_for_run(self, *, run_id: str, command, perception, progress_callback: ProgressCallback | None = None) -> CalibrationLifecycleResolution:
        row = self._runs.get_perception_config(run_id)
        if row is None:
            raise CalibrationLifecycleError("run verification snapshot is unavailable")
        status = row["calibration_status"]
        if status == "not_required":
            return CalibrationLifecycleResolution("not_required", None)
        identity = _identity_from_json(row["calibration_identity_json"])
        if status == "ready":
            artifact = self._repository.load(identity)
            if artifact is None:
                raise CalibrationLifecycleError("recorded ready calibration artifact is missing")
            if row["calibration_artifact_id"] != artifact.identity.artifact_id:
                raise CalibrationLifecycleError("recorded calibration artifact identity does not match")
            return CalibrationLifecycleResolution("ready", identity, artifact)
        if status != "pending_build":
            raise CalibrationLifecycleError(f"run calibration lifecycle is unavailable: {status!r}")
        try:
            artifact = self._build(command, identity, perception, progress_callback=progress_callback)
            self._service.save(artifact, split_manifest=self._split_manifest(command, identity))
            self._runs.update_calibration_lifecycle(
                run_id,
                status="ready",
                artifact_id=artifact.identity.artifact_id,
            )
            return CalibrationLifecycleResolution("ready", identity, artifact)
        except Exception as error:
            self._runs.update_calibration_lifecycle(run_id, status="failed", artifact_id=None)
            if isinstance(error, CalibrationLifecycleError):
                raise
            raise CalibrationLifecycleError(str(error) or type(error).__name__) from error

    def _expected_identity(self, command, verification: ModelVerificationResult) -> CalibrationArtifactIdentity:
        partition, labeled_dataset_id, frames = self._labeled_frames(command)
        if not verification.verification_fingerprint or not verification.resolved_checkpoint_ref:
            raise CalibrationLifecycleError("verified checkpoint fingerprint/reference is unavailable")
        method = verification.uncertainty_method
        if not method:
            raise CalibrationLifecycleError("verified model-risk method is unavailable")
        method_version = (
            "tta-policy-v1-original-flip-brightness-1.1-contrast-1.1"
            if method == "tta_relative_disagreement"
            else "production-v1"
        )
        base = CalibrationArtifactIdentity(
            task=command.model.perception_task,
            dataset_id=labeled_dataset_id,
            method=method,
            model=ModelRiskIdentity(
                command.model.model_id,
                command.model.model_version,
                _verified_model_config_hash(verification),
                method_version,
            ),
            checkpoint_ref=verification.resolved_checkpoint_ref,
            checkpoint_fingerprint=verification.verification_fingerprint,
            split_hash=_labeled_source_hash(labeled_dataset_id, command.model.perception_task, frames),
            calibration_config_version=method_version,
        )
        if method == "lius":
            return LIUSCalibrationBuilder.expected_identity(base)
        if method == "pixel_entropy_gmm_all":
            return base.with_fit_parameters(SegmentationCalibrationBuilder.fit_parameters())
        if method == "tta_relative_disagreement":
            return DepthCalibrationBuilder.expected_identity(base)
        raise CalibrationLifecycleError(f"unsupported calibration method: {method}")

    def _labeled_frames(self, command) -> tuple[Any, str, tuple[FrameRecord, ...]]:
        if not command.partition_id:
            raise CalibrationLifecycleError("DatasetPartition is required")
        partition = self._partitions.get(command.partition_id)
        if partition is None:
            raise CalibrationLifecycleError("DatasetPartition is unavailable")
        dataset_id = partition.labeled_source_dataset_id or partition.current_dataset_id
        available = {item.frame_id: item for item in self._datasets.list_frame_records(dataset_id)}
        try:
            frames = tuple(available[frame_id] for frame_id in partition.labeled_frame_ids)
        except KeyError as error:
            raise CalibrationLifecycleError("DatasetPartition references an unavailable L frame") from error
        if any(command.model.perception_task not in (frame.ground_truth_refs or {}) for frame in frames):
            raise CalibrationLifecycleError("L frames lack canonical ground truth")
        return partition, dataset_id, frames

    def _split_manifest(self, command, identity: CalibrationArtifactIdentity) -> dict[str, object]:
        partition, _, _ = self._labeled_frames(command)
        return {
            "dataset_id": identity.dataset_id,
            "split_hash": identity.split_hash,
            "partition_id": partition.partition_id,
            "partition_hash": partition.partition_hash,
            "labeled_frame_ids": list(partition.labeled_frame_ids),
        }

    def _build(self, command, identity: CalibrationArtifactIdentity, perception, *, progress_callback: ProgressCallback | None = None) -> CalibrationArtifact:
        _, _, frames = self._labeled_frames(command)
        frames = self._runtime_frames(frames)
        if identity.method == "lius":
            return self._build_lius(identity, frames, perception, progress_callback=progress_callback)
        if identity.method == "pixel_entropy_gmm_all":
            return self._build_segmentation(identity, frames, perception, progress_callback=progress_callback)
        if identity.method == "tta_relative_disagreement":
            return self._build_depth(identity, frames, perception, progress_callback=progress_callback)
        raise CalibrationLifecycleError(f"unsupported calibration method: {identity.method}")

    def _runtime_frames(self, frames: tuple[FrameRecord, ...]) -> tuple[FrameRecord, ...]:
        roots: dict[str, Path] = {}
        resolved: list[FrameRecord] = []
        for frame in frames:
            path = Path(frame.image_uri).expanduser()
            if not path.is_absolute():
                root = roots.get(frame.dataset_id)
                if root is None:
                    dataset = self._datasets.get_dataset(frame.dataset_id)
                    if dataset is None:
                        raise CalibrationLifecycleError("labeled dataset is unavailable")
                    root = Path(str(dataset["source_uri"])).expanduser().resolve()
                    roots[frame.dataset_id] = root
                path = (root / path).resolve()
            resolved.append(frame.model_copy(update={"image_uri": str(path)}))
        return tuple(resolved)

    def _build_lius(self, identity, frames, perception, *, progress_callback: ProgressCallback | None = None) -> CalibrationArtifact:
        if not getattr(perception.capabilities, "pre_nms_output_available", False):
            raise CalibrationLifecycleError("LIUS requires verified pre-NMS evidence")
        examples: list[LIUSCalibrationExample] = []
        for frame_index, frame in enumerate(frames, start=1):
            _report_progress(
                progress_callback, "scoring_reference_detection", frame,
                frame_index=frame_index, frame_total=len(frames),
            )
            prediction = perception.predict(frame)
            if not isinstance(prediction, DetectionOutput):
                raise CalibrationLifecycleError("LIUS calibration did not receive DetectionOutput")
            proposals = tuple(getattr(perception, "last_pre_nms_proposals", ()))
            if prediction.instances and not proposals:
                raise CalibrationLifecycleError("LIUS calibration is missing pre-NMS evidence")
            ground_truth = _detection_ground_truth(frame)
            counts = associate_pre_nms_counts(
                proposals, [item.bbox for item in prediction.instances], PreNMSConfig()
            )
            for item, count in zip(prediction.instances, counts, strict=True):
                examples.append(
                    LIUSCalibrationExample(
                        item.class_id,
                        item.confidence,
                        count,
                        _best_iou(item.bbox, item.class_id, ground_truth),
                    )
                )
        artifact = LIUSCalibrationBuilder().fit(identity=identity, examples=tuple(examples), tau_tp=0.5)
        if not artifact.payload.get("classes"):
            raise CalibrationLifecycleError("LIUS L evidence has no class with required TP/FP support")
        return artifact

    def _build_segmentation(self, identity, frames, perception, *, progress_callback: ProgressCallback | None = None) -> CalibrationArtifact:
        reader = NpyDenseArtifactReader()
        entropy = PixelEntropyCalculator()
        extractor = SegmentationGMMAllFeatureExtractor()
        features = []
        for frame_index, frame in enumerate(frames, start=1):
            _report_progress(
                progress_callback, "scoring_reference_segmentation", frame,
                frame_index=frame_index, frame_total=len(frames),
            )
            prediction = perception.predict(frame)
            if not isinstance(prediction, SegmentationOutput) or prediction.probability_map_ref is None:
                raise CalibrationLifecycleError("SegFormer calibration requires probability-map output")
            dense = reader.read_numpy(prediction.probability_map_ref)
            entropy_map = entropy.compute_numpy(
                dense, source=SegmentationSignalSource.PROBABILITIES, class_axis=0, probability_tolerance=1e-5
            )
            mask = reader.read_numpy(prediction.mask_ref)
            features.append(extractor.extract_numpy_with_context(entropy_map, mask))
        return SegmentationCalibrationBuilder().fit(identity=identity, features=tuple(features))

    def _build_depth(self, identity, frames, perception, *, progress_callback: ProgressCallback | None = None) -> CalibrationArtifact:
        from fleet_miner.application.production_services import _default_tta_policy

        current_frame: dict[str, object] = {}

        def tta_progress(frame, pass_index: int, total_passes: int) -> None:
            _report_progress(
                progress_callback, "scoring_reference_depth_tta", frame,
                frame_index=int(current_frame["index"]), frame_total=int(current_frame["total"]),
                substage_completed_units=pass_index, substage_total_units=total_passes,
            )

        adapter = DepthTTAUncertaintyAdapter(
            config=DepthTTAConfig(policy=_default_tta_policy()),
            executor=ProductionDepthTTAExecutor(
                adapter=perception, image_loader=_local_image_loader,
                progress_callback=tta_progress if progress_callback is not None else None,
            ),
            reader=NpyDenseArtifactReader(),
            calibration=None,
            ecdf_provider=None,
        )
        scores = []
        for frame_index, frame in enumerate(frames, start=1):
            _report_progress(
                progress_callback, "scoring_reference_depth_prepare", frame,
                frame_index=frame_index, frame_total=len(frames),
            )
            prediction = perception.predict(frame)
            if not isinstance(prediction, DepthOutput):
                raise CalibrationLifecycleError("depth calibration did not receive DepthOutput")
            current_frame.update(index=frame_index, total=len(frames))
            _report_progress(
                progress_callback, "scoring_reference_depth_tta", frame,
                frame_index=frame_index, frame_total=len(frames),
                substage_completed_units=0, substage_total_units=4,
            )
            scores.append(
                adapter.raw_score(
                    ModelRiskContext(frame, prediction, perception.capabilities, identity.model)
                )
            )
        return DepthCalibrationBuilder().fit(identity=identity, raw_scores=tuple(scores))


def _report_progress(
    callback: ProgressCallback | None,
    substage: str,
    frame: FrameRecord,
    *,
    frame_index: int,
    frame_total: int,
    substage_completed_units: int | None = None,
    substage_total_units: int | None = None,
) -> None:
    if callback is not None:
        callback(
            substage=substage,
            current_frame_id=frame.frame_id,
            current_frame_index=frame_index,
            current_frame_total=frame_total,
            substage_completed_units=substage_completed_units,
            substage_total_units=substage_total_units,
        )


def _verified_model_config_hash(verification: ModelVerificationResult) -> str:
    payload = {
        "model_id": verification.model_id,
        "architecture": verification.architecture,
        "variant": verification.variant,
        "checkpoint_kind": verification.checkpoint_kind,
        "verification_version": verification.verification_version,
        "declared_capabilities": verification.declared_capabilities,
        "verified_capabilities": verification.verified_capabilities,
        "uncertainty_method": verification.uncertainty_method,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _labeled_source_hash(dataset_id: str, task: PerceptionTask, frames: tuple[FrameRecord, ...]) -> str:
    payload = {
        "dataset_id": dataset_id,
        "task": task.value,
        "frames": [
            {
                "frame_id": frame.frame_id,
                "ground_truth_refs": [item.model_dump(mode="json") for item in (frame.ground_truth_refs or {}).get(task, ())],
            }
            for frame in frames
        ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _identity_from_json(value: object) -> CalibrationArtifactIdentity:
    try:
        payload = json.loads(value) if isinstance(value, str) else value
        if not isinstance(payload, dict):
            raise TypeError
        return CalibrationArtifactIdentity(
            task=PerceptionTask(payload["task"]),
            dataset_id=str(payload["dataset_id"]),
            method=str(payload["method"]),
            model=ModelRiskIdentity(
                str(payload["model_id"]),
                str(payload["model_version"]),
                str(payload["model_config_hash"]),
                str(payload["method_config_version"]),
            ),
            checkpoint_ref=payload.get("checkpoint_ref"),
            checkpoint_fingerprint=payload.get("checkpoint_fingerprint"),
            split_hash=str(payload["split_hash"]),
            calibration_config_version=str(payload["calibration_config_version"]),
            calibration_config_hash=payload.get("calibration_config_hash"),
            artifact_version=str(payload.get("artifact_version", "fleet-miner-calibration/1")),
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise CalibrationLifecycleError("persisted calibration identity is invalid") from error


def _detection_ground_truth(frame: FrameRecord) -> tuple[tuple[int, tuple[float, float, float, float]], ...]:
    refs = (frame.ground_truth_refs or {}).get(PerceptionTask.DETECTION)
    if refs is None:
        raise CalibrationLifecycleError("LIUS L frame lacks detection ground truth")
    if not refs:
        return ()
    reference = refs[0]
    if reference.artifact_type != "detection_ground_truth" or reference.format != "txt":
        raise CalibrationLifecycleError("LIUS requires canonical YOLO detection ground-truth references")
    path = Path(reference.uri).expanduser()
    if not path.is_file():
        raise CalibrationLifecycleError("LIUS detection ground-truth artifact is unavailable")
    with Image.open(frame.image_uri) as image:
        width, height = image.size
    return tuple(
        (
            row.class_id,
            (
                max(0.0, (row.x_center - row.width / 2) * width),
                max(0.0, (row.y_center - row.height / 2) * height),
                min(float(width), (row.x_center + row.width / 2) * width),
                min(float(height), (row.y_center + row.height / 2) * height),
            ),
        )
        for row in parse_yolo_detection_rows(path.read_text(encoding="utf-8"))
    )


def _best_iou(box, class_id: int, ground_truth) -> float:
    return max((_iou(box, candidate) for candidate_class, candidate in ground_truth if candidate_class == class_id), default=0.0)


def _iou(left, right) -> float:
    x1, y1, x2, y2 = max(left[0], right[0]), max(left[1], right[1]), min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0
