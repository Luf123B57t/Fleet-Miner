"""Explicit, offline LIUS calibration build from detector output and YOLO labels.

This service deliberately does not participate in run preflight.  It is the
only boundary that may fit and persist a LIUS artifact, and it does so from a
real YOLO inference pass with pre-NMS evidence and validated ground truth.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from PIL import Image

from fleet_miner.application.ports import ModelConfigCommand
from fleet_miner.application.production_profiles import validate_production_profile
from fleet_miner.domain.enums import CalibrationBuildStatus, PerceptionTask
from fleet_miner.domain.models import DetectionOutput, FrameRecord
from fleet_miner.scoring.model_risk.calibration import (
    CalibrationArtifactError,
    CalibrationArtifactIdentity,
    CalibrationService,
    LIUSCalibrationBuilder,
    LIUSCalibrationExample,
)
from fleet_miner.scoring.model_risk.contracts import ModelRiskIdentity
from fleet_miner.scoring.model_risk.pre_nms import PreNMSConfig, associate_pre_nms_counts


class CalibrationBuildError(ValueError):
    """A truthful reason why a calibration could not be produced."""


class LIUSCalibrationBuildService:
    """Run one real detector pass over a persisted calibration split."""

    def __init__(self, *, datasets, perception_provider, calibration_service: CalibrationService) -> None:
        self._datasets = datasets
        self._perception_provider = perception_provider
        self._calibration_service = calibration_service
        self._pre_nms_config = PreNMSConfig()

    def build(self, *, dataset_id: str, split_id: str, model: ModelConfigCommand) -> dict[str, object]:
        build_id = f"calibration-{uuid4().hex}"
        request = {"dataset_id": dataset_id, "split_id": split_id, "model": asdict(model)}
        self._datasets.create_calibration_build(
            build_id=build_id, dataset_id=dataset_id, split_id=split_id,
            status=CalibrationBuildStatus.BUILDING.value, request=request,
        )
        try:
            result = self._build(build_id=build_id, dataset_id=dataset_id, split_id=split_id, model=model)
            self._datasets.update_calibration_build(
                build_id, status=CalibrationBuildStatus.SUCCESS.value, artifact_id=str(result["artifact_id"]),
            )
            return {"build_id": build_id, "status": CalibrationBuildStatus.SUCCESS.value, **result}
        except Exception as error:
            message = str(error) or type(error).__name__
            self._datasets.update_calibration_build(
                build_id, status=CalibrationBuildStatus.FAILED.value, error_message=message,
            )
            if isinstance(error, CalibrationBuildError):
                raise
            if isinstance(error, (CalibrationArtifactError, ValueError, OSError)):
                raise CalibrationBuildError(message) from error
            raise CalibrationBuildError(f"Không thể chạy detector để tạo calibration: {message}") from error

    def _build(self, *, build_id: str, dataset_id: str, split_id: str, model: ModelConfigCommand) -> dict[str, object]:
        profile = validate_production_profile(
            task=model.perception_task, model_family=model.model_family,
            model_version=model.model_version, model_id=model.model_id,
            declared_uncertainty_method=model.uncertainty_method,
        )
        if model.perception_task is not PerceptionTask.DETECTION or profile.uncertainty_method != "lius":
            raise CalibrationBuildError("Calibration build hiện chỉ hỗ trợ Detection/YOLO11/LIUS.")
        source = self._datasets.get_annotation_source(dataset_id)
        if not source or not source["use_for_calibration"] or not source["validation"].get("valid"):
            raise CalibrationBuildError("Chưa có Ground Truth YOLO hợp lệ được xác nhận cho dataset.")
        split = self._datasets.get_calibration_split(split_id)
        if split is None or split["dataset_id"] != dataset_id:
            raise CalibrationBuildError("Calibration split không thuộc dataset đã chọn.")
        calibration_ids = tuple(str(value) for value in split["calibration_frame_ids"])
        mining_ids = set(str(value) for value in split["mining_frame_ids"])
        if set(calibration_ids).intersection(mining_ids):
            raise CalibrationBuildError("Calibration và mining pool đang bị overlap.")
        if len(calibration_ids) < 2:
            raise CalibrationBuildError("Cần tối thiểu 2 frame calibration có nhãn.")

        root = Path(str(self._datasets.get_dataset(dataset_id)["source_uri"])).expanduser().resolve()
        labels_root = Path(str(source["annotation_uri"])).expanduser().resolve()
        frames = {frame.frame_id: frame for frame in self._datasets.list_frame_records(dataset_id)}
        chosen = tuple(frames[frame_id] for frame_id in calibration_ids if frame_id in frames)
        if len(chosen) != len(calibration_ids):
            raise CalibrationBuildError("Calibration split tham chiếu frame không còn tồn tại.")

        # The production provider creates the same YOLO adapter and PAL pre-NMS
        # capture seam used by a real run.  No second forward and no synthetic
        # uncertainty evidence are introduced here.
        adapter = self._perception_provider.resolve(model)
        if not getattr(adapter.capabilities, "pre_nms_output_available", False):
            raise CalibrationBuildError("Detector không xuất được pre-NMS evidence cần cho LIUS.")
        examples: list[LIUSCalibrationExample] = []
        for frame in chosen:
            ground_truth = _read_yolo_ground_truth(frame, dataset_root=root, labels_root=labels_root)
            # Dataset adapters may persist a path relative to source_uri.  The
            # inference adapter needs a backend-resolvable image path, while
            # canonical frame identity remains unchanged.
            image_path = _frame_image_path(frame, dataset_root=root)
            runtime_frame = frame.model_copy(update={"image_uri": str(image_path)})
            output = adapter.predict(runtime_frame)
            if not isinstance(output, DetectionOutput):
                raise CalibrationBuildError("Detector calibration không trả về DetectionOutput hợp lệ.")
            proposals = tuple(getattr(adapter, "last_pre_nms_proposals", ()))
            if output.instances and not proposals:
                raise CalibrationBuildError(f"Không có pre-NMS evidence thật cho frame '{frame.frame_id}'.")
            counts = associate_pre_nms_counts(proposals, [item.bbox for item in output.instances], self._pre_nms_config)
            for prediction, count in zip(output.instances, counts, strict=True):
                examples.append(LIUSCalibrationExample(
                    class_id=prediction.class_id,
                    confidence=prediction.confidence,
                    pre_nms_count=count,
                    matched_iou=_best_iou(prediction.bbox, prediction.class_id, ground_truth),
                ))
        if not examples:
            raise CalibrationBuildError("Detector không có prediction trên calibration set; không thể fit LIUS.")

        config_hash = getattr(adapter.metadata, "config_hash", None) or model.config_hash
        if not config_hash:
            raise CalibrationBuildError("Không xác định được model config identity thực tế.")
        method_version = "production-v1"
        identity = CalibrationArtifactIdentity(
            task=PerceptionTask.DETECTION,
            dataset_id=dataset_id,
            method="lius",
            model=ModelRiskIdentity(
                model_id=model.model_id, model_version=model.model_version,
                config_hash=config_hash, method_config_version=method_version,
            ),
            checkpoint_ref=model.checkpoint_ref,
            split_hash=str(split["split_hash"]),
            calibration_config_version=method_version,
        )
        artifact = LIUSCalibrationBuilder().fit(identity=identity, examples=tuple(examples), tau_tp=0.5)
        classes = artifact.payload.get("classes")
        if not isinstance(classes, dict) or not classes:
            raise CalibrationBuildError(
                "Dữ liệu calibration chưa có đủ positive và negative prediction trong cùng class để fit LIUS. "
                "Bổ sung ảnh/nhãn đa dạng rồi thử lại."
            )
        manifest = {
            "dataset_id": dataset_id, "split_id": split_id, "split_hash": split["split_hash"],
            "calibration_frame_ids": list(calibration_ids), "mining_frame_ids": sorted(mining_ids),
            "build_id": build_id, "evidence": "yolo-inference-plus-ground-truth-iou-v1",
        }
        path = self._calibration_service.save(artifact, split_manifest=manifest)
        return {
            "artifact_id": artifact.identity.artifact_id, "artifact_path": str(path),
            "model_config_hash": config_hash, "example_count": len(examples),
            "fitted_class_ids": sorted(int(value) for value in classes), "split_id": split_id,
        }


def _read_yolo_ground_truth(frame: FrameRecord, *, dataset_root: Path, labels_root: Path) -> tuple[tuple[int, tuple[float, float, float, float]], ...]:
    image_path = _frame_image_path(frame, dataset_root=dataset_root)
    try:
        relative = image_path.relative_to(dataset_root)
    except ValueError as error:
        raise CalibrationBuildError(f"Frame '{frame.frame_id}' nằm ngoài dataset root.") from error
    label_path = labels_root / relative.with_suffix(".txt")
    if not label_path.is_file():
        raise CalibrationBuildError(f"Thiếu annotation cho calibration frame '{frame.frame_id}'.")
    with Image.open(image_path) as image:
        width, height = image.size
    parsed: list[tuple[int, tuple[float, float, float, float]]] = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        try:
            class_id = int(fields[0])
            center_x, center_y, box_width, box_height = (float(value) for value in fields[1:])
        except (ValueError, IndexError) as error:
            raise CalibrationBuildError(f"Annotation YOLO không hợp lệ: {label_path}:{line_number}") from error
        if len(fields) != 5 or class_id < 0 or not all(math.isfinite(value) and 0 <= value <= 1 for value in (center_x, center_y, box_width, box_height)):
            raise CalibrationBuildError(f"Annotation YOLO không hợp lệ: {label_path}:{line_number}")
        x1, y1 = (center_x - box_width / 2) * width, (center_y - box_height / 2) * height
        x2, y2 = (center_x + box_width / 2) * width, (center_y + box_height / 2) * height
        parsed.append((class_id, (max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2))))
    return tuple(parsed)


def _frame_image_path(frame: FrameRecord, *, dataset_root: Path) -> Path:
    configured = Path(frame.image_uri).expanduser()
    image_path = configured.resolve() if configured.is_absolute() else (dataset_root / configured).resolve()
    try:
        image_path.relative_to(dataset_root)
    except ValueError as error:
        raise CalibrationBuildError(f"Frame '{frame.frame_id}' nằm ngoài dataset root.") from error
    if not image_path.is_file():
        raise CalibrationBuildError(f"Không tìm thấy ảnh calibration '{frame.image_uri}'.")
    return image_path


def _best_iou(box: tuple[float, float, float, float], class_id: int,
              ground_truth: tuple[tuple[int, tuple[float, float, float, float]], ...]) -> float:
    return max((_iou(box, candidate) for candidate_class, candidate in ground_truth if candidate_class == class_id), default=0.0)


def _iou(left: tuple[float, float, float, float], right: tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = max(left[0], right[0]), max(left[1], right[1]), min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0
