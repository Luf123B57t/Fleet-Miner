"""Backend-owned annotation validation and deterministic LIUS split planning."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random

from PIL import Image

from fleet_miner.application.ports import ConfiguredAnnotationSourceCommand, PrepareDatasetPartitionCommand
from fleet_miner.data.annotations.registry import (
    build_annotation_resolver_registry,
    register_configured_native_resolvers,
    register_configured_yolo_detection_resolver,
)
from fleet_miner.data.annotations.depth_map import DEPTH_NPY_V1, DEPTH_PFM_V1, DEPTH_UINT16_PNG_V1
from fleet_miner.data.annotations.segmentation_mask import SEGMENTATION_MASK_NPY_V1, SEGMENTATION_MASK_PNG_V1
from fleet_miner.data.annotations.canonical import CANONICAL_GROUND_TRUTH_REFS_V1
from fleet_miner.data.annotations.yolo_detection import YoloLabelRoot
from fleet_miner.data.annotations.yolo_txt import (
    YOLO_DETECTION_TXT_V1,
    parse_yolo_detection_rows,
)
from fleet_miner.domain.enums import AnnotationResolutionOutcome, AnnotationStatus, DatasetOrganization
from fleet_miner.domain.models import AnnotationProvenance, AnnotationResolutionRequest, DatasetPartition
from fleet_miner.storage.database import transaction

YOLO_DETECTION_FORMAT = YOLO_DETECTION_TXT_V1

_NATIVE_DIALECTS = {
    "detection": {".txt": YOLO_DETECTION_TXT_V1},
    "segmentation": {".png": SEGMENTATION_MASK_PNG_V1, ".npy": SEGMENTATION_MASK_NPY_V1},
    "depth": {".npy": DEPTH_NPY_V1, ".png": DEPTH_UINT16_PNG_V1, ".pfm": DEPTH_PFM_V1},
}
_MANIFEST_CANDIDATES = {
    "detection": ("annotation_uri", "label_uri", "ground_truth_uri"),
    "segmentation": ("annotation_uri", "mask_uri", "segmentation_uri", "label_uri", "ground_truth_uri"),
    "depth": ("annotation_uri", "depth_uri", "depth_map_uri", "label_uri", "ground_truth_uri"),
}


def _matching_native_files(frame, *, source_type: str, dataset_root: Path, task: str) -> list[tuple[str, Path]]:
    dialects = _NATIVE_DIALECTS[task]
    if source_type == "folder":
        image_root = dataset_root / "images"
        label_root = dataset_root / "labels"
        try:
            image_path = Path(frame.image_uri).resolve()
            relative = image_path.relative_to(image_root.resolve())
        except (OSError, ValueError):
            relative = Path(frame.native_id).relative_to("images") if frame.native_id.startswith("images/") else Path(frame.native_id)
        label_root = label_root.resolve()
        matches = [
            (dialect, (label_root / relative.with_suffix(extension)).resolve())
            for extension, dialect in dialects.items()
            if (label_root / relative.with_suffix(extension)).resolve().is_relative_to(label_root)
            and (label_root / relative.with_suffix(extension)).resolve().is_file()
        ]
        return matches
    candidates = frame.metadata.get("_fleet_miner_annotation_candidates", {})
    if not isinstance(candidates, dict):
        candidates = {}
    explicit = frame.metadata.get("_fleet_miner_annotation")
    if isinstance(explicit, dict):
        explicit = explicit.get("uri")
    if isinstance(explicit, str) and explicit.strip():
        candidate = (dataset_root / explicit.replace("\\", "/")).resolve()
        if not candidate.is_relative_to(dataset_root):
            raise ValueError("ANNOTATION_PATH_OUTSIDE_ROOT")
        dialect = dialects.get(candidate.suffix.lower())
        return [(dialect, candidate)] if dialect is not None and candidate.is_file() else []
    selected: list[tuple[str, Path]] = []
    for key in _MANIFEST_CANDIDATES[task]:
        raw = candidates.get(key)
        if not isinstance(raw, str) or not raw.strip():
            continue
        candidate = (dataset_root / raw.replace("\\", "/")).resolve()
        if not candidate.is_relative_to(dataset_root):
            raise ValueError("ANNOTATION_PATH_OUTSIDE_ROOT")
        dialect = dialects.get(candidate.suffix.lower())
        if dialect is not None and candidate.is_file():
            selected.append((dialect, candidate))
    return selected


def _select_manifest_annotation(frame, *, source_type: str, task: str, dataset_root: Path):
    if source_type != "custom_manifest":
        return frame
    matches = _matching_native_files(frame, source_type=source_type, dataset_root=dataset_root, task=task)
    if not matches:
        return frame
    if len(matches) == 1:
        return frame.model_copy(update={"metadata": {**frame.metadata, "_fleet_miner_annotation": {"uri": str(matches[0][1].relative_to(dataset_root).as_posix())}}})
    return frame


def annotation_resolver_source_type(dataset_type: str) -> str:
    value = str(dataset_type or "").strip()
    if value == "FOLDER" or value == "folder":
        return "folder"
    if value in {"MANIFEST_CSV", "MANIFEST_JSON", "MANIFEST_JSONL", "custom_manifest"}:
        return "custom_manifest"
    if value in {"KITTI_DEPTH", "kitti_depth"}:
        return "kitti_depth"
    if value in {"CANONICAL_MANIFEST", "canonical_manifest"}:
        return "canonical_manifest"
    return value.casefold()


@dataclass(frozen=True, slots=True)
class AnnotationValidation:
    valid: bool
    annotation_status: AnnotationStatus
    annotation_format: str | None
    annotation_uri: str | None
    total_frame_count: int
    labeled_frame_count: int
    unlabeled_frame_count: int
    invalid_annotation_count: int
    classes: tuple[int, ...]
    remediation: str | None = None

    def payload(self) -> dict[str, object]:
        value = asdict(self)
        value["annotation_status"] = self.annotation_status.value
        value["classes"] = list(self.classes)
        return value


@dataclass(frozen=True, slots=True)
class CalibrationSplitPlan:
    split_id: str
    split_hash: str
    seed: int
    calibration_frame_ids: tuple[str, ...]
    mining_frame_ids: tuple[str, ...]
    simulation_mode: bool
    feasible: bool
    blockers: tuple[str, ...]

    def payload(self) -> dict[str, object]:
        return {
            "split_id": self.split_id, "split_hash": self.split_hash, "seed": self.seed,
            "calibration_frame_ids": list(self.calibration_frame_ids),
            "mining_frame_ids": list(self.mining_frame_ids), "simulation_mode": self.simulation_mode,
            "calibration_count": len(self.calibration_frame_ids), "mining_pool_count": len(self.mining_frame_ids),
            "overlap": len(set(self.calibration_frame_ids).intersection(self.mining_frame_ids)),
            "feasible": self.feasible, "blockers": list(self.blockers),
        }


class AnnotationBootstrapService:
    """Keeps browser claims separate from filesystem inspection and pool policy."""

    def __init__(self, datasets, partitions=None) -> None:
        self._datasets = datasets
        self._partitions = partitions

    @staticmethod
    def supported_formats() -> tuple[str, ...]:
        return (
            YOLO_DETECTION_FORMAT,
            SEGMENTATION_MASK_PNG_V1, SEGMENTATION_MASK_NPY_V1,
            DEPTH_NPY_V1, DEPTH_UINT16_PNG_V1, DEPTH_PFM_V1,
        )

    def validate(self, dataset_id: str, *, status: AnnotationStatus, annotation_format: str | None,
                 annotation_uri: str | None) -> AnnotationValidation:
        frames = self._datasets.list_frame_records(dataset_id)
        if status is AnnotationStatus.UNLABELED:
            return AnnotationValidation(True, status, None, None, len(frames), 0, len(frames), 0, ())
        if annotation_format not in self.supported_formats() or not annotation_uri:
            return AnnotationValidation(False, status, annotation_format, annotation_uri, len(frames), 0, len(frames), 0, (),
                                        "Chọn định dạng annotation được backend hỗ trợ và đường dẫn hợp lệ.")
        root = self._dataset_root(dataset_id)
        labels = Path(annotation_uri).expanduser().resolve()
        if not labels.is_dir() or not labels.is_relative_to(root):
            return AnnotationValidation(False, status, annotation_format, annotation_uri, len(frames), 0, len(frames), 0, (),
                                        "Đường dẫn annotation phải nằm trong dataset root mà backend có thể truy cập.")
        labeled, invalid, classes = 0, 0, set()
        extension = {
            YOLO_DETECTION_FORMAT: ".txt",
            SEGMENTATION_MASK_PNG_V1: ".png",
            SEGMENTATION_MASK_NPY_V1: ".npy",
            DEPTH_NPY_V1: ".npy",
            DEPTH_UINT16_PNG_V1: ".png",
            DEPTH_PFM_V1: ".pfm",
        }[annotation_format]
        for frame in frames:
            image_path = Path(frame.image_uri)
            try:
                relative = image_path.resolve().relative_to(root) if image_path.is_absolute() else image_path
            except ValueError:
                invalid += 1
                continue
            candidate = labels / relative.with_suffix(extension)
            if not candidate.is_file():
                continue
            try:
                if annotation_format == YOLO_DETECTION_FORMAT:
                    with Image.open(root / relative if not image_path.is_absolute() else image_path) as image:
                        width, height = image.size
                    rows = parse_yolo_detection_rows(candidate.read_text(encoding="utf-8"))
                    if width <= 0 or height <= 0:
                        raise ValueError("invalid image")
                    classes.update(row.class_id for row in rows)
                labeled += 1
            except (OSError, ValueError):
                invalid += 1
        valid = invalid == 0 and labeled > 0
        remediation = None if valid else "Không tìm thấy đủ annotation YOLO hợp lệ cho các frame đã index."
        return AnnotationValidation(valid, status, annotation_format, str(labels), len(frames), labeled, len(frames) - labeled,
                                    invalid, tuple(sorted(classes)), remediation)

    def persist(self, dataset_id: str, *, status: AnnotationStatus, annotation_format: str | None,
                annotation_uri: str | None, use_for_calibration: bool, simulation_mode: bool) -> AnnotationValidation:
        validation = self.validate(dataset_id, status=status, annotation_format=annotation_format, annotation_uri=annotation_uri)
        if use_for_calibration and not validation.valid:
            raise ValueError(validation.remediation or "annotation validation failed")
        if simulation_mode and status is not AnnotationStatus.LABELED:
            raise ValueError("Chế độ mô phỏng chỉ áp dụng cho dataset đã gán nhãn.")
        descriptor = {"status": status.value, "format": annotation_format, "uri": validation.annotation_uri,
                      "use_for_calibration": use_for_calibration, "simulation_mode": simulation_mode,
                      "validation": validation.payload()}
        digest = hashlib.sha256(json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self._datasets.save_annotation_source(dataset_id, status=status.value, annotation_format=annotation_format,
                                              annotation_uri=validation.annotation_uri, use_for_calibration=use_for_calibration,
                                              simulation_mode=simulation_mode, validation=validation.payload(), descriptor_hash=digest)
        return validation

    def plan_split(self, dataset_id: str, *, seed: int, top_k: int) -> CalibrationSplitPlan:
        source = self._datasets.get_annotation_source(dataset_id)
        if not source or not source["use_for_calibration"]:
            raise ValueError("Chưa có nguồn Ground Truth được xác nhận cho calibration.")
        validation = source["validation"]
        if not validation.get("valid"):
            raise ValueError("Nguồn Ground Truth chưa hợp lệ.")
        frames = self._datasets.list_frame_records(dataset_id)
        root = self._dataset_root(dataset_id)
        labels = Path(str(source["annotation_uri"])).resolve()
        extension = {
            YOLO_DETECTION_FORMAT: ".txt", SEGMENTATION_MASK_PNG_V1: ".png", SEGMENTATION_MASK_NPY_V1: ".npy",
            DEPTH_NPY_V1: ".npy", DEPTH_UINT16_PNG_V1: ".png", DEPTH_PFM_V1: ".pfm",
        }.get(source["annotation_format"], ".txt")
        labeled = [frame.frame_id for frame in frames if (labels / (Path(frame.image_uri).resolve().relative_to(root) if Path(frame.image_uri).is_absolute() else Path(frame.image_uri)).with_suffix(extension)).is_file()]
        all_ids = [frame.frame_id for frame in frames]
        simulation = bool(source["simulation_mode"])
        if simulation:
            shuffled = sorted(labeled)
            Random(seed).shuffle(shuffled)
            calibration = tuple(sorted(shuffled[: max(1, len(shuffled) // 2)]))
            mining = tuple(sorted(set(all_ids).difference(calibration)))
        else:
            calibration = tuple(sorted(labeled))
            mining = tuple(sorted(set(all_ids).difference(calibration)))
        blockers = []
        if len(calibration) < 2: blockers.append("INSUFFICIENT_CALIBRATION_FRAMES")
        if len(mining) < 2: blockers.append("CURRENT_POOL_TOO_SMALL")
        if top_k > len(mining): blockers.append("TOP_K_EXCEEDS_MINING_POOL")
        payload = {"dataset_id": dataset_id, "seed": seed, "calibration": calibration, "mining": mining, "simulation": simulation}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        split = CalibrationSplitPlan(f"split-{digest[:20]}", digest, seed, calibration, mining, simulation, not blockers, tuple(blockers))
        self._datasets.save_calibration_split(split_id=split.split_id, dataset_id=dataset_id, split_hash=split.split_hash,
                                              seed=seed, calibration_frame_ids=calibration, mining_frame_ids=mining,
                                              simulation_mode=simulation)
        return split

    def prepare_partition(self, command: PrepareDatasetPartitionCommand) -> DatasetPartition:
        """Resolve one frozen MIXED/SEPARATE input into a durable L/U partition."""

        if self._partitions is None:
            raise ValueError("DatasetPartition persistence is unavailable")
        current = self._datasets.get_dataset(command.current_dataset_id)
        if current is None:
            raise ValueError(f"dataset '{command.current_dataset_id}' is not indexed")
        labeled_dataset_id = command.labeled_source_dataset_id or command.current_dataset_id
        labeled = self._datasets.get_dataset(labeled_dataset_id)
        if labeled is None:
            raise ValueError(f"dataset '{labeled_dataset_id}' is not indexed")
        if command.organization is DatasetOrganization.MIXED and command.labeled_source_dataset_id is not None:
            raise ValueError("mixed partition cannot specify a separate labeled source")
        if command.organization is DatasetOrganization.SEPARATE and labeled_dataset_id == command.current_dataset_id:
            raise ValueError("separate partition requires a distinct labeled source")
        resolver_source_type = annotation_resolver_source_type(str(labeled["dataset_type"] or ""))
        dataset_root = Path(str(labeled["source_uri"])).expanduser().resolve()
        labeled_frames = self._datasets.list_frame_records(labeled_dataset_id)

        evidenced_tasks = {
            task.value
            for frame in labeled_frames
            for task in (*((frame.task_capabilities or ())), *((frame.ground_truth_refs or {}).keys()))
        }
        if evidenced_tasks and command.perception_task.value not in evidenced_tasks:
            evidence = ", ".join(sorted(evidenced_tasks))
            raise ValueError(
                f"Dataset đã lưu có Ground Truth cho tác vụ {evidence}, nhưng lượt chạy hiện tại yêu cầu "
                f"{command.perception_task.value}. Hãy chọn model phù hợp với dataset hoặc dùng dataset khác."
            )

        canonical_available = any(
            frame.ground_truth_refs is not None and command.perception_task in frame.ground_truth_refs
            for frame in labeled_frames
        )
        if command.annotation_source is None:
            if canonical_available:
                resolver_source_type = "canonical_manifest"
                source = ConfiguredAnnotationSourceCommand(
                    source_type=resolver_source_type,
                    annotation_dialect=CANONICAL_GROUND_TRUTH_REFS_V1,
                )
            else:
                evidence: set[str] = set()
                for frame in labeled_frames:
                    frame_matches = _matching_native_files(
                        frame, source_type=resolver_source_type, dataset_root=dataset_root,
                        task=command.perception_task.value,
                    )
                    if len(frame_matches) > 1:
                        raise ValueError(f"AMBIGUOUS_ANNOTATION: frame '{frame.frame_id}' có nhiều file Ground Truth phù hợp.")
                    evidence.update(dialect for dialect, _ in frame_matches)
                if not evidence:
                    supported = ", ".join(sorted(_NATIVE_DIALECTS[command.perception_task.value]))
                    raise ValueError(
                        f"Không tìm thấy Ground Truth phù hợp cho tác vụ {command.perception_task.value} trong thư mục labels/. Hỗ trợ: {supported}."
                    )
                if len(evidence) > 1:
                    raise ValueError("MIXED_ANNOTATION_FORMATS: Thư mục labels đang trộn nhiều định dạng Ground Truth.")
                source = ConfiguredAnnotationSourceCommand(
                    source_type=resolver_source_type,
                    annotation_dialect=next(iter(evidence)),
                )
        else:
            source = command.annotation_source

        registry = build_annotation_resolver_registry()
        def _root_value(raw: str | None) -> str | None:
            if not raw:
                return None
            path = Path(raw).expanduser()
            return str(path if path.is_absolute() else dataset_root / path)

        image_root = _root_value(source.image_root_uri)
        label_root = _root_value(source.label_root_uri)
        if command.organization is DatasetOrganization.SEPARATE:
            # The labeled dataset owns its resolver roots; never reuse the current U draft.
            image_root = None
            label_root = None
        if resolver_source_type == "folder":
            image_root = image_root or str(dataset_root / "images")
            label_root = label_root or str(dataset_root / "labels")
        elif resolver_source_type == "custom_manifest":
            label_root = label_root or str(dataset_root)
        if resolver_source_type == "folder" and source.annotation_dialect == YOLO_DETECTION_FORMAT:
            if image_root is None:
                raise ValueError("configured YOLO partition preparation requires image and label roots")
            register_configured_yolo_detection_resolver(
                registry,
                image_root_uri=image_root,
                label_roots=tuple(YoloLabelRoot(item.source_id, _root_value(item.root_uri) or item.root_uri) for item in source.yolo_label_roots) if source.yolo_label_roots else (YoloLabelRoot("primary", label_root),),
            )
        elif source.annotation_dialect != CANONICAL_GROUND_TRUTH_REFS_V1:
            register_configured_native_resolvers(
                registry, source_type=resolver_source_type, image_root_uri=image_root,
                label_root_uri=label_root, annotation_dialect=source.annotation_dialect,
                depth_type=source.depth_type, depth_scale=source.depth_scale,
                invalid_value=source.invalid_value, segmentation_ignore_label=source.segmentation_ignore_label,
            )

        resolutions = {}
        labeled_ids: list[str] = []
        unlabeled_ids: list[str] = []
        for frame in labeled_frames:
            resolver_frame = frame
            if command.annotation_source is None and source.annotation_dialect != CANONICAL_GROUND_TRUTH_REFS_V1:
                matches = _matching_native_files(
                    frame, source_type=resolver_source_type, dataset_root=dataset_root,
                    task=command.perception_task.value,
                )
                if len(matches) > 1:
                    raise ValueError(f"AMBIGUOUS_ANNOTATION: frame '{frame.frame_id}' có nhiều file Ground Truth phù hợp.")
                if resolver_source_type == "custom_manifest":
                    resolver_frame = _select_manifest_annotation(frame, source_type=resolver_source_type, task=command.perception_task.value, dataset_root=dataset_root)
            result = registry.resolve(
                resolver_source_type,
                AnnotationResolutionRequest(
                    frame=resolver_frame,
                    perception_task=command.perception_task,
                    annotation_dialect=source.annotation_dialect,
                ),
            )
            if result.provenance is None:
                raise ValueError("annotation resolver returned no provenance")
            if result.outcome in {AnnotationResolutionOutcome.INVALID, AnnotationResolutionOutcome.AMBIGUOUS}:
                raise ValueError(f"annotation resolution blocked for frame '{frame.frame_id}': {result.reason_code}")
            resolutions[frame.frame_id] = result
            if result.outcome is AnnotationResolutionOutcome.VALID:
                labeled_ids.append(frame.frame_id)
            elif command.organization is DatasetOrganization.MIXED:
                unlabeled_ids.append(frame.frame_id)
            else:
                raise ValueError(f"labeled source frame '{frame.frame_id}' is missing ground truth")

        if command.organization is DatasetOrganization.SEPARATE:
            unlabeled_ids = [frame.frame_id for frame in self._datasets.list_frame_records(command.current_dataset_id)]
        if not labeled_ids:
            raise ValueError("Không tìm thấy frame có Ground Truth hợp lệ cho calibration.")
        if command.organization is DatasetOrganization.MIXED and not unlabeled_ids:
            raise ValueError("Dataset MIXED cần ít nhất một frame chưa có nhãn để tạo mining pool U.")
        if command.organization is DatasetOrganization.SEPARATE and not unlabeled_ids:
            raise ValueError("Dataset hiện tại không có frame để tạo mining pool U.")
        provenance = AnnotationProvenance(
            source_kind=resolver_source_type,
            source_ref=image_root or label_root,
            annotation_version=source.annotation_dialect,
            evidence={"organization": command.organization.value},
        )
        partition = DatasetPartition(
            perception_task=command.perception_task,
            organization=command.organization,
            current_dataset_id=command.current_dataset_id,
            labeled_source_dataset_id=(
                command.labeled_source_dataset_id
                if command.organization is DatasetOrganization.SEPARATE
                else None
            ),
            labeled_frame_ids=tuple(labeled_ids),
            unlabeled_frame_ids=tuple(unlabeled_ids),
            annotation_provenance=provenance,
        )
        config = {
            "source_type": resolver_source_type,
            "annotation_dialect": source.annotation_dialect,
            "image_root_uri": source.image_root_uri,
            "label_root_uri": label_root,
            "depth_type": source.depth_type,
            "depth_scale": source.depth_scale,
            "invalid_value": source.invalid_value,
            "segmentation_ignore_label": source.segmentation_ignore_label,
            "yolo_label_roots": [
                {"source_id": item.source_id, "root_uri": item.root_uri}
                for item in source.yolo_label_roots
            ],
        }
        sources = (self._datasets.get_annotation_source(command.current_dataset_id), self._datasets.get_annotation_source(labeled_dataset_id))
        production_eligible = (
            command.production_eligible
            and source.source_type != "kitti_depth"
            and not any(item and item["simulation_mode"] for item in sources)
        )
        with transaction(self._datasets.connection):
            for frame_id, result in resolutions.items():
                if result.outcome is AnnotationResolutionOutcome.VALID:
                    self._datasets.apply_resolved_ground_truth(
                        labeled_dataset_id,
                        frame_id,
                        command.perception_task,
                        result.ground_truth_refs or (),
                    )
            self._partitions.save(
                partition,
                annotation_config=config,
                production_eligible=production_eligible,
                evidence=resolutions,
            )
        return partition

    def _dataset_root(self, dataset_id: str) -> Path:
        dataset = self._datasets.get_dataset(dataset_id)
        if dataset is None: raise ValueError(f"dataset '{dataset_id}' is not indexed")
        root = Path(str(dataset["source_uri"])).expanduser().resolve()
        if not root.is_dir(): raise ValueError("Dataset root is unavailable to backend.")
        return root
