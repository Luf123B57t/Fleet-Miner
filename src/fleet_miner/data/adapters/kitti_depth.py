"""Evaluation-only KITTI RGB/depth pairing adapter."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from fleet_miner.data.adapters.base import DatasetAdapter
from fleet_miner.data.adapters.folder import iter_image_paths
from fleet_miner.data.errors import DataSourceError
from fleet_miner.data.models import SourceFrame, SourceItemError
from fleet_miner.domain.enums import PerceptionTask
from fleet_miner.domain.models import ArtifactReference


class KittiDepthAdapter(DatasetAdapter):
    def __init__(self, profile: Mapping[str, Any], root: Path) -> None:
        self.profile = profile
        self.root = root.resolve()

    def iter_source_frames(self) -> Iterable[SourceFrame | SourceItemError]:
        options = self.profile["source_options"]
        images_root = self.root / options["images_dir"]
        if not images_root.exists() or not images_root.is_dir():
            raise DataSourceError(f"KITTI images_dir does not exist: '{images_root}'")
        gt_dir = options.get("ground_truth_dir")
        gt_root = (self.root / gt_dir).resolve() if isinstance(gt_dir, str) and gt_dir else None
        gt_extension = options.get("ground_truth_extension", ".png")
        if not isinstance(gt_extension, str) or not gt_extension.startswith("."):
            raise DataSourceError("KITTI ground_truth_extension must start with '.'")
        for path in iter_image_paths(images_root):
            resolved = path.resolve()
            if not resolved.is_relative_to(self.root):
                yield SourceItemError("PATH_TRAVERSAL", "KITTI image escapes dataset root", str(path), "image_uri")
                continue
            relative_image = resolved.relative_to(self.root).as_posix()
            native_id = resolved.relative_to(images_root).as_posix()
            refs = None
            if gt_root is not None and gt_root.exists():
                gt_path = (gt_root / Path(native_id)).with_suffix(gt_extension).resolve()
                if gt_path.is_relative_to(gt_root) and gt_path.is_file():
                    refs = {
                        PerceptionTask.DEPTH: (
                            ArtifactReference(
                                uri=gt_path.relative_to(self.root).as_posix(),
                                artifact_type="depth_ground_truth",
                                format=gt_path.suffix.lstrip("."),
                            ),
                        )
                    }
            yield SourceFrame(
                dataset_id=self.profile["dataset_id"],
                native_id=native_id,
                image_uri=relative_image,
                camera_channel="CAM_FRONT",
                task_capabilities=(PerceptionTask.DEPTH,),
                ground_truth_refs=refs,
                metadata={},
                source_ref=relative_image,
            )
