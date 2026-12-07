"""BDD100K still-image adapter constrained to the committed dataset profile."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from fleet_miner.data.adapters.base import DatasetAdapter
from fleet_miner.data.adapters.folder import iter_image_paths
from fleet_miner.data.errors import DataSourceError
from fleet_miner.data.models import SourceFrame, SourceItemError


class BDD100KAdapter(DatasetAdapter):
    def __init__(self, profile: Mapping[str, Any], root: Path) -> None:
        self.profile = profile
        self.root = root.resolve()

    def iter_source_frames(self) -> Iterable[SourceFrame | SourceItemError]:
        images_root = self.root / self.profile["source_options"]["images_dir"]
        if not images_root.exists() or not images_root.is_dir():
            raise DataSourceError(f"BDD100K images_dir does not exist: '{images_root}'")
        for path in iter_image_paths(images_root):
            resolved = path.resolve()
            if not resolved.is_relative_to(self.root):
                yield SourceItemError("PATH_TRAVERSAL", "BDD100K image escapes dataset root", str(path), "image_uri")
                continue
            relative = resolved.relative_to(self.root).as_posix()
            yield SourceFrame(
                dataset_id=self.profile["dataset_id"],
                native_id=relative,
                image_uri=relative,
                camera_channel="CAM_FRONT",
                metadata={},
                source_ref=relative,
            )
