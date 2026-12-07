"""Adapter for local image folders without source metadata."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from fleet_miner.data.adapters.base import DatasetAdapter
from fleet_miner.data.errors import DataSourceError
from fleet_miner.data.models import SourceFrame, SourceItemError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iter_image_paths(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix().lower()):
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


class FolderAdapter(DatasetAdapter):
    def __init__(self, profile: Mapping[str, Any], root: Path) -> None:
        self.profile = profile
        self.root = root.resolve()

    def iter_source_frames(self) -> Iterable[SourceFrame | SourceItemError]:
        if not self.root.exists() or not self.root.is_dir():
            raise DataSourceError(f"Folder dataset root does not exist: '{self.root}'")
        images_root = self.root / "images"
        labels_root = self.root / "labels"
        if images_root.is_dir():
            scan_root = images_root
            identity_root = self.root
        elif labels_root.exists():
            raise DataSourceError("Folder Dataset cần thư mục images/ bên trong Dataset root.")
        else:
            scan_root = self.root
            identity_root = self.root
        channels = self.profile.get("camera_channels", [])
        camera_channel = channels[0] if len(channels) == 1 else None
        for path in iter_image_paths(scan_root):
            try:
                resolved = path.resolve()
                if not resolved.is_relative_to(scan_root):
                    yield SourceItemError(
                        "PATH_TRAVERSAL",
                        "folder image symlink escapes dataset root",
                        source_ref=str(path),
                        field="image_uri",
                    )
                    continue
                relative = resolved.relative_to(identity_root).as_posix()
            except OSError as error:
                yield SourceItemError("PATH_ERROR", str(error), source_ref=str(path), field="image_uri")
                continue
            yield SourceFrame(
                dataset_id=self.profile["dataset_id"],
                native_id=relative,
                image_uri=str(resolved),
                camera_channel=camera_channel,
                metadata={},
                source_ref=relative,
            )
