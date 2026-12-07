"""Optional Waymo FRONT adapter with deterministic local image materialization."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fleet_miner.data.adapters.base import DatasetAdapter
from fleet_miner.data.errors import DataSourceError, MissingOptionalDependencyError
from fleet_miner.data.manifest import validate_local_image
from fleet_miner.data.models import SourceFrame, SourceItemError


@dataclass(frozen=True, slots=True)
class WaymoRawFrame:
    context_name: str
    timestamp_micros: int
    front_image_bytes: bytes


@dataclass(frozen=True, slots=True)
class _WaymoFrameMetadata:
    context_name: str
    timestamp_micros: int
    image_uri: str


class WaymoAdapter(DatasetAdapter):
    def __init__(
        self,
        profile: Mapping[str, Any],
        root: Path,
        *,
        workspace_root: Path | None = None,
        backend: Iterable[WaymoRawFrame] | None = None,
    ) -> None:
        self.profile = profile
        self.root = root.resolve()
        self.workspace_root = (workspace_root or Path.cwd()).resolve()
        self.backend = backend

    def _cache_root(self) -> Path:
        configured = Path(self.profile["source_options"]["cache_dir"])
        if configured.is_absolute():
            return configured.resolve()
        candidate = (self.workspace_root / configured).resolve()
        if not candidate.is_relative_to(self.workspace_root):
            raise DataSourceError("Waymo cache_dir escapes workspace root")
        return candidate

    @property
    def artifact_roots(self) -> tuple[Path, ...]:
        return (self._cache_root(),)

    def _native_frames(self) -> Iterable[WaymoRawFrame]:
        try:
            import tensorflow as tf
            from waymo_open_dataset import dataset_pb2
        except ImportError as error:
            raise MissingOptionalDependencyError(
                "WaymoAdapter requires optional TensorFlow and waymo-open-dataset runtime dependencies; other adapters remain usable"
            ) from error
        files = sorted(self.root.rglob("*.tfrecord*"), key=lambda path: path.as_posix())
        if not files:
            raise DataSourceError(f"No Waymo TFRecord files found under '{self.root}'")
        for record in tf.data.TFRecordDataset([str(path) for path in files]):
            frame = dataset_pb2.Frame()
            frame.ParseFromString(bytes(record.numpy()))
            for image in frame.images:
                if image.name == dataset_pb2.CameraName.FRONT:
                    yield WaymoRawFrame(frame.context.name, frame.timestamp_micros, bytes(image.image))

    @staticmethod
    def _cache_path(cache_root: Path, raw: WaymoRawFrame) -> Path:
        context_hash = hashlib.sha256(raw.context_name.encode("utf-8")).hexdigest()[:16]
        return cache_root / context_hash / f"{raw.timestamp_micros}_FRONT.jpg"

    def iter_source_frames(self) -> Iterable[SourceFrame | SourceItemError]:
        cache_root = self._cache_root()
        grouped: dict[str, list[_WaymoFrameMetadata]] = defaultdict(list)
        for raw in self.backend if self.backend is not None else self._native_frames():
            source_ref = f"Waymo {raw.context_name}/{raw.timestamp_micros}/FRONT"
            if not raw.context_name or isinstance(raw.timestamp_micros, bool) or not isinstance(raw.timestamp_micros, int) or raw.timestamp_micros < 0:
                yield SourceItemError("INVALID_WAYMO_FRAME", "context name and non-negative timestamp_micros are required", source_ref)
                continue
            path = self._cache_path(cache_root, raw)
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    try:
                        validate_local_image(path)
                    except ValueError:
                        path.write_bytes(raw.front_image_bytes)
                else:
                    path.write_bytes(raw.front_image_bytes)
                validate_local_image(path)
            except (OSError, ValueError) as error:
                yield SourceItemError("CORRUPT_IMAGE", str(error), source_ref, "front_image_bytes")
                continue
            grouped[raw.context_name].append(
                _WaymoFrameMetadata(raw.context_name, raw.timestamp_micros, str(path.resolve()))
            )
        for context_name in sorted(grouped):
            ordered = sorted(grouped[context_name], key=lambda frame: frame.timestamp_micros)
            for index, raw in enumerate(ordered):
                source_ref = f"Waymo {raw.context_name}/{raw.timestamp_micros}/FRONT"
                native_id = f"{raw.context_name}:{raw.timestamp_micros}:FRONT"
                previous = ordered[index - 1] if index else None
                following = ordered[index + 1] if index + 1 < len(ordered) else None
                yield SourceFrame(
                    dataset_id=self.profile["dataset_id"],
                    native_id=native_id,
                    image_uri=raw.image_uri,
                    sample_id=f"{raw.context_name}:{raw.timestamp_micros}",
                    scene=raw.context_name,
                    timestamp=raw.timestamp_micros,
                    camera_channel="CAM_FRONT",
                    prev_native_id=(f"{previous.context_name}:{previous.timestamp_micros}:FRONT" if previous else None),
                    next_native_id=(f"{following.context_name}:{following.timestamp_micros}:FRONT" if following else None),
                    metadata={"native_camera_name": "FRONT", "context_name": raw.context_name},
                    source_ref=source_ref,
                )
