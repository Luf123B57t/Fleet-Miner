"""Shared file location and image-shape helpers for native annotations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from fleet_miner.data.manifest import resolve_allowed_path, resolve_root_uri
from fleet_miner.domain.models import FrameRecord


def resolve_annotation_path(
    frame: FrameRecord,
    *,
    source_type: str,
    image_root_uri: str | None,
    label_root_uri: str | None,
    extension: str,
) -> tuple[Path, str] | None:
    """Return a trusted annotation path and stable relative locator."""
    if source_type == "custom_manifest":
        raw: Any = frame.metadata.get("_fleet_miner_annotation")
        if isinstance(raw, dict):
            raw = raw.get("uri")
        if not isinstance(raw, str) or not raw.strip() or not label_root_uri:
            return None
        root = resolve_root_uri(label_root_uri)
        candidate = (root / raw.replace("\\", "/")).resolve()
        if not candidate.is_relative_to(root):
            raise ValueError("ANNOTATION_PATH_OUTSIDE_ROOT")
        return candidate, candidate.relative_to(root).as_posix()
    if not image_root_uri or not label_root_uri:
        return None
    image_root = resolve_root_uri(image_root_uri)
    label_root = resolve_root_uri(label_root_uri)
    image_path = resolve_allowed_path(frame.image_uri, image_root)
    relative = image_path.relative_to(image_root)
    relative_label = relative.with_suffix(extension)
    candidate = (label_root / relative_label).resolve()
    if not candidate.is_relative_to(label_root):
        raise ValueError("ANNOTATION_PATH_OUTSIDE_ROOT")
    return candidate, relative_label.as_posix()


def image_shape(frame: FrameRecord, *, source_root_uri: str | None = None) -> tuple[int, int]:
    path = Path(frame.image_uri)
    if not path.is_absolute() and source_root_uri:
        path = resolve_allowed_path(frame.image_uri, resolve_root_uri(source_root_uri))
    with Image.open(path) as image:
        return image.height, image.width
