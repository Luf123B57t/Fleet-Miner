"""Adapter that routes canonical manifests through ordinary indexing."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from fleet_miner.data.adapters.base import DatasetAdapter
from fleet_miner.data.errors import DataSourceError, DatasetValidationError
from fleet_miner.data.manifest import (
    load_json,
    load_schema,
    manifest_to_source_frames,
    validate_manifest,
    validate_profile_manifest_identity,
)
from fleet_miner.data.models import SourceFrame, SourceItemError


class CanonicalManifestAdapter(DatasetAdapter):
    def __init__(self, profile: Mapping[str, Any], root: Path) -> None:
        self.profile = profile
        self.root = root.resolve()

    def _manifest_path(self) -> Path:
        raw = self.profile["source_options"].get("manifest_uri")
        if not isinstance(raw, str) or not raw:
            raise DataSourceError("Canonical manifest profile requires source_options.manifest_uri")
        candidate = (Path(raw) if Path(raw).is_absolute() else self.root / raw).resolve()
        if not candidate.is_relative_to(self.root):
            raise DataSourceError("Canonical manifest_uri escapes dataset root")
        return candidate

    def iter_source_frames(self) -> Iterable[SourceFrame | SourceItemError]:
        try:
            manifest = validate_manifest(load_json(self._manifest_path()), load_schema())
            validate_profile_manifest_identity(self.profile, manifest)
            return iter(manifest_to_source_frames(manifest, str(self._manifest_path())))
        except DatasetValidationError as error:
            raise DataSourceError(str(error)) from error
