"""Deterministic dataset-adapter dispatch and common indexing route."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from fleet_miner.data.adapters.base import DatasetAdapter
from fleet_miner.data.adapters.bdd100k import BDD100KAdapter
from fleet_miner.data.adapters.canonical_manifest import CanonicalManifestAdapter
from fleet_miner.data.adapters.custom_manifest import CustomManifestAdapter
from fleet_miner.data.adapters.folder import FolderAdapter
from fleet_miner.data.adapters.kitti_depth import KittiDepthAdapter
from fleet_miner.data.adapters.nuscenes import NuScenesAdapter
from fleet_miner.data.adapters.waymo import WaymoAdapter, WaymoRawFrame
from fleet_miner.data.errors import DataSourceError
from fleet_miner.data.indexer import FrameIndexer
from fleet_miner.data.models import IndexResult


class DatasetAdapterRegistry:
    def resolve(
        self,
        profile: Mapping[str, Any],
        root: Path,
        *,
        workspace_root: Path | None = None,
        waymo_backend: Iterable[WaymoRawFrame] | None = None,
    ) -> DatasetAdapter:
        source_type = profile.get("source_type")
        if source_type == "folder":
            return FolderAdapter(profile, root)
        if source_type == "canonical_manifest":
            return CanonicalManifestAdapter(profile, root)
        if source_type == "nuscenes":
            return NuScenesAdapter(profile, root)
        if source_type == "bdd100k":
            return BDD100KAdapter(profile, root)
        if source_type == "waymo_open":
            return WaymoAdapter(profile, root, workspace_root=workspace_root, backend=waymo_backend)
        if source_type == "custom_manifest":
            return CustomManifestAdapter(profile, root)
        if source_type == "kitti_depth":
            return KittiDepthAdapter(profile, root)
        raise DataSourceError(f"Unsupported dataset source_type: {source_type!r}")

    def index(
        self,
        profile: Mapping[str, Any],
        root: Path,
        *,
        skip_invalid: bool = False,
        workspace_root: Path | None = None,
        waymo_backend: Iterable[WaymoRawFrame] | None = None,
    ) -> IndexResult:
        adapter = self.resolve(
            profile,
            root,
            workspace_root=workspace_root,
            waymo_backend=waymo_backend,
        )
        return FrameIndexer(root, artifact_roots=adapter.artifact_roots, skip_invalid=skip_invalid).index(
            adapter.iter_source_frames(), profile["dataset_id"]
        )
