"""Source-specific adapters that normalize into the ingestion contract."""

from fleet_miner.data.adapters.base import DatasetAdapter
from fleet_miner.data.adapters.canonical_manifest import CanonicalManifestAdapter
from fleet_miner.data.adapters.kitti_depth import KittiDepthAdapter

__all__ = ["CanonicalManifestAdapter", "DatasetAdapter", "KittiDepthAdapter"]
