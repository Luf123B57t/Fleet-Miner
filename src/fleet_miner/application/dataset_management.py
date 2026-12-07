"""Application boundary for Fleet Miner-owned dataset lifecycle actions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fleet_miner.storage.repositories import DatasetRepository, StorageNotFoundError


class DatasetManagementService:
    def __init__(self, datasets: DatasetRepository) -> None:
        self._datasets = datasets

    def delete_dataset(self, dataset_id: str) -> None:
        self._datasets.delete_dataset(dataset_id)

    def reuse_config(self, dataset_id: str) -> dict[str, object]:
        row = self._datasets.get_dataset(dataset_id)
        if row is None:
            raise StorageNotFoundError(f"dataset '{dataset_id}' does not exist")
        source_uri = str(row["source_uri"])
        if str(row["dataset_type"] or "").upper() == "FOLDER" and Path(source_uri).name.lower() == "images":
            source_uri = str(Path(source_uri).parent)
        try:
            metadata: Any = json.loads(row["metadata_json"] or "{}")
        except (TypeError, ValueError):
            metadata = {}
        mapping = metadata.get("metadata_mapping", {}) if isinstance(metadata, dict) else {}
        return {
            "dataset_id": str(row["dataset_id"]),
            "name": str(row["name"]),
            "source_type": row["dataset_type"],
            "root_uri": source_uri,
            "manifest_uri": metadata.get("manifest_uri") if isinstance(metadata, dict) else None,
            "metadata_mapping": mapping if isinstance(mapping, dict) else {},
        }
