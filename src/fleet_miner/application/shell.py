"""Read-only application services for the persisted product shell."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import PurePath
from typing import Any
from urllib.parse import urlparse

from fleet_miner.domain.enums import PerceptionTask, RunStatus, SelectionStrategy
from fleet_miner.storage.repositories import DatasetRepository, RunRepository, StorageNotFoundError


@dataclass(frozen=True, slots=True)
class HistoryAssociationSnapshot:
    available: bool
    ready: bool | None = None
    selected_count: int = 0
    reviewed_count: int = 0
    approved_count: int = 0
    rejected_count: int = 0
    pending_count: int = 0
    review_started_at: datetime | None = None
    review_updated_at: datetime | None = None
    batch_id: str | None = None
    batch_status: str | None = None
    labeling_job_id: str | None = None
    labeling_state: str | None = None


@dataclass(frozen=True, slots=True)
class RunHistorySnapshot:
    run_id: str
    created_at: datetime
    status: RunStatus
    dataset_id: str
    dataset_name: str | None
    dataset_type: str | None
    task: PerceptionTask | None
    model_id: str | None
    model_family: str | None
    model_version: str | None
    top_k: int | None
    strategy: SelectionStrategy | None
    current_stage: str | None
    review: HistoryAssociationSnapshot


@dataclass(frozen=True, slots=True)
class RunHistoryPage:
    offset: int
    limit: int
    total: int
    runs: tuple[RunHistorySnapshot, ...]


@dataclass(frozen=True, slots=True)
class DatasetSnapshot:
    dataset_id: str
    name: str
    source_type: str | None
    source_descriptor: str
    frame_count: int
    task_capabilities: tuple[PerceptionTask, ...]
    ground_truth_available: bool
    schema_version: str | None
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class DatasetPage:
    offset: int
    limit: int
    total: int
    datasets: tuple[DatasetSnapshot, ...]


def _timestamp(value: object) -> datetime:
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def _json_object(value: object) -> dict[str, Any]:
    if not isinstance(value, str):
        return {}
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _source_descriptor(source_uri: str, source_type: str | None) -> str:
    """Expose a display-safe source identity without returning a filesystem path."""

    parsed = urlparse(source_uri)
    name = PurePath(parsed.path).name or "configured-source"
    prefix = source_type or parsed.scheme.upper() or "DATASET"
    return f"{prefix}:{name}"


class ShellReadService:
    """Composes persisted History and Dataset read models without side effects."""

    def __init__(self, datasets: DatasetRepository, runs: RunRepository) -> None:
        self._datasets = datasets
        self._runs = runs

    def list_runs(
        self,
        *,
        offset: int = 0,
        limit: int = 25,
        status: RunStatus | None = None,
        dataset_id: str | None = None,
        task: PerceptionTask | None = None,
    ) -> RunHistoryPage:
        rows, total = self._runs.list_history_rows(
            offset=offset, limit=limit, status=status.value if status else None,
            dataset_id=dataset_id, task=task.value if task else None,
        )
        snapshots: list[RunHistorySnapshot] = []
        for row in rows:
            config = _json_object(row["config_json"])
            selection = config.get("selection")
            selection = selection if isinstance(selection, dict) else {}
            top_k = selection.get("top_k")
            strategy_raw = selection.get("strategy")
            try:
                strategy = SelectionStrategy(str(strategy_raw)) if strategy_raw is not None else None
            except ValueError:
                strategy = None
            perception_task = row["perception_task"]
            task_value = None if perception_task is None else PerceptionTask(str(perception_task))
            stage = row["current_stage"]
            snapshots.append(
                RunHistorySnapshot(
                    run_id=str(row["run_id"]),
                    created_at=_timestamp(row["created_at"]),
                    status=RunStatus(str(row["status"]).lower()),
                    dataset_id=str(row["dataset_id"]),
                    dataset_name=row["dataset_name"],
                    dataset_type=row["dataset_type"],
                    task=task_value,
                    model_id=row["model_id"],
                    model_family=row["model_family"] or row["model_name"],
                    model_version=row["perception_model_version"] or row["model_version"],
                    top_k=int(top_k) if isinstance(top_k, int | float) and int(top_k) == top_k else None,
                    strategy=strategy,
                    current_stage=None if stage is None else str(stage),
                    review=HistoryAssociationSnapshot(
                        available=bool(row["selected_count"]),
                        ready=bool(row["review_ready"]) if row["review_ready"] is not None else None,
                        selected_count=int(row["selected_count"]),
                        reviewed_count=int(row["reviewed_count"]),
                        approved_count=int(row["approved_count"]),
                        rejected_count=int(row["rejected_count"]),
                        pending_count=int(row["pending_count"]),
                        review_started_at=_timestamp(row["review_started_at"]) if row["review_started_at"] else None,
                        review_updated_at=_timestamp(row["review_updated_at"]) if row["review_updated_at"] else None,
                        batch_id=row["batch_id"],
                        batch_status=row["batch_status"],
                        labeling_job_id=row["labeling_job_id"],
                        labeling_state=row["labeling_state"],
                    ),
                )
            )
        return RunHistoryPage(offset=offset, limit=limit, total=total, runs=tuple(snapshots))

    def list_datasets(self, *, offset: int = 0, limit: int = 25) -> DatasetPage:
        rows, total = self._datasets.list_dataset_rows(offset=offset, limit=limit)
        return DatasetPage(offset, limit, total, tuple(self._dataset_snapshot(row) for row in rows))

    def get_dataset(self, dataset_id: str) -> DatasetSnapshot:
        row = self._datasets.get_dataset_summary(dataset_id)
        if row is None:
            raise StorageNotFoundError(f"dataset '{dataset_id}' does not exist")
        return self._dataset_snapshot(row)

    @staticmethod
    def _dataset_snapshot(row: Any) -> DatasetSnapshot:
        capabilities = []
        raw_caps = row["task_capabilities_json"]
        if isinstance(raw_caps, str):
            try:
                values = json.loads(raw_caps)
            except ValueError:
                values = []
            if isinstance(values, list):
                capabilities = [PerceptionTask(value) for value in values if value in {item.value for item in PerceptionTask}]
        return DatasetSnapshot(
            dataset_id=str(row["dataset_id"]),
            name=str(row["name"]),
            source_type=row["dataset_type"],
            source_descriptor=_source_descriptor(str(row["source_uri"]), row["dataset_type"]),
            frame_count=int(row["frame_count"]),
            task_capabilities=tuple(capabilities),
            ground_truth_available=bool(row["ground_truth_available"]),
            schema_version=row["schema_version"],
            created_at=_timestamp(row["created_at"]),
            updated_at=_timestamp(row["updated_at"]),
        )
