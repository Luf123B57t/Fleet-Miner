"""SQLite repositories for Fleet Miner domain persistence.

These concrete repositories persist dataset/frame/run records and enforce their
transaction-boundary invariants. Application/domain code must remain independent
of ``sqlite3`` and access this behavior behind appropriate service/repository
boundaries. Restart recovery is validated with temporary databases,
not redesign storage or commit database files.
"""

import json
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from pydantic import ValidationError

from fleet_miner.data.models import IndexResult
from fleet_miner.domain.enums import AnnotationResolutionOutcome, BatchStatus, PerceptionTask
from fleet_miner.domain.models import (
    AnnotationResolutionResult,
    CanonicalAIOutput,
    DatasetPartition,
    FrameRecord,
)
from fleet_miner.storage.database import transaction

JsonMapping = Mapping[str, Any]


class StorageError(Exception):
    """Base storage-layer exception."""


class StorageNotFoundError(StorageError):
    """Raised when a required persisted entity is missing."""


class StorageValidationError(StorageError):
    """Raised when a repository-level rule is violated."""


class StorageConflictError(StorageError):
    """Raised when immutable persisted state conflicts with a retry payload."""


class StorageLockedError(StorageError):
    """Raised when a Review mutation targets a locked batch item."""


def _canonical_json(value: object) -> str:
    return json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True)


def _json_or_none(value: object | None) -> str | None:
    if value is None:
        return None
    return _canonical_json(value)


def _json_equivalent(left: str | None, right: str | None) -> bool:
    if left is None or right is None:
        return left is right
    return json.loads(left) == json.loads(right)


def _canonical_dataset_source_uri(dataset_type: str | None, source_uri: str) -> str:
    """Normalize a dataset source representation without changing its identity."""

    canonical = source_uri.replace("\\", "/").rstrip("/")
    if str(dataset_type or "").upper() != "FOLDER":
        return canonical
    parent, separator, leaf = canonical.rpartition("/")
    if separator and leaf.lower() == "images":
        return parent
    return canonical


def _dataset_metadata_equivalent(
    dataset_type: str | None,
    existing: str | None,
    requested: str | None,
) -> bool:
    """Compare persisted dataset metadata while preserving Folder v1 semantics."""

    if str(dataset_type or "").upper() != "FOLDER":
        return _json_equivalent(existing, requested)
    try:
        existing_value = {} if existing is None else json.loads(existing)
        requested_value = {} if requested is None else json.loads(requested)
    except (TypeError, json.JSONDecodeError):
        return False
    if not isinstance(existing_value, Mapping) or not isinstance(requested_value, Mapping):
        return False
    if existing_value.get("manifest_uri") is not None or requested_value.get("manifest_uri") is not None:
        return False
    # FolderAdapter does not consume manifest column mappings. Keep all other
    # metadata strict so this narrow compatibility rule cannot hide changes.
    return {
        key: value
        for key, value in existing_value.items()
        if key not in {"manifest_uri", "metadata_mapping"}
    } == {
        key: value
        for key, value in requested_value.items()
        if key not in {"manifest_uri", "metadata_mapping"}
    }


def _canonical_output_semantic_projection(value: CanonicalAIOutput | JsonMapping) -> dict[str, object]:
    """Return canonical output identity, excluding retry-varying processing time."""
    if isinstance(value, CanonicalAIOutput):
        payload = value.model_dump(mode="json")
    else:
        payload = dict(value)
    provenance = payload.get("provenance")
    if isinstance(provenance, Mapping):
        provenance_copy = dict(provenance)
        provenance_copy.pop("processed_at", None)
        payload["provenance"] = provenance_copy
    return payload


_FRAME_PERSISTENCE_FIELDS = frozenset(
    {
        "dataset_id",
        "frame_id",
        "native_id",
        "image_uri",
        "scene",
        "timestamp",
        "sample_id",
        "camera_channel",
        "prev_frame_id",
        "next_frame_id",
        "task_capabilities",
        "ground_truth_refs",
        "metadata",
    }
)


def _frame_persistence_projection(frame: FrameRecord) -> dict[str, object]:
    """Return the complete canonical frame shape represented by ``frames``."""

    return frame.model_dump(mode="json", include=_FRAME_PERSISTENCE_FIELDS, exclude_none=False)


def _collect_artifact_references(value: object) -> list[JsonMapping]:
    """Extract reference objects without copying any dense payload into SQLite."""
    found: list[JsonMapping] = []
    if isinstance(value, Mapping):
        if isinstance(value.get("uri"), str) and isinstance(value.get("artifact_type"), str):
            found.append(value)
        for child in value.values():
            found.extend(_collect_artifact_references(child))
    elif isinstance(value, Sequence) and not isinstance(value, str):
        for child in value:
            found.extend(_collect_artifact_references(child))
    return found


def _require_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise StorageValidationError(f"{field_name} must be a non-empty string")
    return value


def _require_mapping(value: object, field_name: str) -> JsonMapping:
    if not isinstance(value, Mapping):
        raise StorageValidationError(f"{field_name} must be an object")
    return value


def _require_sequence(value: object, field_name: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, str):
        raise StorageValidationError(f"{field_name} must be an array")
    return value


def _bool_to_int(value: object, field_name: str) -> int:
    if not isinstance(value, bool):
        raise StorageValidationError(f"{field_name} must be a boolean")
    return int(value)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


class DatasetRepository:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def create_dataset(
        self,
        dataset_id: str,
        name: str,
        source_uri: str,
        *,
        dataset_type: str | None = None,
        schema_version: str | None = None,
        metadata: Mapping[str, object] | None = None,
    ) -> None:
        self.connection.execute(
            """
            INSERT INTO datasets (dataset_id, name, dataset_type, source_uri, schema_version, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (dataset_id, name, dataset_type, source_uri, schema_version, _json_or_none(metadata)),
        )

    def get_dataset(self, dataset_id: str) -> sqlite3.Row | None:
        return self.connection.execute("SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,)).fetchone()

    def list_dataset_rows(self, *, offset: int = 0, limit: int = 25) -> tuple[list[sqlite3.Row], int]:
        total_row = self.connection.execute("SELECT COUNT(*) AS count FROM datasets").fetchone()
        rows = self.connection.execute(
            """
            SELECT d.*,
                   COALESCE(stats.frame_count, 0) AS frame_count,
                   COALESCE(stats.ground_truth_available, 0) AS ground_truth_available,
                   COALESCE(stats.task_capabilities_json, '[]') AS task_capabilities_json
            FROM datasets d
            LEFT JOIN (
                SELECT f.dataset_id,
                       COUNT(*) AS frame_count,
                       MAX(CASE WHEN f.ground_truth_refs_json IS NOT NULL
                                 AND f.ground_truth_refs_json NOT IN ('null', '{}', '[]')
                                THEN 1 ELSE 0 END) AS ground_truth_available,
                       (
                           SELECT json_group_array(value)
                           FROM (
                               SELECT DISTINCT value
                               FROM (
                                   SELECT caps.value AS value
                                   FROM frames fx, json_each(fx.task_capabilities_json) caps
                                   WHERE fx.dataset_id = f.dataset_id
                                   UNION
                                   SELECT gt.key AS value
                                   FROM frames fx, json_each(fx.ground_truth_refs_json) gt
                                   WHERE fx.dataset_id = f.dataset_id
                                     AND fx.ground_truth_refs_json IS NOT NULL
                                     AND fx.ground_truth_refs_json NOT IN ('null', '{}', '[]')
                               )
                               WHERE value IN ('detection', 'segmentation', 'depth')
                               ORDER BY value
                           )
                       ) AS task_capabilities_json
                FROM frames f
                GROUP BY f.dataset_id
            ) stats ON stats.dataset_id = d.dataset_id
            ORDER BY d.created_at DESC, d.dataset_id ASC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()
        return list(rows), int(total_row["count"])

    def get_dataset_summary(self, dataset_id: str) -> sqlite3.Row | None:
        return self.connection.execute(
            """
            SELECT d.*,
                   COALESCE(stats.frame_count, 0) AS frame_count,
                   COALESCE(stats.ground_truth_available, 0) AS ground_truth_available,
                   COALESCE(stats.task_capabilities_json, '[]') AS task_capabilities_json
            FROM datasets d
            LEFT JOIN (
                SELECT f.dataset_id,
                       COUNT(*) AS frame_count,
                       MAX(CASE WHEN f.ground_truth_refs_json IS NOT NULL
                                 AND f.ground_truth_refs_json NOT IN ('null', '{}', '[]')
                                THEN 1 ELSE 0 END) AS ground_truth_available,
                       (
                           SELECT json_group_array(value)
                           FROM (
                               SELECT DISTINCT value
                               FROM (
                                   SELECT caps.value AS value
                                   FROM frames fx, json_each(fx.task_capabilities_json) caps
                                   WHERE fx.dataset_id = f.dataset_id
                                   UNION
                                   SELECT gt.key AS value
                                   FROM frames fx, json_each(fx.ground_truth_refs_json) gt
                                   WHERE fx.dataset_id = f.dataset_id
                                     AND fx.ground_truth_refs_json IS NOT NULL
                                     AND fx.ground_truth_refs_json NOT IN ('null', '{}', '[]')
                               )
                               WHERE value IN ('detection', 'segmentation', 'depth')
                               ORDER BY value
                           )
                       ) AS task_capabilities_json
                FROM frames f
                WHERE f.dataset_id = ?
                GROUP BY f.dataset_id
            ) stats ON stats.dataset_id = d.dataset_id
            WHERE d.dataset_id = ?
            """,
            (dataset_id, dataset_id),
        ).fetchone()

    def persist_index_result(
        self,
        result: IndexResult,
        *,
        name: str,
        source_uri: str,
        dataset_type: str | None = None,
        schema_version: str | None = None,
        metadata: Mapping[str, object] | None = None,
    ) -> None:
        """Atomically persist one normalized dataset index."""
        expected_metadata = _json_or_none(metadata)
        with transaction(self.connection):
            existing = self.get_dataset(result.dataset_id)
            if existing is None:
                self.create_dataset(
                    result.dataset_id,
                    name,
                    source_uri,
                    dataset_type=dataset_type,
                    schema_version=schema_version,
                    metadata=metadata,
                )
            elif (
                existing["name"] != name
                or existing["dataset_type"] != dataset_type
                or _canonical_dataset_source_uri(existing["dataset_type"], existing["source_uri"])
                != _canonical_dataset_source_uri(dataset_type, source_uri)
                or existing["schema_version"] != schema_version
                or not _dataset_metadata_equivalent(dataset_type, existing["metadata_json"], expected_metadata)
            ):
                raise StorageValidationError(
                    f"datasets.dataset_id '{result.dataset_id}' conflicts with existing dataset metadata"
                )

            for frame in result.frames:
                if frame.dataset_id != result.dataset_id:
                    raise StorageValidationError("all indexed frames must match IndexResult.dataset_id")
                self.upsert_frame(frame)

    def upsert_frame(self, frame: FrameRecord) -> None:
        """Insert one immutable canonical frame or verify an idempotent retry."""

        if self.connection.in_transaction:
            self._upsert_frame_in_transaction(frame)
            return
        with transaction(self.connection):
            self._upsert_frame_in_transaction(frame)

    def _upsert_frame_in_transaction(self, frame: FrameRecord) -> None:
        existing = self.get_frame(frame.dataset_id, frame.frame_id)
        if existing is not None:
            persisted = self._frame_record_from_row(existing)
            if _frame_persistence_projection(persisted) != _frame_persistence_projection(frame):
                raise StorageConflictError(
                    "canonical frame payload conflicts for "
                    f"dataset_id '{frame.dataset_id}' and frame_id '{frame.frame_id}'"
                )
            return

        projection = _frame_persistence_projection(frame)
        self.connection.execute(
            """
            INSERT INTO frames (
                frame_id, dataset_id, native_id, sample_id, image_uri, scene_id, timestamp,
                camera_channel, prev_frame_id, next_frame_id, task_capabilities_json,
                ground_truth_refs_json, metadata_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                frame.frame_id,
                frame.dataset_id,
                frame.native_id,
                frame.sample_id,
                frame.image_uri,
                frame.scene,
                frame.timestamp,
                frame.camera_channel,
                frame.prev_frame_id,
                frame.next_frame_id,
                _json_or_none(projection["task_capabilities"]),
                _json_or_none(projection["ground_truth_refs"]),
                _json_or_none(projection["metadata"]),
            ),
        )

    def get_frame(self, dataset_id: str, frame_id: str) -> sqlite3.Row | None:
        return self.connection.execute(
            "SELECT * FROM frames WHERE dataset_id = ? AND frame_id = ?", (dataset_id, frame_id)
        ).fetchone()

    def get_frame_record(self, dataset_id: str, frame_id: str) -> FrameRecord | None:
        row = self.get_frame(dataset_id, frame_id)
        return self._frame_record_from_row(row) if row is not None else None

    def list_frame_records(self, dataset_id: str) -> list[FrameRecord]:
        rows = self.connection.execute(
            "SELECT * FROM frames WHERE dataset_id = ? ORDER BY frame_id ASC", (dataset_id,)
        ).fetchall()
        return [self._frame_record_from_row(row) for row in rows]

    def count_frames(self, dataset_id: str) -> int:
        row = self.connection.execute(
            "SELECT COUNT(*) AS count FROM frames WHERE dataset_id = ?", (dataset_id,)
        ).fetchone()
        return int(row["count"])

    def delete_dataset(self, dataset_id: str) -> None:
        """Delete Fleet Miner-owned index state only; never touches source files."""
        if self.get_dataset(dataset_id) is None:
            raise StorageNotFoundError(f"dataset '{dataset_id}' does not exist")
        run_ref = self.connection.execute(
            """SELECT 1 FROM runs r LEFT JOIN dataset_partitions p ON p.partition_id = r.partition_id
               WHERE r.dataset_id = ? OR p.current_dataset_id = ? OR p.labeled_source_dataset_id = ? LIMIT 1""",
            (dataset_id, dataset_id, dataset_id),
        ).fetchone()
        if run_ref is not None:
            raise StorageConflictError("Dataset đã được dùng trong một lượt chạy nên không thể xóa.")
        with transaction(self.connection):
            self.connection.execute("DELETE FROM dataset_partitions WHERE current_dataset_id = ? OR labeled_source_dataset_id = ?", (dataset_id, dataset_id))
            self.connection.execute("DELETE FROM frames WHERE dataset_id = ?", (dataset_id,))
            self.connection.execute("DELETE FROM datasets WHERE dataset_id = ?", (dataset_id,))

    def apply_resolved_ground_truth(
        self,
        dataset_id: str,
        frame_id: str,
        task: PerceptionTask,
        refs: Sequence[object],
    ) -> FrameRecord:
        """Idempotently enrich one canonical frame with resolver-confirmed GT."""

        if self.connection.in_transaction:
            return self._apply_resolved_ground_truth_in_transaction(dataset_id, frame_id, task, refs)
        with transaction(self.connection):
            return self._apply_resolved_ground_truth_in_transaction(dataset_id, frame_id, task, refs)

    def _apply_resolved_ground_truth_in_transaction(
        self,
        dataset_id: str,
        frame_id: str,
        task: PerceptionTask,
        refs: Sequence[object],
    ) -> FrameRecord:
        frame = self.get_frame_record(dataset_id, frame_id)
        if frame is None:
            raise StorageNotFoundError(f"frame '{dataset_id}/{frame_id}' does not exist")
        merged = dict(frame.ground_truth_refs or {})
        normalized_refs = tuple(refs)
        existing = merged.get(task)
        if existing is not None:
            if existing != normalized_refs:
                raise StorageConflictError(
                    f"ground truth for frame '{dataset_id}/{frame_id}' and task '{task.value}' conflicts"
                )
            return frame
        merged[task] = normalized_refs
        updated = frame.model_copy(update={"ground_truth_refs": merged})
        self.connection.execute(
            "UPDATE frames SET ground_truth_refs_json = ? WHERE dataset_id = ? AND frame_id = ?",
            (_canonical_json(_frame_persistence_projection(updated)["ground_truth_refs"]), dataset_id, frame_id),
        )
        return updated

    # POST-GATE12 annotation/calibration state.  These records are deliberately
    # separate from immutable canonical frame rows: a user may correct an
    # annotation declaration without re-indexing image identity.
    def save_annotation_source(self, dataset_id: str, *, status: str, annotation_format: str | None,
                               annotation_uri: str | None, use_for_calibration: bool,
                               simulation_mode: bool, validation: Mapping[str, object], descriptor_hash: str) -> None:
        if self.get_dataset(dataset_id) is None:
            raise StorageNotFoundError(f"dataset '{dataset_id}' does not exist")
        with transaction(self.connection):
            self.connection.execute(
                """INSERT INTO dataset_annotation_sources
                   (dataset_id,annotation_status,annotation_format,annotation_uri,use_for_calibration,simulation_mode,validation_json,descriptor_hash)
                   VALUES (?,?,?,?,?,?,?,?)
                   ON CONFLICT(dataset_id) DO UPDATE SET annotation_status=excluded.annotation_status,
                   annotation_format=excluded.annotation_format, annotation_uri=excluded.annotation_uri,
                   use_for_calibration=excluded.use_for_calibration, simulation_mode=excluded.simulation_mode,
                   validation_json=excluded.validation_json, descriptor_hash=excluded.descriptor_hash,
                   updated_at=CURRENT_TIMESTAMP""",
                (dataset_id, status, annotation_format, annotation_uri, int(use_for_calibration), int(simulation_mode),
                 _json_or_none(validation), descriptor_hash),
            )

    def get_annotation_source(self, dataset_id: str) -> dict[str, object] | None:
        row = self.connection.execute("SELECT * FROM dataset_annotation_sources WHERE dataset_id=?", (dataset_id,)).fetchone()
        if row is None:
            return None
        value = dict(row)
        value["validation"] = json.loads(value.pop("validation_json") or "{}")
        value["use_for_calibration"] = bool(value["use_for_calibration"])
        value["simulation_mode"] = bool(value["simulation_mode"])
        return value

    def save_calibration_split(self, *, split_id: str, dataset_id: str, split_hash: str, seed: int,
                               calibration_frame_ids: Sequence[str], mining_frame_ids: Sequence[str], simulation_mode: bool) -> None:
        with transaction(self.connection):
            self.connection.execute(
                """INSERT INTO calibration_splits
                   (split_id,dataset_id,split_hash,seed,calibration_frame_ids_json,mining_frame_ids_json,simulation_mode)
                   VALUES (?,?,?,?,?,?,?)
                   ON CONFLICT(split_hash) DO NOTHING""",
                (split_id, dataset_id, split_hash, seed, json.dumps(sorted(calibration_frame_ids)),
                 json.dumps(sorted(mining_frame_ids)), int(simulation_mode)),
            )

    def get_calibration_split(self, split_id: str) -> dict[str, object] | None:
        row = self.connection.execute("SELECT * FROM calibration_splits WHERE split_id=?", (split_id,)).fetchone()
        if row is None:
            return None
        value = dict(row)
        value["calibration_frame_ids"] = json.loads(value.pop("calibration_frame_ids_json"))
        value["mining_frame_ids"] = json.loads(value.pop("mining_frame_ids_json"))
        value["simulation_mode"] = bool(value["simulation_mode"])
        return value

    def create_calibration_build(self, *, build_id: str, dataset_id: str, split_id: str,
                                 status: str, request: Mapping[str, object]) -> None:
        with transaction(self.connection):
            self.connection.execute(
                """INSERT INTO calibration_builds
                   (build_id,dataset_id,split_id,status,request_json)
                   VALUES (?,?,?,?,?)""",
                (build_id, dataset_id, split_id, status, json.dumps(request, sort_keys=True)),
            )

    def update_calibration_build(self, build_id: str, *, status: str, artifact_id: str | None = None,
                                 error_message: str | None = None) -> None:
        with transaction(self.connection):
            cursor = self.connection.execute(
                """UPDATE calibration_builds
                   SET status=?, artifact_id=?, error_message=?, updated_at=CURRENT_TIMESTAMP
                   WHERE build_id=?""",
                (status, artifact_id, error_message, build_id),
            )
        if cursor.rowcount != 1:
            raise StorageNotFoundError(f"calibration build '{build_id}' does not exist")

    def get_calibration_build(self, build_id: str) -> dict[str, object] | None:
        row = self.connection.execute("SELECT * FROM calibration_builds WHERE build_id=?", (build_id,)).fetchone()
        if row is None:
            return None
        value = dict(row)
        value["request"] = json.loads(value.pop("request_json"))
        return value

    @staticmethod
    def _frame_record_from_row(row: sqlite3.Row) -> FrameRecord:
        raw_metadata = row["metadata_json"]
        metadata = {} if raw_metadata is None else json.loads(raw_metadata)
        if not isinstance(metadata, dict):
            raise StorageValidationError("frames.metadata_json must contain an object")

        raw_timestamp = row["timestamp"]
        if raw_timestamp is None:
            timestamp = None
        elif isinstance(raw_timestamp, int):
            timestamp = raw_timestamp
        elif isinstance(raw_timestamp, float) and raw_timestamp.is_integer():
            timestamp = int(raw_timestamp)
        else:
            raise StorageValidationError("frames.timestamp must contain an integral microsecond value or null")

        native_id = row["native_id"]
        if not isinstance(native_id, str) or not native_id:
            raise StorageValidationError("frames.native_id is required to reconstruct a canonical FrameRecord")
        try:
            return FrameRecord.model_validate(
                {
                    "dataset_id": row["dataset_id"],
                    "frame_id": row["frame_id"],
                    "native_id": native_id,
                    "image_uri": row["image_uri"],
                    "sample_id": row["sample_id"],
                    "scene": row["scene_id"],
                    "timestamp": timestamp,
                    "camera_channel": row["camera_channel"],
                    "prev_frame_id": row["prev_frame_id"],
                    "next_frame_id": row["next_frame_id"],
                    "task_capabilities": json.loads(row["task_capabilities_json"])
                    if row["task_capabilities_json"] is not None
                    else None,
                    "ground_truth_refs": json.loads(row["ground_truth_refs_json"])
                    if row["ground_truth_refs_json"] is not None
                    else None,
                    "metadata": metadata,
                }
            )
        except ValidationError as error:
            raise StorageValidationError(f"invalid canonical frame record: {error}") from error


class DatasetPartitionRepository:
    """Durable, normalized DatasetPartition storage without frame duplication."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def save(
        self,
        partition: DatasetPartition,
        *,
        annotation_config: Mapping[str, object],
        production_eligible: bool,
        evidence: Mapping[str, AnnotationResolutionResult],
    ) -> DatasetPartition:
        if partition.partition_id is None or partition.partition_hash is None:
            raise StorageValidationError("dataset partition must have canonical id and hash")
        if self.connection.in_transaction:
            self._save_in_transaction(partition, annotation_config, production_eligible, evidence)
            return partition
        with transaction(self.connection):
            self._save_in_transaction(partition, annotation_config, production_eligible, evidence)
        return partition

    def _save_in_transaction(
        self,
        partition: DatasetPartition,
        annotation_config: Mapping[str, object],
        production_eligible: bool,
        evidence: Mapping[str, AnnotationResolutionResult],
    ) -> None:
        assert partition.partition_id is not None
        expected_config = _canonical_json(annotation_config)
        existing = self.connection.execute(
            "SELECT * FROM dataset_partitions WHERE partition_id = ?", (partition.partition_id,)
        ).fetchone()
        if existing is not None:
            self._assert_same_partition(existing, partition, expected_config, production_eligible, evidence)
            return
        self.connection.execute(
            """
            INSERT INTO dataset_partitions (
                partition_id, partition_hash, schema_version, perception_task, organization,
                current_dataset_id, labeled_source_dataset_id, annotation_provenance_json,
                annotation_config_json, production_eligible
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                partition.partition_id,
                partition.partition_hash,
                partition.schema_version,
                partition.perception_task.value,
                partition.organization.value,
                partition.current_dataset_id,
                partition.labeled_source_dataset_id,
                _canonical_json(partition.annotation_provenance.model_dump(mode="json")),
                expected_config,
                int(production_eligible),
            ),
        )
        label_dataset_id = partition.labeled_source_dataset_id or partition.current_dataset_id
        members = [
            (partition.partition_id, frame_id, label_dataset_id, "L", ordinal)
            for ordinal, frame_id in enumerate(partition.labeled_frame_ids)
        ] + [
            (partition.partition_id, frame_id, partition.current_dataset_id, "U", ordinal)
            for ordinal, frame_id in enumerate(partition.unlabeled_frame_ids)
        ]
        self.connection.executemany(
            "INSERT INTO dataset_partition_members (partition_id, frame_id, dataset_id, role, ordinal) VALUES (?, ?, ?, ?, ?)",
            members,
        )
        for frame_id, result in evidence.items():
            if result.outcome not in {AnnotationResolutionOutcome.VALID, AnnotationResolutionOutcome.MISSING}:
                raise StorageValidationError("only valid or missing annotation evidence can be persisted")
            if result.provenance is None:
                raise StorageValidationError("partition annotation evidence requires provenance")
            self.connection.execute(
                """
                INSERT INTO dataset_partition_annotation_evidence
                    (partition_id, frame_id, outcome, provenance_json, evidence_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    partition.partition_id,
                    frame_id,
                    result.outcome.value,
                    _canonical_json(result.provenance.model_dump(mode="json")),
                    _canonical_json(result.evidence),
                ),
            )

    def _assert_same_partition(
        self,
        row: sqlite3.Row,
        partition: DatasetPartition,
        annotation_config_json: str,
        production_eligible: bool,
        evidence: Mapping[str, AnnotationResolutionResult],
    ) -> None:
        expected = {
            "partition_hash": partition.partition_hash,
            "schema_version": partition.schema_version,
            "perception_task": partition.perception_task.value,
            "organization": partition.organization.value,
            "current_dataset_id": partition.current_dataset_id,
            "labeled_source_dataset_id": partition.labeled_source_dataset_id,
            "annotation_provenance_json": _canonical_json(partition.annotation_provenance.model_dump(mode="json")),
            "annotation_config_json": annotation_config_json,
            "production_eligible": int(production_eligible),
        }
        if any(row[key] != value for key, value in expected.items()):
            raise StorageConflictError(f"dataset partition '{partition.partition_id}' conflicts with existing content")
        restored = self.get(partition.partition_id)
        if restored != partition:
            raise StorageConflictError(f"dataset partition '{partition.partition_id}' membership conflicts with existing content")
        persisted_evidence = self.get_evidence(partition.partition_id)
        expected_evidence = {
            key: {
                "outcome": value.outcome.value,
                "provenance": value.provenance.model_dump(mode="json") if value.provenance else None,
                "evidence": value.evidence,
            }
            for key, value in evidence.items()
        }
        if expected_evidence != persisted_evidence:
            raise StorageConflictError(f"dataset partition '{partition.partition_id}' evidence conflicts with existing content")

    def get(self, partition_id: str) -> DatasetPartition | None:
        row = self.connection.execute(
            "SELECT * FROM dataset_partitions WHERE partition_id = ?", (partition_id,)
        ).fetchone()
        if row is None:
            return None
        members = self.connection.execute(
            "SELECT frame_id, role FROM dataset_partition_members WHERE partition_id = ? ORDER BY role, ordinal",
            (partition_id,),
        ).fetchall()
        return DatasetPartition.model_validate(
            {
                "partition_id": row["partition_id"],
                "partition_hash": row["partition_hash"],
                "schema_version": row["schema_version"],
                "perception_task": row["perception_task"],
                "organization": row["organization"],
                "current_dataset_id": row["current_dataset_id"],
                "labeled_source_dataset_id": row["labeled_source_dataset_id"],
                "labeled_frame_ids": tuple(item["frame_id"] for item in members if item["role"] == "L"),
                "unlabeled_frame_ids": tuple(item["frame_id"] for item in members if item["role"] == "U"),
                "annotation_provenance": json.loads(row["annotation_provenance_json"]),
            }
        )

    def get_metadata(self, partition_id: str) -> dict[str, object] | None:
        row = self.connection.execute(
            "SELECT annotation_config_json, production_eligible FROM dataset_partitions WHERE partition_id = ?",
            (partition_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "annotation_config": json.loads(row["annotation_config_json"]),
            "production_eligible": bool(row["production_eligible"]),
        }

    def get_evidence(self, partition_id: str) -> dict[str, dict[str, object]]:
        rows = self.connection.execute(
            """
            SELECT frame_id, outcome, provenance_json, evidence_json
            FROM dataset_partition_annotation_evidence WHERE partition_id = ? ORDER BY frame_id
            """,
            (partition_id,),
        ).fetchall()
        return {
            row["frame_id"]: {
                "outcome": row["outcome"],
                "provenance": json.loads(row["provenance_json"]),
                "evidence": json.loads(row["evidence_json"]),
            }
            for row in rows
        }


class RunRepository:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def create_run_config(
        self,
        config_id: str,
        config_version: str,
        config_hash: str,
        config: Mapping[str, object],
    ) -> None:
        self.connection.execute(
            """
            INSERT INTO run_configs (config_id, config_version, config_hash, config_json)
            VALUES (?, ?, ?, ?)
            """,
            (config_id, config_version, config_hash, _canonical_json(config)),
        )

    def get_config_by_hash(self, config_hash: str) -> sqlite3.Row | None:
        return self.connection.execute("SELECT * FROM run_configs WHERE config_hash = ?", (config_hash,)).fetchone()

    def get_run_config(self, config_id: str) -> sqlite3.Row | None:
        return self.connection.execute("SELECT * FROM run_configs WHERE config_id = ?", (config_id,)).fetchone()

    def create_run(
        self,
        run_id: str,
        dataset_id: str,
        config_id: str,
        *,
        model_name: str,
        model_version: str,
        encoder_name: str,
        encoder_version: str,
        partition_id: str | None = None,
        status: str = "CREATED",
        started_at: str | None = None,
        completed_at: str | None = None,
    ) -> None:
        self.connection.execute(
            """
            INSERT INTO runs (
                run_id, dataset_id, partition_id, config_id, model_name, model_version,
                encoder_name, encoder_version, status, started_at, completed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                dataset_id,
                partition_id,
                config_id,
                model_name,
                model_version,
                encoder_name,
                encoder_version,
                status,
                started_at,
                completed_at,
            ),
        )

    def get_run(self, run_id: str) -> sqlite3.Row | None:
        return self.connection.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()

    def get_review_run(self, run_id: str) -> sqlite3.Row | None:
        """Return bounded persisted identity and canonical lifecycle state for Review."""

        return self.connection.execute(
            """
            SELECT r.run_id, r.dataset_id, r.partition_id, r.model_name, r.model_version,
                   json_extract(rc.config_json, '$.selection.top_k') AS requested_top_k,
                   json_extract(rc.config_json, '$.selection.strategy') AS selection_strategy,
                   json_extract(rc.config_json, '$.selection.seed') AS selection_seed,
                   r.status AS legacy_status, cp.state AS checkpoint_state,
                   rpc.perception_task, rpc.model_id, rpc.model_family,
                   rpc.model_version AS perception_model_version, rpc.architecture,
                   rpc.variant, rpc.checkpoint_kind, rpc.verification_fingerprint,
                   rpc.uncertainty_method, rpc.calibration_status,
                   rpc.calibration_artifact_id
            FROM runs r
            JOIN run_configs rc ON rc.config_id = r.config_id
            LEFT JOIN run_checkpoints cp ON cp.run_id = r.run_id
            LEFT JOIN run_perception_configs rpc ON rpc.run_id = r.run_id
            WHERE r.run_id = ?
            """,
            (run_id,),
        ).fetchone()

    def list_runs(self, *, dataset_id: str | None = None) -> list[sqlite3.Row]:
        if dataset_id is None:
            return list(self.connection.execute("SELECT * FROM runs ORDER BY created_at ASC, run_id ASC"))
        return list(
            self.connection.execute(
                "SELECT * FROM runs WHERE dataset_id = ? ORDER BY created_at ASC, run_id ASC", (dataset_id,)
            )
        )

    def list_history_rows(
        self,
        *,
        offset: int = 0,
        limit: int = 25,
        status: str | None = None,
        dataset_id: str | None = None,
        task: str | None = None,
    ) -> tuple[list[sqlite3.Row], int]:
        filters = ["1 = 1"]
        values: list[object] = []
        if status is not None:
            filters.append("LOWER(r.status) = LOWER(?)")
            values.append(status)
        if dataset_id is not None:
            filters.append("r.dataset_id = ?")
            values.append(dataset_id)
        if task is not None:
            filters.append("rpc.perception_task = ?")
            values.append(task)
        where = " AND ".join(filters)
        total = self.connection.execute(
            f"SELECT COUNT(*) AS count FROM runs r LEFT JOIN run_perception_configs rpc ON rpc.run_id = r.run_id WHERE {where}",
            tuple(values),
        ).fetchone()
        rows = self.connection.execute(
            f"""
            WITH selected AS (
                SELECT rf.run_id, COUNT(*) AS selected_count
                FROM run_frames rf
                JOIN selection_results sr ON sr.run_frame_id = rf.run_frame_id AND sr.selected = 1
                GROUP BY rf.run_id
            ), review_latest AS (
                SELECT rf.run_id,
                       SUM(CASE WHEN lrd.decision IN ('APPROVE', 'REJECT') THEN 1 ELSE 0 END) AS reviewed_count,
                       SUM(CASE WHEN lrd.decision = 'APPROVE' THEN 1 ELSE 0 END) AS approved_count,
                       SUM(CASE WHEN lrd.decision = 'REJECT' THEN 1 ELSE 0 END) AS rejected_count
                FROM run_frames rf
                JOIN selection_results sr ON sr.run_frame_id = rf.run_frame_id AND sr.selected = 1
                LEFT JOIN latest_review_decisions lrd ON lrd.run_frame_id = rf.run_frame_id
                GROUP BY rf.run_id
            ), review_activity AS (
                SELECT rf.run_id, MIN(rd.created_at) AS review_started_at, MAX(rd.updated_at) AS review_updated_at
                FROM run_frames rf
                JOIN selection_results sr ON sr.run_frame_id = rf.run_frame_id AND sr.selected = 1
                JOIN review_decisions rd ON rd.run_frame_id = rf.run_frame_id
                GROUP BY rf.run_id
            ), latest_labeling AS (
                SELECT batch_id, labeling_job_id, state,
                       ROW_NUMBER() OVER (PARTITION BY batch_id ORDER BY updated_at DESC, labeling_job_id DESC) AS rn
                FROM labeling_jobs
            )
            SELECT r.run_id, r.dataset_id, r.config_id, r.model_name, r.model_version,
                   r.status, r.created_at, d.name AS dataset_name, d.dataset_type,
                   rpc.perception_task, rpc.model_id, rpc.model_family,
                   rpc.model_version AS perception_model_version,
                   rc.config_json,
                   cp.current_stage,
                   COALESCE(selected.selected_count, 0) AS selected_count,
                   COALESCE(review_latest.reviewed_count, 0) AS reviewed_count,
                   COALESCE(review_latest.approved_count, 0) AS approved_count,
                   COALESCE(review_latest.rejected_count, 0) AS rejected_count,
                   COALESCE(selected.selected_count, 0) - COALESCE(review_latest.reviewed_count, 0) AS pending_count,
                   review_activity.review_started_at, review_activity.review_updated_at,
                   CASE WHEN UPPER(r.status) = 'COMPLETED' AND COALESCE(selected.selected_count, 0) > 0
                        THEN 1 ELSE 0 END AS review_ready,
                   b.batch_id, b.status AS batch_status,
                   ll.labeling_job_id, ll.state AS labeling_state
            FROM runs r
            JOIN datasets d ON d.dataset_id = r.dataset_id
            LEFT JOIN run_configs rc ON rc.config_id = r.config_id
            LEFT JOIN run_perception_configs rpc ON rpc.run_id = r.run_id
            LEFT JOIN run_checkpoints cp ON cp.run_id = r.run_id
            LEFT JOIN selected ON selected.run_id = r.run_id
            LEFT JOIN review_latest ON review_latest.run_id = r.run_id
            LEFT JOIN review_activity ON review_activity.run_id = r.run_id
            LEFT JOIN batches b ON b.run_id = r.run_id
            LEFT JOIN latest_labeling ll ON ll.batch_id = b.batch_id AND ll.rn = 1
            WHERE {where}
            ORDER BY r.created_at DESC, r.run_id ASC
            LIMIT ? OFFSET ?
            """,
            (*values, limit, offset),
        ).fetchall()
        return list(rows), int(total["count"])

    def update_run_status(
        self,
        run_id: str,
        status: str,
        *,
        started_at: str | None = None,
        completed_at: str | None = None,
    ) -> None:
        cursor = self.connection.execute(
            """
            UPDATE runs
            SET status = ?,
                started_at = COALESCE(?, started_at),
                completed_at = COALESCE(?, completed_at)
            WHERE run_id = ?
            """,
            (status, started_at, completed_at, run_id),
        )
        if cursor.rowcount != 1:
            raise StorageNotFoundError(f"runs.run_id '{run_id}' does not exist")
    def save_perception_config(
        self,
        run_id: str,
        *,
        perception_task: str,
        model_id: str,
        model_family: str,
        model_version: str,
        config_version: str,
        checkpoint_ref: str | None = None,
        config_hash: str | None = None,
        architecture: str | None = None,
        variant: str | None = None,
        checkpoint_kind: str | None = None,
        verification_version: str | None = None,
        verification_fingerprint: str | None = None,
        declared_capabilities: Mapping[str, object] | None = None,
        verified_capabilities: Mapping[str, object] | None = None,
        uncertainty_method: str | None = None,
        calibration_required: bool | None = None,
        calibration_status: str | None = None,
        calibration_identity: Mapping[str, object] | None = None,
        calibration_artifact_id: str | None = None,
    ) -> None:
        """Persist V2 task/model identity without modifying the legacy runs table."""
        self.connection.execute(
            """
            INSERT INTO run_perception_configs (
                run_id, perception_task, model_id, model_family, model_version,
                checkpoint_ref, config_hash, config_version, architecture, variant,
                checkpoint_kind, verification_version, verification_fingerprint,
                declared_capabilities_json, verified_capabilities_json, uncertainty_method,
                calibration_required, calibration_status, calibration_identity_json,
                calibration_artifact_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                perception_task = excluded.perception_task,
                model_id = excluded.model_id,
                model_family = excluded.model_family,
                model_version = excluded.model_version,
                checkpoint_ref = excluded.checkpoint_ref,
                config_hash = excluded.config_hash,
                config_version = excluded.config_version,
                architecture = excluded.architecture,
                variant = excluded.variant,
                checkpoint_kind = excluded.checkpoint_kind,
                verification_version = excluded.verification_version,
                verification_fingerprint = excluded.verification_fingerprint,
                declared_capabilities_json = excluded.declared_capabilities_json,
                verified_capabilities_json = excluded.verified_capabilities_json,
                uncertainty_method = excluded.uncertainty_method,
                calibration_required = excluded.calibration_required,
                calibration_status = excluded.calibration_status,
                calibration_identity_json = excluded.calibration_identity_json,
                calibration_artifact_id = excluded.calibration_artifact_id
            """,
            (
                run_id, perception_task, model_id, model_family, model_version,
                checkpoint_ref, config_hash, config_version, architecture, variant,
                checkpoint_kind, verification_version, verification_fingerprint,
                None if declared_capabilities is None else _canonical_json(declared_capabilities),
                None if verified_capabilities is None else _canonical_json(verified_capabilities),
                uncertainty_method,
                None if calibration_required is None else int(calibration_required),
                calibration_status,
                None if calibration_identity is None else _canonical_json(calibration_identity),
                calibration_artifact_id,
            ),
        )

    def get_perception_config(self, run_id: str) -> sqlite3.Row | None:
        return self.connection.execute(
            "SELECT * FROM run_perception_configs WHERE run_id = ?", (run_id,)
        ).fetchone()

    def ensure_perception_config(
        self,
        run_id: str,
        *,
        perception_task: str,
        model_id: str,
        model_family: str,
        model_version: str,
        config_version: str,
        checkpoint_ref: str | None = None,
        config_hash: str | None = None,
        architecture: str | None = None,
        variant: str | None = None,
        checkpoint_kind: str | None = None,
        verification_version: str | None = None,
        verification_fingerprint: str | None = None,
        declared_capabilities: Mapping[str, object] | None = None,
        verified_capabilities: Mapping[str, object] | None = None,
        uncertainty_method: str | None = None,
        calibration_required: bool | None = None,
        calibration_status: str | None = None,
        calibration_identity: Mapping[str, object] | None = None,
        calibration_artifact_id: str | None = None,
    ) -> None:
        """Reuse the existing v2 writer while protecting a run's identity."""

        existing = self.get_perception_config(run_id)
        save_args = {
            "perception_task": perception_task,
            "model_id": model_id,
            "model_family": model_family,
            "model_version": model_version,
            "checkpoint_ref": checkpoint_ref,
            "config_hash": config_hash,
            "config_version": config_version,
            "architecture": architecture,
            "variant": variant,
            "checkpoint_kind": checkpoint_kind,
            "verification_version": verification_version,
            "verification_fingerprint": verification_fingerprint,
            "declared_capabilities": declared_capabilities,
            "verified_capabilities": verified_capabilities,
            "uncertainty_method": uncertainty_method,
            "calibration_required": calibration_required,
            "calibration_status": calibration_status,
            "calibration_identity": calibration_identity,
            "calibration_artifact_id": calibration_artifact_id,
        }
        expected = {
            "perception_task": perception_task,
            "model_id": model_id,
            "model_family": model_family,
            "model_version": model_version,
            "checkpoint_ref": checkpoint_ref,
            "config_hash": config_hash,
            "config_version": config_version,
            "architecture": architecture,
            "variant": variant,
            "checkpoint_kind": checkpoint_kind,
            "verification_version": verification_version,
            "verification_fingerprint": verification_fingerprint,
            "declared_capabilities_json": None if declared_capabilities is None else _canonical_json(declared_capabilities),
            "verified_capabilities_json": None if verified_capabilities is None else _canonical_json(verified_capabilities),
            "uncertainty_method": uncertainty_method,
            "calibration_required": None if calibration_required is None else int(calibration_required),
            "calibration_status": calibration_status,
            "calibration_identity_json": None if calibration_identity is None else _canonical_json(calibration_identity),
            "calibration_artifact_id": calibration_artifact_id,
        }
        if existing is None:
            self.save_perception_config(run_id, **save_args)
            return
        snapshot_keys = {
            "architecture", "variant", "checkpoint_kind", "verification_version",
            "verification_fingerprint", "declared_capabilities_json",
            "verified_capabilities_json", "uncertainty_method", "calibration_required",
            "calibration_status", "calibration_identity_json", "calibration_artifact_id",
        }
        comparisons = (
            (key, value)
            for key, value in expected.items()
            if key not in snapshot_keys or value is not None
        )
        if any(existing[key] != value for key, value in comparisons):
            raise StorageConflictError(f"run_perception_configs.run_id '{run_id}' conflicts with existing identity")

    def update_calibration_lifecycle(
        self, run_id: str, *, status: str, artifact_id: str | None
    ) -> None:
        """Narrow G3 lifecycle transition; artifact identity remains immutable."""

        existing = self.get_perception_config(run_id)
        if existing is None or not existing["calibration_identity_json"]:
            raise StorageNotFoundError(f"run_perception_configs.run_id '{run_id}' has no calibration lifecycle")
        current = existing["calibration_status"]
        if current == "ready" and status == "ready" and existing["calibration_artifact_id"] == artifact_id:
            return
        if current != "pending_build" or status not in {"ready", "failed"}:
            raise StorageConflictError("invalid immutable calibration lifecycle transition")
        if status == "ready" and not artifact_id:
            raise StorageConflictError("ready calibration lifecycle requires an artifact id")
        self.connection.execute(
            "UPDATE run_perception_configs SET calibration_status = ?, calibration_artifact_id = ? WHERE run_id = ?",
            (status, artifact_id, run_id),
        )

    def reset_calibration_for_retry(self, run_id: str) -> None:
        """Narrow G4 re-arm of the immutable G3 identity after build failure."""

        existing = self.get_perception_config(run_id)
        if existing is None or existing["calibration_status"] != "failed":
            raise StorageConflictError("calibration lifecycle is not failed")
        self.connection.execute(
            "UPDATE run_perception_configs SET calibration_status = 'pending_build', calibration_artifact_id = NULL WHERE run_id = ?",
            (run_id,),
        )

    def create_run_frame(
        self,
        run_id: str,
        dataset_id: str,
        frame_id: str,
        *,
        schema_version: str,
        processing_status: str,
        processed_at: str,
        error_code: str | None = None,
        error_message: str | None = None,
        retryable: bool = False,
        retry_count: int = 0,
        failed_stage: str | None = None,
        raw_record_json: str | None = None,
    ) -> int:
        cursor = self.connection.execute(
            """
            INSERT INTO run_frames (
                run_id, dataset_id, frame_id, schema_version, processing_status, error_code, error_message,
                retryable, retry_count, failed_stage, processed_at, raw_record_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                dataset_id,
                frame_id,
                schema_version,
                processing_status,
                error_code,
                error_message,
                int(retryable),
                retry_count,
                failed_stage,
                processed_at,
                raw_record_json,
            ),
        )
        return int(cursor.lastrowid)

    def ensure_run_frame(
        self,
        run_id: str,
        dataset_id: str,
        frame_id: str,
        *,
        schema_version: str = "2.0.0",
        processing_status: str = "PENDING",
        processed_at: str | None = None,
    ) -> int:
        """Create or reuse the sole durable run/frame identity."""

        if processed_at is None:
            processed_at = _now_iso()
        self.connection.execute(
            """
            INSERT INTO run_frames (run_id, dataset_id, frame_id, schema_version, processing_status, processed_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, dataset_id, frame_id) DO NOTHING
            """,
            (run_id, dataset_id, frame_id, schema_version, processing_status, processed_at),
        )
        run_frame_id = self.get_run_frame_id(run_id, dataset_id, frame_id)
        if run_frame_id is None:
            raise StorageNotFoundError("unable to establish run frame identity")
        return run_frame_id

    def get_run_frame_id(self, run_id: str, dataset_id: str, frame_id: str) -> int | None:
        row = self.connection.execute(
            "SELECT run_frame_id FROM run_frames WHERE run_id = ? AND dataset_id = ? AND frame_id = ?",
            (run_id, dataset_id, frame_id),
        ).fetchone()
        if row is None:
            return None
        return int(row["run_frame_id"])


class AIOutputRepository:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def save_ai_output(self, record: JsonMapping) -> int:
        """Persist one canonical AI output record in a single transaction."""
        raw_source = _canonical_json(record)
        try:
            canonical = CanonicalAIOutput.model_validate(record)
        except ValidationError as exc:
            raise StorageValidationError(f"invalid canonical AI output: {exc}") from exc

        # Canonical JSON is only a durable projection; equality is semantic and
        # compares parsed normalized objects, never serialized byte strings.
        record = canonical.model_dump(mode="json")
        raw_record_json = raw_source
        provenance = _require_mapping(record.get("provenance"), "provenance")
        frame = _require_mapping(record.get("frame"), "frame")
        frame_record = canonical.frame
        processing = _require_mapping(record.get("processing"), "processing")

        run_id = _require_text(provenance.get("run_id"), "provenance.run_id")
        dataset_id = _require_text(frame.get("dataset_id"), "frame.dataset_id")
        run = self.connection.execute(
            "SELECT dataset_id FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if run is None:
            raise StorageNotFoundError(f"runs.run_id '{run_id}' does not exist")
        if run["dataset_id"] != dataset_id:
            raise StorageValidationError("canonical frame.dataset_id must match the selection run dataset_id")

        with transaction(self.connection):
            perception_output = _require_mapping(record.get("perception_output"), "perception_output")
            task_type = _require_text(perception_output.get("task_type"), "perception_output.task_type")
            runs = RunRepository(self.connection)
            runs.ensure_perception_config(
                run_id,
                perception_task=task_type,
                model_id=provenance.get("model_id") if isinstance(provenance.get("model_id"), str) else _require_text(provenance.get("model_name"), "provenance.model_name"),
                model_family=provenance.get("model_family") if isinstance(provenance.get("model_family"), str) else _require_text(provenance.get("model_name"), "provenance.model_name"),
                model_version=_require_text(provenance.get("model_version"), "provenance.model_version"),
                checkpoint_ref=provenance.get("checkpoint_ref") if isinstance(provenance.get("checkpoint_ref"), str) else None,
                config_hash=provenance.get("config_hash") if isinstance(provenance.get("config_hash"), str) else None,
                config_version=_require_text(provenance.get("config_version"), "provenance.config_version"),
            )
            DatasetRepository(self.connection).upsert_frame(frame_record)
            run_frame_id = runs.ensure_run_frame(
                run_id,
                dataset_id,
                _require_text(frame.get("frame_id"), "frame.frame_id"),
                schema_version=_require_text(provenance.get("schema_version"), "provenance.schema_version"),
                processing_status=_require_text(processing.get("status"), "processing.status"),
                processed_at=_require_text(provenance.get("processed_at"), "provenance.processed_at"),
            )
            existing = self.connection.execute(
                "SELECT raw_record_json FROM run_frames WHERE run_frame_id = ?", (run_frame_id,)
            ).fetchone()
            if existing is None:
                raise StorageNotFoundError(f"run_frames.run_frame_id {run_frame_id} does not exist")
            if existing["raw_record_json"] is not None:
                try:
                    persisted = CanonicalAIOutput.model_validate(
                        json.loads(existing["raw_record_json"])
                    ).model_dump(mode="json")
                except (json.JSONDecodeError, ValidationError) as error:
                    raise StorageValidationError("persisted canonical AI output is invalid") from error
                if _canonical_output_semantic_projection(persisted) == _canonical_output_semantic_projection(record):
                    return run_frame_id
                raise StorageConflictError(
                    f"run frame '{run_id}/{dataset_id}/{frame['frame_id']}' already has a different AI output"
                )
            child_count = self.connection.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM perception_outputs WHERE run_frame_id = ?) +
                    (SELECT COUNT(*) FROM uncertainty_results WHERE run_frame_id = ?) +
                    (SELECT COUNT(*) FROM predictions WHERE run_frame_id = ?) AS count
                """,
                (run_frame_id, run_frame_id, run_frame_id),
            ).fetchone()["count"]
            if child_count:
                raise StorageConflictError(f"run frame {run_frame_id} has child records without a canonical payload")
            self.connection.execute(
                """
                UPDATE run_frames
                SET schema_version = ?, processing_status = ?, error_code = ?, error_message = ?,
                    retryable = ?, retry_count = ?, failed_stage = ?, processed_at = ?, raw_record_json = ?
                WHERE run_frame_id = ?
                """,
                (
                    _require_text(provenance.get("schema_version"), "provenance.schema_version"),
                    _require_text(processing.get("status"), "processing.status"),
                    processing.get("error_code") if isinstance(processing.get("error_code"), str) else None,
                    processing.get("error_message") if isinstance(processing.get("error_message"), str) else None,
                    _bool_to_int(processing.get("retryable"), "processing.retryable"),
                    processing.get("retry_count") if isinstance(processing.get("retry_count"), int) else 0,
                    processing.get("failed_stage") if isinstance(processing.get("failed_stage"), str) else None,
                    _require_text(provenance.get("processed_at"), "provenance.processed_at"),
                    raw_record_json,
                    run_frame_id,
                ),
            )
            self._save_quality(run_frame_id, record.get("quality"))
            self._save_perception_output(run_frame_id, perception_output)
            self._save_predictions(run_frame_id, record.get("predictions", []))
            self._save_uncertainty_result(run_frame_id, record.get("uncertainty_result"))
            self._save_embedding(run_frame_id, record.get("embedding"))
            self._save_scores(run_frame_id, record.get("scores"))
            self._save_selection(run_frame_id, run_id, record.get("selection"))
            return run_frame_id

    def get_raw_record(self, run_frame_id: int) -> JsonMapping | None:
        row = self.connection.execute(
            "SELECT raw_record_json FROM run_frames WHERE run_frame_id = ?",
            (run_frame_id,),
        ).fetchone()
        if row is None or row["raw_record_json"] is None:
            return None
        value = json.loads(row["raw_record_json"])
        return _require_mapping(value, "raw_record_json")

    def get_ai_output(self, run_id: str, dataset_id: str, frame_id: str) -> JsonMapping | None:
        """Return the canonical payload, sourcing V2 task output from generic tables."""
        row = self.connection.execute(
            """
            SELECT rf.raw_record_json, po.output_json, ur.task_type AS uncertainty_task_type,
                   ur.method, ur.status, ur.frame_score_raw, ur.frame_score_normalized,
                   ur.uncertainty_map_ref_json, ur.instance_scores_json, ur.components_json,
                   ur.method_config_version, ur.model_id, ur.model_version, ur.config_hash
            FROM run_frames rf
            LEFT JOIN perception_outputs po USING (run_frame_id)
            LEFT JOIN uncertainty_results ur USING (run_frame_id)
            WHERE run_id = ? AND dataset_id = ? AND frame_id = ?
            """,
            (run_id, dataset_id, frame_id),
        ).fetchone()
        if row is None or row["raw_record_json"] is None:
            return None
        payload = dict(_require_mapping(json.loads(row["raw_record_json"]), "raw_record_json"))
        if row["output_json"] is None:
            return None
        raw_uncertainty = payload.get("uncertainty_result")
        payload["perception_output"] = _require_mapping(json.loads(row["output_json"]), "perception_outputs.output_json")
        if row["uncertainty_task_type"] is not None:
            result: dict[str, object] = {
                "task_type": row["uncertainty_task_type"], "method": row["method"], "status": row["status"],
                "frame_score_raw": row["frame_score_raw"], "frame_score_normalized": row["frame_score_normalized"],
                "components": json.loads(row["components_json"]),
            }
            if row["uncertainty_map_ref_json"] or (
                isinstance(raw_uncertainty, Mapping) and "uncertainty_map_ref" in raw_uncertainty
            ):
                result["uncertainty_map_ref"] = (
                    json.loads(row["uncertainty_map_ref_json"])
                    if row["uncertainty_map_ref_json"]
                    else None
                )
            instance_scores = json.loads(row["instance_scores_json"])
            if instance_scores or (isinstance(raw_uncertainty, Mapping) and "instance_scores" in raw_uncertainty):
                result["instance_scores"] = instance_scores
            for key in ("method_config_version", "model_id", "model_version", "config_hash"):
                if row[key] is not None:
                    result[key] = row[key]
            payload["uncertainty_result"] = result
        else:
            payload["uncertainty_result"] = None
        try:
            # Validate while preserving the stored canonical payload shape for historic runs.
            CanonicalAIOutput.model_validate(payload)
            return payload
        except ValidationError as error:
            raise StorageValidationError(f"persisted canonical AI output is invalid: {error}") from error

    def list_selected_outputs(self, run_id: str) -> list[JsonMapping]:
        """List selected canonical records in their persisted selection-rank order."""
        rows = self.connection.execute(
            """
            SELECT run_frames.dataset_id, run_frames.frame_id
            FROM run_frames
            JOIN selection_results USING (run_frame_id)
            WHERE run_frames.run_id = ? AND selection_results.selected = 1
            ORDER BY selection_results.rank ASC, run_frames.run_frame_id ASC
            """,
            (run_id,),
        ).fetchall()
        outputs: list[JsonMapping] = []
        for row in rows:
            output = self.get_ai_output(run_id, row["dataset_id"], row["frame_id"])
            if output is not None:
                outputs.append(output)
        return outputs

    def list_selected_candidate_rows(
        self, run_id: str, *, offset: int = 0, limit: int | None = None, decision: str | None = None
    ) -> list[sqlite3.Row]:
        """Return selected identities in persisted selection order."""

        sql = """
            SELECT rf.run_frame_id, rf.run_id, rf.dataset_id, rf.frame_id,
                   sr.rank, sr.preselection_rank, sr.preselection_pool_size, sr.final_score,
                   sr.diversity_score, sr.rare_case_score, sr.rare_case_used, sr.selection_route,
                   sr.duplicate_status, sr.similarity_value, sr.temporal_status, sr.fallback_reason,
                   fs.base_priority_score,
                   fs.novelty_raw, fs.novelty_normalized, fs.novelty_method,
                   fs.rarity_raw, fs.rarity_normalized, fs.rarity_method,
                   ur.status AS uncertainty_status, ur.frame_score_raw AS uncertainty_raw,
                   ur.frame_score_normalized AS uncertainty_normalized,
                   ur.method AS uncertainty_method, po.task_type AS output_task,
                   rpc.perception_task AS configured_task
            FROM run_frames rf
            JOIN selection_results sr USING (run_frame_id)
            LEFT JOIN frame_scores fs USING (run_frame_id)
            LEFT JOIN uncertainty_results ur USING (run_frame_id)
            LEFT JOIN perception_outputs po USING (run_frame_id)
            LEFT JOIN run_perception_configs rpc ON rpc.run_id = rf.run_id
            LEFT JOIN latest_review_decisions lrd ON lrd.run_frame_id = rf.run_frame_id
            WHERE rf.run_id = ? AND sr.selected = 1
        """
        params: list[object] = [run_id]
        if decision is not None:
            sql += " AND COALESCE(lrd.decision, 'PENDING') = ?"
            params.append(decision)
        sql += " ORDER BY sr.rank ASC, rf.run_frame_id ASC"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        elif offset:
            sql += " LIMIT -1 OFFSET ?"
            params.append(offset)
        return list(self.connection.execute(sql, tuple(params)))

    def count_selected_candidates(self, run_id: str, *, decision: str | None = None) -> int:
        sql = """
            SELECT COUNT(*) AS count
            FROM run_frames rf
            JOIN selection_results sr USING (run_frame_id)
            LEFT JOIN latest_review_decisions lrd ON lrd.run_frame_id = rf.run_frame_id
            WHERE rf.run_id = ? AND sr.selected = 1
        """
        params: list[object] = [run_id]
        if decision is not None:
            sql += " AND COALESCE(lrd.decision, 'PENDING') = ?"
            params.append(decision)
        row = self.connection.execute(
            sql, tuple(params),
        ).fetchone()
        return int(row["count"])

    def get_selected_candidate(self, run_id: str, dataset_id: str, frame_id: str) -> sqlite3.Row | None:
        return self.connection.execute(
            """
            SELECT rf.run_frame_id, rf.run_id, rf.dataset_id, rf.frame_id,
                   sr.rank, sr.preselection_rank, sr.preselection_pool_size, sr.final_score,
                   sr.diversity_score, sr.rare_case_score, sr.rare_case_used, sr.selection_route,
                   sr.duplicate_status, sr.similarity_value, sr.temporal_status, sr.fallback_reason,
                   fs.base_priority_score,
                   fs.novelty_raw, fs.novelty_normalized, fs.novelty_method,
                   fs.rarity_raw, fs.rarity_normalized, fs.rarity_method,
                   ur.status AS uncertainty_status, ur.frame_score_raw AS uncertainty_raw,
                   ur.frame_score_normalized AS uncertainty_normalized,
                   ur.method AS uncertainty_method, po.task_type AS output_task,
                   rpc.perception_task AS configured_task
            FROM run_frames rf
            JOIN selection_results sr USING (run_frame_id)
            LEFT JOIN frame_scores fs USING (run_frame_id)
            LEFT JOIN uncertainty_results ur USING (run_frame_id)
            LEFT JOIN perception_outputs po USING (run_frame_id)
            LEFT JOIN run_perception_configs rpc ON rpc.run_id = rf.run_id
            WHERE rf.run_id = ? AND rf.dataset_id = ? AND rf.frame_id = ?
              AND sr.selected = 1
            """,
            (run_id, dataset_id, frame_id),
        ).fetchone()

    def get_selection_reason_codes(self, run_frame_id: int) -> tuple[str, ...]:
        rows = self.connection.execute(
            "SELECT reason_code FROM selection_reason_codes WHERE run_frame_id = ?",
            (run_frame_id,),
        ).fetchall()
        return tuple(str(row["reason_code"]) for row in rows)

    def _save_perception_output(self, run_frame_id: int, value: JsonMapping) -> None:
        artifact_refs = _collect_artifact_references(value)
        self.connection.execute(
            """
            INSERT INTO perception_outputs (run_frame_id, task_type, output_json, artifact_refs_json)
            VALUES (?, ?, ?, ?)
            """,
            (run_frame_id, _require_text(value.get("task_type"), "perception_output.task_type"), _canonical_json(value), _canonical_json(artifact_refs)),
        )

    def _save_uncertainty_result(self, run_frame_id: int, value: object) -> None:
        if value is None:
            return
        result = _require_mapping(value, "uncertainty_result")
        self.connection.execute(
            """
            INSERT INTO uncertainty_results (
                run_frame_id, task_type, method, status, frame_score_raw, frame_score_normalized,
                uncertainty_map_ref_json, instance_scores_json, components_json,
                method_config_version, model_id, model_version, config_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_frame_id, _require_text(result.get("task_type"), "uncertainty_result.task_type"),
                _require_text(result.get("method"), "uncertainty_result.method"),
                _require_text(result.get("status"), "uncertainty_result.status"), result.get("frame_score_raw"), result.get("frame_score_normalized"),
                _json_or_none(result.get("uncertainty_map_ref")), _canonical_json(result.get("instance_scores", [])),
                _canonical_json(result.get("components", {})), result.get("method_config_version"), result.get("model_id"),
                result.get("model_version"), result.get("config_hash"),
            ),
        )

    def _save_quality(self, run_frame_id: int, value: object) -> None:
        if value is None:
            return
        quality = _require_mapping(value, "quality")
        self.connection.execute(
            """
            INSERT INTO quality_results (
                run_frame_id, quality_status, blur_score, brightness_score,
                privacy_status, quality_reasons_json
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                run_frame_id,
                _require_text(quality.get("status"), "quality.status"),
                quality.get("blur_score"),
                quality.get("brightness_score"),
                quality.get("privacy_status") if isinstance(quality.get("privacy_status"), str) else None,
                _json_or_none(quality.get("reasons")),
            ),
        )

    def _save_predictions(self, run_frame_id: int, value: object) -> None:
        for prediction in _require_sequence(value, "predictions"):
            item = _require_mapping(prediction, "predictions[]")
            bbox = _require_sequence(item.get("bbox"), "predictions[].bbox")
            if len(bbox) != 4:
                raise StorageValidationError("predictions[].bbox must contain exactly 4 values")
            self.connection.execute(
                """
                INSERT INTO predictions (
                    run_frame_id, prediction_id, class_id, class_name, confidence,
                    x_min, y_min, x_max, y_max, bbox_format, bbox_unit
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_frame_id,
                    item.get("prediction_id") if isinstance(item.get("prediction_id"), str) else None,
                    item.get("class_id"),
                    _require_text(item.get("class_name"), "predictions[].class_name"),
                    item.get("confidence"),
                    bbox[0],
                    bbox[1],
                    bbox[2],
                    bbox[3],
                    _require_text(item.get("bbox_format"), "predictions[].bbox_format"),
                    _require_text(item.get("bbox_unit"), "predictions[].bbox_unit"),
                ),
            )

    def _save_embedding(self, run_frame_id: int, value: object) -> None:
        if value is None:
            return
        embedding = _require_mapping(value, "embedding")
        self.connection.execute(
            """
            INSERT INTO embeddings (
                run_frame_id, embedding_uri, dimension, dtype, normalized,
                encoder_name, encoder_version
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_frame_id,
                _require_text(embedding.get("embedding_uri"), "embedding.embedding_uri"),
                embedding.get("dimension"),
                _require_text(embedding.get("dtype"), "embedding.dtype"),
                _bool_to_int(embedding.get("normalized"), "embedding.normalized"),
                _require_text(embedding.get("encoder_name"), "embedding.encoder_name"),
                _require_text(embedding.get("encoder_version"), "embedding.encoder_version"),
            ),
        )

    def _save_scores(self, run_frame_id: int, value: object) -> None:
        if value is None:
            return
        scores = _require_mapping(value, "scores")
        uncertainty = scores.get("uncertainty")
        novelty = scores.get("novelty")
        rarity = scores.get("rarity")
        uncertainty_map = uncertainty if isinstance(uncertainty, Mapping) else {}
        novelty_map = novelty if isinstance(novelty, Mapping) else {}
        rarity_map = rarity if isinstance(rarity, Mapping) else {}
        self.connection.execute(
            """
            INSERT INTO frame_scores (
                run_frame_id, uncertainty_raw, uncertainty_normalized, uncertainty_method,
                novelty_raw, novelty_normalized, novelty_method, rarity_raw, rarity_normalized,
                rarity_method, normalization_method, base_priority_score, method_config_version
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_frame_id,
                uncertainty_map.get("raw"),
                uncertainty_map.get("normalized"),
                uncertainty_map.get("method"),
                novelty_map.get("raw"),
                novelty_map.get("normalized"),
                novelty_map.get("method"),
                rarity_map.get("raw"),
                rarity_map.get("normalized"),
                rarity_map.get("method"),
                scores.get("normalization_method"),
                scores.get("base_priority_score"),
                scores.get("method_config_version"),
            ),
        )

    def _save_selection(self, run_frame_id: int, run_id: str, value: object) -> None:
        if value is None:
            return
        selection = _require_mapping(value, "selection")
        selected = _bool_to_int(selection.get("selected"), "selection.selected")
        reason_codes = _require_sequence(selection.get("reason_codes", []), "selection.reason_codes")
        if selected and not reason_codes:
            raise StorageValidationError("selection.reason_codes must not be empty when selected is true")
        representative_run_frame_id = selection.get("representative_run_frame_id")
        if representative_run_frame_id is not None:
            self._ensure_run_frame_belongs_to_run(
                int(representative_run_frame_id), run_id, "selection.representative_run_frame_id"
            )
        self.connection.execute(
            """
            INSERT INTO selection_results (
                run_frame_id, selection_status, selected, rank, preselection_rank, preselection_pool_size,
                final_score, diversity_score, rare_case_score, rare_case_used, selection_route, cluster_id,
                duplicate_status, duplicate_group, representative_frame_id, representative_run_frame_id,
                similarity_value, temporal_status, rejection_reason, conflict_reason, fallback_reason
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_frame_id,
                _require_text(selection.get("status"), "selection.status"),
                selected,
                selection.get("rank"),
                selection.get("preselection_rank"),
                selection.get("preselection_pool_size"),
                selection.get("final_score"),
                selection.get("diversity_score"),
                selection.get("rare_case_score"),
                _bool_to_int(selection.get("rare_case_used", False), "selection.rare_case_used"),
                selection.get("selection_route"),
                selection.get("cluster_id"),
                selection.get("duplicate_status"),
                selection.get("duplicate_group"),
                selection.get("representative_frame_id"),
                representative_run_frame_id,
                selection.get("similarity_value"),
                selection.get("temporal_status"),
                selection.get("rejection_reason"),
                selection.get("conflict_reason"),
                selection.get("fallback_reason"),
            ),
        )
        for reason_code in reason_codes:
            self.connection.execute(
                "INSERT INTO selection_reason_codes (run_frame_id, reason_code) VALUES (?, ?)",
                (run_frame_id, _require_text(reason_code, "selection.reason_codes[]")),
            )

    def _ensure_run_frame_belongs_to_run(self, run_frame_id: int, run_id: str, field_name: str) -> None:
        row = self.connection.execute(
            "SELECT run_id FROM run_frames WHERE run_frame_id = ?",
            (run_frame_id,),
        ).fetchone()
        if row is None:
            raise StorageNotFoundError(f"{field_name} references missing run_frame_id {run_frame_id}")
        if row["run_id"] != run_id:
            raise StorageValidationError(f"{field_name} must belong to run_id '{run_id}'")


class ReviewRepository:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def add_decision(
        self,
        run_frame_id: int,
        reviewer_id: str,
        decision: str,
        *,
        reject_reason: str | None = None,
        note: str | None = None,
    ) -> int:
        if decision == "REJECT" and not reject_reason:
            raise StorageValidationError("review_decisions.reject_reason is required when decision is REJECT")
        with transaction(self.connection):
            if (
                self.connection.execute(
                    "SELECT 1 FROM run_frames WHERE run_frame_id = ?",
                    (run_frame_id,),
                ).fetchone()
                is None
            ):
                raise StorageNotFoundError(f"run_frames.run_frame_id {run_frame_id} does not exist")
            row = self.connection.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 AS next_version FROM review_decisions WHERE run_frame_id = ?",
                (run_frame_id,),
            ).fetchone()
            version = int(row["next_version"])
            cursor = self.connection.execute(
                """
                INSERT INTO review_decisions (
                    run_frame_id, reviewer_id, decision, reject_reason, note, version, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (run_frame_id, reviewer_id, decision, reject_reason, note, version, _now_iso()),
            )
            return int(cursor.lastrowid)

    def save_decision_atomic(
        self,
        *,
        run_frame_id: int,
        actor_id: str,
        idempotency_key: str,
        request_hash: str,
        decision: str,
        reject_reason: str | None,
        note: str | None,
        expected_version: int,
    ) -> sqlite3.Row:
        """Append one decision with atomic version and idempotency checks."""

        if decision not in {"PENDING", "APPROVE", "REJECT"}:
            raise StorageValidationError("review decision must be PENDING, APPROVE, or REJECT")
        if expected_version < 0:
            raise StorageValidationError("expected_version must be non-negative")
        if decision == "REJECT" and not reject_reason:
            raise StorageValidationError("reject_reason is required when decision is REJECT")
        if decision in {"APPROVE", "PENDING"} and reject_reason is not None:
            raise StorageValidationError("reject_reason must be null when decision is APPROVE or PENDING")

        with transaction(self.connection):
            replay = self.connection.execute(
                """
                SELECT i.request_hash, d.*
                FROM review_decision_idempotency i
                JOIN review_decisions d ON d.decision_id = i.decision_id
                WHERE i.actor_id = ? AND i.idempotency_key = ?
                """,
                (actor_id, idempotency_key),
            ).fetchone()
            if replay is not None:
                if replay["request_hash"] != request_hash:
                    raise StorageConflictError("idempotency key was already used with a different request")
                return replay

            locked = self.connection.execute(
                """
                SELECT 1
                FROM batch_items bi
                JOIN batches b ON b.batch_id = bi.batch_id
                WHERE bi.run_frame_id = ? AND b.status = 'LOCKED'
                LIMIT 1
                """,
                (run_frame_id,),
            ).fetchone()
            if locked is not None:
                raise StorageLockedError("candidate belongs to a locked batch")

            latest = self.connection.execute(
                "SELECT * FROM latest_review_decisions WHERE run_frame_id = ?",
                (run_frame_id,),
            ).fetchone()
            current_version = 0 if latest is None else int(latest["version"])
            if current_version != expected_version:
                raise StorageConflictError(
                    f"expected review version {expected_version}, current version is {current_version}"
                )

            now = _now_iso()
            cursor = self.connection.execute(
                """
                INSERT INTO review_decisions (
                    run_frame_id, reviewer_id, decision, reject_reason, note, version, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run_frame_id, actor_id, decision, reject_reason, note, current_version + 1, now, now),
            )
            decision_id = int(cursor.lastrowid)
            self.connection.execute(
                """
                INSERT INTO review_decision_idempotency (
                    actor_id, idempotency_key, request_hash, decision_id
                ) VALUES (?, ?, ?, ?)
                """,
                (actor_id, idempotency_key, request_hash, decision_id),
            )
            BatchRepository(self.connection).increment_revision_for_frame(run_frame_id)
            row = self.connection.execute(
                "SELECT * FROM review_decisions WHERE decision_id = ?", (decision_id,)
            ).fetchone()
            if row is None:
                raise StorageValidationError("review decision was not persisted")
            return row

    def get_history(self, run_frame_id: int) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                """
                SELECT * FROM review_decisions
                WHERE run_frame_id = ?
                ORDER BY version ASC, updated_at ASC, decision_id ASC
                """,
                (run_frame_id,),
            )
        )

    def get_latest_decision(self, run_frame_id: int) -> sqlite3.Row | None:
        return self.connection.execute(
            "SELECT * FROM latest_review_decisions WHERE run_frame_id = ?",
            (run_frame_id,),
        ).fetchone()

    def latest_decisions(self, run_frame_ids: Sequence[int]) -> dict[int, sqlite3.Row]:
        return {
            run_frame_id: row
            for run_frame_id in run_frame_ids
            if (row := self.get_latest_decision(run_frame_id)) is not None
        }

    def is_locked_candidate(self, run_frame_id: int) -> bool:
        return (
            self.connection.execute(
                """
                SELECT 1
                FROM batch_items bi
                JOIN batches b ON b.batch_id = bi.batch_id
                WHERE bi.run_frame_id = ? AND b.status = 'LOCKED'
                LIMIT 1
                """,
                (run_frame_id,),
            ).fetchone()
            is not None
        )

class BatchRepository:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def create_batch(
        self,
        batch_id: str,
        run_id: str,
        *,
        name: str | None = None,
        status: str = "DRAFT",
        target_size: int | None = None,
    ) -> None:
        self.connection.execute(
            """
            INSERT INTO batches (batch_id, run_id, name, status, revision, target_size)
            VALUES (?, ?, ?, ?, 0, ?)
            """,
            (batch_id, run_id, name, status, target_size),
        )

    def add_item(self, batch_id: str, run_frame_id: int, *, display_order: int | None = None) -> None:
        with transaction(self.connection):
            batch_run_id = self._get_batch_run_id(batch_id)
            frame_run_id = self._get_run_frame_run_id(run_frame_id)
            if batch_run_id != frame_run_id:
                raise StorageValidationError(
                    f"batch_items.run_frame_id {run_frame_id} must belong to batches.run_id '{batch_run_id}'"
                )
            state = self.connection.execute("SELECT status FROM batches WHERE batch_id = ?", (batch_id,)).fetchone()
            if state is not None and state["status"] == BatchStatus.LOCKED.value:
                raise StorageLockedError("locked batch membership is immutable")
            self.connection.execute(
                """
                INSERT INTO batch_items (batch_id, run_frame_id, display_order)
                VALUES (?, ?, ?)
                """,
                (batch_id, run_frame_id, display_order),
            )
            self.connection.execute(
                "UPDATE batches SET revision = revision + 1, updated_at = ? WHERE batch_id = ?",
                (_now_iso(), batch_id),
            )

    def get_by_run(self, run_id: str) -> sqlite3.Row | None:
        rows = list(self.connection.execute("SELECT * FROM batches WHERE run_id = ? ORDER BY created_at, batch_id", (run_id,)))
        if len(rows) > 1:
            raise StorageConflictError(f"multiple canonical batches exist for run '{run_id}'")
        return rows[0] if rows else None

    def get(self, batch_id: str) -> sqlite3.Row | None:
        return self.connection.execute("SELECT * FROM batches WHERE batch_id = ?", (batch_id,)).fetchone()

    def list_locked_for_labeling(self) -> list[sqlite3.Row]:
        return list(self.connection.execute(
            """
            SELECT b.batch_id, b.run_id, r.dataset_id, d.name AS dataset_name,
                   rpc.perception_task AS task, COALESCE(rpc.model_id, r.model_name) AS model_id,
                   COUNT(bi.run_frame_id) AS selected_count,
                   COALESCE(SUM(CASE WHEN lrd.decision = 'APPROVE' THEN 1 ELSE 0 END), 0) AS approved_count,
                   b.locked_at
            FROM batches b
            JOIN runs r ON r.run_id = b.run_id
            LEFT JOIN datasets d ON d.dataset_id = r.dataset_id
            LEFT JOIN run_perception_configs rpc ON rpc.run_id = r.run_id
            LEFT JOIN batch_items bi ON bi.batch_id = b.batch_id
            LEFT JOIN latest_review_decisions lrd ON lrd.run_frame_id = bi.run_frame_id
            WHERE b.status = 'LOCKED'
            GROUP BY b.batch_id, b.run_id, r.dataset_id, d.name, rpc.perception_task, rpc.model_id, r.model_name, b.locked_at
            ORDER BY b.locked_at DESC, b.batch_id ASC
            """
        ))

    def get_items(self, batch_id: str) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                """
                SELECT * FROM batch_items
                WHERE batch_id = ?
                ORDER BY display_order ASC, added_at ASC, run_frame_id ASC
                """,
                (batch_id,),
            )
        )

    def get_labeling_job_items(
        self, labeling_job_id: str, *, failed_only: bool = False
    ) -> list[sqlite3.Row]:
        """Return persisted mappings, optionally restricted to latest FAILED outcomes."""
        if not failed_only:
            return list(
                self.connection.execute(
                    "SELECT * FROM labeling_job_items WHERE labeling_job_id=? ORDER BY job_item_id",
                    (labeling_job_id,),
                )
            )
        return list(
            self.connection.execute(
                """
                WITH latest AS (
                    SELECT
                        si.job_item_id,
                        si.result,
                        ROW_NUMBER() OVER (
                            PARTITION BY si.job_item_id
                            ORDER BY sr.created_at DESC, sr.rowid DESC
                        ) AS row_number
                    FROM labeling_sync_items si
                    JOIN labeling_sync_runs sr ON sr.sync_id = si.sync_id
                    WHERE sr.labeling_job_id = ?
                )
                SELECT ji.*
                FROM labeling_job_items ji
                JOIN latest ON latest.job_item_id = ji.job_item_id
                WHERE ji.labeling_job_id = ?
                  AND latest.row_number = 1
                  AND latest.result = 'FAILED'
                ORDER BY ji.job_item_id
                """,
                (labeling_job_id, labeling_job_id),
            )
        )

    def lock_batch(self, batch_id: str) -> None:
        with transaction(self.connection):
            if self.connection.execute("SELECT 1 FROM batches WHERE batch_id = ?", (batch_id,)).fetchone() is None:
                raise StorageNotFoundError(f"batches.batch_id '{batch_id}' does not exist")
            row = self.connection.execute("SELECT status FROM batches WHERE batch_id = ?", (batch_id,)).fetchone()
            if row is not None and row["status"] == BatchStatus.LOCKED.value:
                return
            self.connection.execute(
                """
                UPDATE batches
                SET status = 'LOCKED', revision = revision + 1, locked_at = ?, updated_at = ?
                WHERE batch_id = ?
                """,
                (_now_iso(), _now_iso(), batch_id),
            )

    def lock_batch_atomic(
        self,
        *,
        batch_id: str,
        expected_revision: int,
        actor_id: str,
        idempotency_key: str,
        request_hash: str,
        blocker_check: callable,
    ) -> sqlite3.Row:
        """Lock after rechecking all eligibility under one SQLite write lock."""

        with transaction(self.connection):
            replay = self.connection.execute(
                """
                SELECT i.request_hash, b.*
                FROM batch_lock_idempotency i
                JOIN batches b ON b.batch_id = i.batch_id
                WHERE i.actor_id = ? AND i.idempotency_key = ?
                """,
                (actor_id, idempotency_key),
            ).fetchone()
            if replay is not None:
                if replay["request_hash"] != request_hash:
                    raise StorageConflictError("idempotency key was already used with a different lock request")
                return replay
            batch = self.get(batch_id)
            if batch is None:
                raise StorageNotFoundError(f"batches.batch_id '{batch_id}' does not exist")
            if batch["status"] == BatchStatus.LOCKED.value:
                raise StorageConflictError("batch is already locked")
            if int(batch["revision"]) != expected_revision:
                raise StorageConflictError(
                    f"expected batch revision {expected_revision}, current revision is {batch['revision']}"
                )
            blocker_check(batch)
            now = _now_iso()
            self.connection.execute(
                "UPDATE batches SET status = 'LOCKED', revision = revision + 1, locked_at = ?, updated_at = ? WHERE batch_id = ?",
                (now, now, batch_id),
            )
            self.connection.execute(
                "INSERT INTO batch_lock_idempotency (actor_id, idempotency_key, request_hash, batch_id) VALUES (?, ?, ?, ?)",
                (actor_id, idempotency_key, request_hash, batch_id),
            )
            locked = self.get(batch_id)
            if locked is None:
                raise StorageValidationError("locked batch was not persisted")
            return locked

    def increment_revision_for_frame(self, run_frame_id: int) -> None:
        self.connection.execute(
            """
            UPDATE batches SET revision = revision + 1, updated_at = ?
            WHERE status = 'DRAFT' AND batch_id IN (
                SELECT batch_id FROM batch_items WHERE run_frame_id = ?
            )
            """,
            (_now_iso(), run_frame_id),
        )

    def _get_batch_run_id(self, batch_id: str) -> str:
        row = self.connection.execute("SELECT run_id FROM batches WHERE batch_id = ?", (batch_id,)).fetchone()
        if row is None:
            raise StorageNotFoundError(f"batches.batch_id '{batch_id}' does not exist")
        return str(row["run_id"])

    def _get_run_frame_run_id(self, run_frame_id: int) -> str:
        row = self.connection.execute(
            "SELECT run_id FROM run_frames WHERE run_frame_id = ?", (run_frame_id,)
        ).fetchone()
        if row is None:
            raise StorageNotFoundError(f"run_frames.run_frame_id {run_frame_id} does not exist")
        return str(row["run_id"])


class ExportRepository:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def create_export(
        self,
        export_id: str,
        batch_id: str,
        *,
        format: str,
        schema_version: str,
        file_uri: str,
        checksum: str | None = None,
        created_by: str | None = None,
        checksum_algorithm: str = "sha256",
        item_count: int = 0,
        filename: str = "fleet-miner-export",
        batch_revision: int = 0,
    ) -> None:
        self.connection.execute(
            """
            INSERT INTO exports (export_id, batch_id, format, schema_version, file_uri, checksum, checksum_algorithm,
                                 item_count, filename, batch_revision, created_by)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (export_id, batch_id, format, schema_version, file_uri, checksum, checksum_algorithm,
             item_count, filename, batch_revision, created_by),
        )

    def get_export(self, export_id: str) -> sqlite3.Row | None:
        return self.connection.execute("SELECT * FROM exports WHERE export_id = ?", (export_id,)).fetchone()

    def delete_export(self, export_id: str) -> bool:
        cursor = self.connection.execute("DELETE FROM exports WHERE export_id = ?", (export_id,))
        return cursor.rowcount == 1

    def list_exports(self, batch_id: str) -> list[sqlite3.Row]:
        return list(self.connection.execute(
            "SELECT * FROM exports WHERE batch_id = ? ORDER BY created_at ASC, export_id ASC", (batch_id,)
        ))

    def get_export_by_idempotency(self, actor_id: str, idempotency_key: str) -> sqlite3.Row | None:
        return self.connection.execute(
            """
            SELECT i.request_hash, e.*
            FROM export_idempotency i JOIN exports e ON e.export_id = i.export_id
            WHERE i.actor_id = ? AND i.idempotency_key = ?
            """, (actor_id, idempotency_key)
        ).fetchone()

    def save_export_idempotency(self, *, actor_id: str, idempotency_key: str, request_hash: str, export_id: str) -> None:
        self.connection.execute(
            "INSERT INTO export_idempotency (actor_id, idempotency_key, request_hash, export_id) VALUES (?, ?, ?, ?)",
            (actor_id, idempotency_key, request_hash, export_id),
        )

    def add_item(self, export_id: str, run_frame_id: int, *, row_number: int | None = None) -> None:
        with transaction(self.connection):
            export = self._get_export_context(export_id)
            if export["status"] != "LOCKED":
                raise StorageValidationError(f"exports.export_id '{export_id}' requires batch status LOCKED")
            frame_run_id = BatchRepository(self.connection)._get_run_frame_run_id(run_frame_id)
            if frame_run_id != export["run_id"]:
                raise StorageValidationError(
                    f"export_items.run_frame_id {run_frame_id} must belong to batches.run_id '{export['run_id']}'"
                )
            if (
                self.connection.execute(
                    "SELECT 1 FROM batch_items WHERE batch_id = ? AND run_frame_id = ?",
                    (export["batch_id"], run_frame_id),
                ).fetchone()
                is None
            ):
                raise StorageValidationError(
                    f"export_items.run_frame_id {run_frame_id} must belong to batch_id '{export['batch_id']}'"
                )
            latest = ReviewRepository(self.connection).get_latest_decision(run_frame_id)
            if latest is None or latest["decision"] != "APPROVE":
                raise StorageValidationError(
                    f"export_items.run_frame_id {run_frame_id} requires latest review decision APPROVE"
                )
            self.connection.execute(
                "INSERT INTO export_items (export_id, run_frame_id, row_number) VALUES (?, ?, ?)",
                (export_id, run_frame_id, row_number),
            )

    def get_approved_frames_for_export(self, batch_id: str) -> list[sqlite3.Row]:
        batch = self.connection.execute("SELECT status FROM batches WHERE batch_id = ?", (batch_id,)).fetchone()
        if batch is None:
            raise StorageNotFoundError(f"batches.batch_id '{batch_id}' does not exist")
        if batch["status"] != "LOCKED":
            raise StorageValidationError(f"batches.batch_id '{batch_id}' must be LOCKED before export")
        return list(
            self.connection.execute(
                """
                SELECT rf.*, lrd.decision
                FROM batch_items bi
                JOIN run_frames rf ON rf.run_frame_id = bi.run_frame_id
                JOIN latest_review_decisions lrd ON lrd.run_frame_id = rf.run_frame_id
                WHERE bi.batch_id = ? AND lrd.decision = 'APPROVE'
                ORDER BY bi.display_order ASC, bi.added_at ASC, rf.run_frame_id ASC
                """,
                (batch_id,),
            )
        )

    def get_items(self, export_id: str) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                """
                SELECT * FROM export_items
                WHERE export_id = ?
                ORDER BY row_number ASC, run_frame_id ASC
                """,
                (export_id,),
            )
        )

    def _get_export_context(self, export_id: str) -> sqlite3.Row:
        row = self.connection.execute(
            """
            SELECT e.export_id, e.batch_id, b.run_id, b.status
            FROM exports e
            JOIN batches b ON b.batch_id = e.batch_id
            WHERE e.export_id = ?
            """,
            (export_id,),
        ).fetchone()
        if row is None:
            raise StorageNotFoundError(f"exports.export_id '{export_id}' does not exist")
        return row
