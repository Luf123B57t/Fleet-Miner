"""Integration coverage for dataset persistence."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from fleet_miner.data.models import FrameRecord, IndexResult
from fleet_miner.domain.enums import PerceptionTask
from fleet_miner.domain.models import ArtifactReference
from fleet_miner.storage.database import close_database, connect_database, initialize_database
from fleet_miner.storage.repositories import DatasetRepository, StorageConflictError, StorageValidationError


def _frame(
    dataset_id: str,
    frame_id: str,
    *,
    timestamp: int | None = None,
    scene: str | None = None,
    sample_id: str | None = None,
    camera_channel: str | None = None,
    prev_frame_id: str | None = None,
    next_frame_id: str | None = None,
    metadata: dict | None = None,
    image_uri: str | None = None,
    task_capabilities: tuple[PerceptionTask, ...] | None = None,
    ground_truth_refs: dict[PerceptionTask, tuple[ArtifactReference, ...]] | None = None,
) -> FrameRecord:
    return FrameRecord(
        dataset_id=dataset_id,
        frame_id=frame_id,
        native_id=f"native-{frame_id}",
        image_uri=image_uri or f"file:///{dataset_id}/{frame_id}.jpg",
        sample_id=sample_id,
        scene=scene,
        timestamp=timestamp,
        camera_channel=camera_channel,
        prev_frame_id=prev_frame_id,
        next_frame_id=next_frame_id,
        task_capabilities=task_capabilities,
        ground_truth_refs=ground_truth_refs,
        metadata={} if metadata is None else metadata,
    )


def _index(dataset_id: str, frames: list[FrameRecord], *, compatibility: str = "FULL") -> IndexResult:
    return IndexResult(
        dataset_id=dataset_id,
        frames=tuple(frames),
        issues=(),
        total_seen=len(frames),
        valid_count=len(frames),
        skipped_count=0,
        compatibility=compatibility,
    )


def _persist(repository: DatasetRepository, result: IndexResult) -> None:
    repository.persist_index_result(
        result,
        name="Synthetic Dataset",
        source_uri="file:///datasets/synthetic",
        dataset_type="custom",
        schema_version="1.0",
        metadata={
            "profile_id": "synthetic",
            "compatibility": result.compatibility,
            "total_seen": result.total_seen,
            "valid_count": result.valid_count,
            "skipped_count": result.skipped_count,
        },
    )


def _persist_folder(
    repository: DatasetRepository,
    result: IndexResult,
    source_uri: str,
    *,
    metadata: dict[str, object] | None = None,
) -> None:
    repository.persist_index_result(
        result,
        name="fleet-smoke-yolo-06",
        source_uri=source_uri,
        dataset_type="FOLDER",
        schema_version="1.0",
        metadata=metadata or {"manifest_uri": None, "metadata_mapping": {"profile_id": "developer-fleet-smoke-yolo-06"}},
    )


def test_folder_dataset_source_representations_are_idempotent(tmp_path: Path) -> None:
    database_path = tmp_path / "folder-source.sqlite"
    result = _index("fleet-smoke-yolo-06", [_frame("fleet-smoke-yolo-06", "frame-1")])
    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        repository = DatasetRepository(connection)
        _persist_folder(
            repository,
            result,
            r"F:\data\fleet\images",
            metadata={"manifest_uri": None, "metadata_mapping": {"profile_id": "legacy-profile", "image_uri": "unused"}},
        )
        _persist_folder(
            repository,
            result,
            "F:/data/fleet/",
            metadata={"manifest_uri": None, "metadata_mapping": {"profile_id": "developer-fleet-smoke-yolo-06"}},
        )

        assert repository.count_frames("fleet-smoke-yolo-06") == 1
        assert repository.get_dataset("fleet-smoke-yolo-06")["source_uri"] == r"F:\data\fleet\images"
    finally:
        close_database(connection)


def test_dataset_summary_derives_task_capability_from_ground_truth_refs(tmp_path: Path) -> None:
    database_path = tmp_path / "dataset-summary.sqlite"
    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        repository = DatasetRepository(connection)
        _persist(repository, _index("depth24", [_frame(
            "depth24", "frame-1",
            ground_truth_refs={
                PerceptionTask.DEPTH: (ArtifactReference(uri="labels/frame-1.npy", artifact_type="depth_ground_truth"),),
            },
        )]))

        summary = repository.get_dataset_summary("depth24")
        rows, total = repository.list_dataset_rows()

        assert summary is not None
        assert json.loads(summary["task_capabilities_json"]) == ["depth"]
        assert summary["ground_truth_available"] == 1
        assert total == 1
        assert json.loads(rows[0]["task_capabilities_json"]) == ["depth"]
        assert rows[0]["ground_truth_available"] == 1
    finally:
        close_database(connection)


@pytest.mark.parametrize("existing_source, requested_source", [
    ("F:/data/fleet-A", "F:/data/fleet-B"),
    ("F:/data/fleet/images2", "F:/data/fleet"),
])
def test_folder_dataset_different_logical_source_conflicts(
    tmp_path: Path, existing_source: str, requested_source: str
) -> None:
    database_path = tmp_path / "folder-source-conflict.sqlite"
    result = _index("fleet-smoke-yolo-06", [_frame("fleet-smoke-yolo-06", "frame-1")])
    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        repository = DatasetRepository(connection)
        _persist_folder(repository, result, existing_source)
        with pytest.raises(StorageValidationError, match="conflicts with existing dataset metadata"):
            _persist_folder(repository, result, requested_source)
    finally:
        close_database(connection)


def test_manifest_mapping_change_remains_a_dataset_conflict(tmp_path: Path) -> None:
    database_path = tmp_path / "manifest-mapping-conflict.sqlite"
    result = _index("manifest-dataset", [_frame("manifest-dataset", "frame-1")])
    metadata = {"manifest_uri": "F:/data/fleet/frames.jsonl", "metadata_mapping": {"image_uri": "image_path"}}
    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        repository = DatasetRepository(connection)
        repository.persist_index_result(result, name="manifest-dataset", source_uri="F:/data/fleet", dataset_type="MANIFEST_JSONL", schema_version="1.0", metadata=metadata)
        with pytest.raises(StorageValidationError, match="conflicts with existing dataset metadata"):
            repository.persist_index_result(
                result,
                name="manifest-dataset",
                source_uri="F:/data/fleet",
                dataset_type="MANIFEST_JSONL",
                schema_version="1.0",
                metadata={"manifest_uri": "F:/data/fleet/frames.jsonl", "metadata_mapping": {"image_uri": "another_column"}},
            )
    finally:
        close_database(connection)


def test_dataset_frames_metadata_temporal_links_and_restart_round_trip(tmp_path: Path) -> None:
    database_path = tmp_path / "dataset-roundtrip.sqlite"
    dataset_id = "dataset-full"
    frames = [
        _frame(
            dataset_id,
            "frame-a",
            timestamp=1_690_000_000_123_456,
            scene="scene-a",
            sample_id="sample-a",
            camera_channel="CAM_FRONT",
            next_frame_id="frame-b",
            metadata={
                "_ingestion": {"source_native_id": "sample-data-token-1"},
                "weather": "rain",
                "custom": {"source": "synthetic"},
            },
        ),
        _frame(
            dataset_id,
            "frame-b",
            timestamp=1_690_000_000_123_457,
            scene="scene-a",
            sample_id="sample-b",
            camera_channel="CAM_FRONT",
            prev_frame_id="frame-a",
        ),
    ]
    result = _index(dataset_id, frames)

    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        _persist(DatasetRepository(connection), result)
    finally:
        close_database(connection)

    connection = connect_database(database_path)
    try:
        repository = DatasetRepository(connection)
        dataset = repository.get_dataset(dataset_id)
        restored = repository.list_frame_records(dataset_id)

        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert dataset is not None
        assert json.loads(dataset["metadata_json"])["profile_id"] == "synthetic"
        assert restored == frames
        assert restored[0].timestamp == 1_690_000_000_123_456
        assert restored[0].next_frame_id == "frame-b"
        assert restored[1].prev_frame_id == "frame-a"
    finally:
        close_database(connection)


def test_core_nullable_fields_and_exact_re_persist_are_idempotent(tmp_path: Path) -> None:
    database_path = tmp_path / "dataset-core.sqlite"
    result = _index(
        "dataset-core",
        [_frame("dataset-core", "frame-core")],
        compatibility="CORE",
    )

    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        repository = DatasetRepository(connection)
        _persist(repository, result)
        _persist(repository, result)
        restored = repository.get_frame_record("dataset-core", "frame-core")

        assert repository.count_frames("dataset-core") == 1
        assert restored is not None
        assert restored.scene is None
        assert restored.timestamp is None
        assert restored.camera_channel is None
        assert restored.prev_frame_id is None
        assert restored.next_frame_id is None
    finally:
        close_database(connection)


def test_shared_production_connection_persists_from_fastapi_worker_threads(tmp_path: Path) -> None:
    database_path = tmp_path / "threaded-dataset.sqlite"
    initialize_database(database_path)
    connection = connect_database(database_path)
    results = [
        _index("threaded-dataset-a", [_frame("threaded-dataset-a", "frame-a")]),
        _index("threaded-dataset-b", [_frame("threaded-dataset-b", "frame-b")]),
    ]

    def persist(result: IndexResult) -> None:
        _persist(DatasetRepository(connection), result)

    try:
        with ThreadPoolExecutor(max_workers=2) as workers:
            list(workers.map(persist, results))

        repository = DatasetRepository(connection)
        assert repository.get_dataset("threaded-dataset-a") is not None
        assert repository.get_dataset("threaded-dataset-b") is not None
        assert repository.count_frames("threaded-dataset-a") == 1
        assert repository.count_frames("threaded-dataset-b") == 1
    finally:
        close_database(connection)


def test_custom_metadata_round_trips_through_dataset_persistence(tmp_path: Path) -> None:
    database_path = tmp_path / "custom-metadata.sqlite"
    frame = _frame(
        "custom-dataset",
        "frame-custom",
        task_capabilities=(PerceptionTask.DEPTH,),
        ground_truth_refs={
            PerceptionTask.DEPTH: (
                ArtifactReference(uri="labels/depth.png", artifact_type="depth_ground_truth"),
            )
        },
    )
    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        _persist(DatasetRepository(connection), _index("custom-dataset", [frame], compatibility="CORE"))
        restored = DatasetRepository(connection).get_frame_record("custom-dataset", "frame-custom")
        assert restored is not None
        assert restored.task_capabilities == (PerceptionTask.DEPTH,)
        assert restored.ground_truth_refs[PerceptionTask.DEPTH][0].uri == "labels/depth.png"
    finally:
        close_database(connection)


def test_one_thousand_frames_survive_restart_and_do_not_duplicate(tmp_path: Path) -> None:
    database_path = tmp_path / "dataset-scale.sqlite"
    dataset_id = "dataset-scale"
    result = _index(
        dataset_id,
        [
            _frame(
                dataset_id,
                f"frame-{index:04d}",
                timestamp=1_690_000_000_000_000 + index,
                scene="scene-scale",
            )
            for index in range(1_000)
        ],
    )

    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        repository = DatasetRepository(connection)
        _persist(repository, result)
        _persist(repository, result)
        assert repository.count_frames(dataset_id) == 1_000
    finally:
        close_database(connection)

    connection = connect_database(database_path)
    try:
        assert DatasetRepository(connection).count_frames(dataset_id) == 1_000
    finally:
        close_database(connection)


def test_frame_identity_is_dataset_aware_and_dataset_conflicts_fail(tmp_path: Path) -> None:
    database_path = tmp_path / "dataset-identity.sqlite"
    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        repository = DatasetRepository(connection)
        _persist(repository, _index("dataset-a", [_frame("dataset-a", "shared-frame")]))
        _persist(repository, _index("dataset-b", [_frame("dataset-b", "shared-frame")]))

        assert repository.get_frame_record("dataset-a", "shared-frame") is not None
        assert repository.get_frame_record("dataset-b", "shared-frame") is not None
        with pytest.raises(StorageValidationError, match="conflicts with existing dataset metadata"):
            repository.persist_index_result(
                _index("dataset-a", [_frame("dataset-a", "shared-frame")]),
                name="Changed Dataset",
                source_uri="file:///datasets/synthetic",
                dataset_type="custom",
                schema_version="1.0",
                metadata={
                    "profile_id": "synthetic",
                    "compatibility": "FULL",
                    "total_seen": 1,
                    "valid_count": 1,
                    "skipped_count": 0,
                },
            )
    finally:
        close_database(connection)


def test_batch_failure_rolls_back_dataset_and_all_frames(tmp_path: Path) -> None:
    database_path = tmp_path / "dataset-rollback.sqlite"
    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        connection.execute(
            """
            CREATE TRIGGER abort_later_frame
            BEFORE INSERT ON frames
            WHEN NEW.frame_id = 'frame-fail'
            BEGIN
                SELECT RAISE(ABORT, 'test-only later frame failure');
            END
            """
        )
        result = _index(
            "dataset-rollback",
            [
                _frame("dataset-rollback", "frame-first"),
                _frame("dataset-rollback", "frame-fail"),
            ],
        )

        with pytest.raises(sqlite3.IntegrityError, match="test-only later frame failure"):
            _persist(DatasetRepository(connection), result)

        assert DatasetRepository(connection).get_dataset("dataset-rollback") is None
        assert connection.execute("SELECT COUNT(*) FROM frames").fetchone()[0] == 0
    finally:
        close_database(connection)


def test_frame_without_dataset_is_rejected_by_foreign_key(tmp_path: Path) -> None:
    database_path = tmp_path / "dataset-fk.sqlite"
    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            DatasetRepository(connection).upsert_frame(
                FrameRecord(
                    dataset_id="missing-dataset",
                    frame_id="missing-frame",
                    native_id="missing-native",
                    image_uri="file:///missing.jpg",
                )
            )
    finally:
        close_database(connection)


def test_legacy_database_without_version_is_rejected_without_mutation(tmp_path: Path) -> None:
    database_path = tmp_path / "legacy-frames.sqlite"
    connection = sqlite3.connect(database_path)
    try:
        connection.executescript(
            """
            CREATE TABLE datasets (dataset_id TEXT PRIMARY KEY, name TEXT NOT NULL, source_uri TEXT NOT NULL);
            CREATE TABLE frames (
                dataset_id TEXT NOT NULL,
                frame_id TEXT NOT NULL,
                sample_id TEXT,
                image_uri TEXT NOT NULL,
                scene_id TEXT,
                timestamp REAL,
                camera_channel TEXT,
                prev_frame_id TEXT,
                next_frame_id TEXT,
                metadata_json TEXT,
                UNIQUE(dataset_id, frame_id)
            );
            INSERT INTO datasets VALUES ('legacy', 'Legacy', 'file:///legacy');
            INSERT INTO frames (dataset_id, frame_id, image_uri, metadata_json)
            VALUES ('legacy', 'frame', 'file:///legacy/frame.jpg', '{"_ingestion":{"source_native_id":"legacy-native"}}');
            """
        )
        connection.commit()
    finally:
        connection.close()

    before = sqlite3.connect(database_path)
    try:
        before_schema = list(
            before.execute("SELECT type, name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name")
        )
    finally:
        before.close()

    with pytest.raises(StorageValidationError, match="Expected version 009"):
        initialize_database(database_path)

    connection = connect_database(database_path)
    try:
        after_schema = list(
            connection.execute("SELECT type, name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name")
        )
        assert [tuple(row) for row in after_schema] == before_schema
    finally:
        close_database(connection)


def test_frame_metadata_conflicts_are_immutable(tmp_path: Path) -> None:
    database_path = tmp_path / "immutable-frame.sqlite"
    frame = _frame(
        "immutable-dataset",
        "immutable-frame",
        scene="scene-a",
        timestamp=1,
        camera_channel="front",
        task_capabilities=(PerceptionTask.DETECTION,),
        metadata={"a": 1, "b": 2},
    )
    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        repository = DatasetRepository(connection)
        _persist(repository, _index(frame.dataset_id, [frame]))
        reordered = frame.model_copy(update={"metadata": {"b": 2, "a": 1}})
        repository.upsert_frame(reordered)

        for field, value in (
            ("scene", None),
            ("timestamp", 2),
            ("native_id", "other-native"),
            ("image_uri", "file:///other.jpg"),
            ("sample_id", "other-sample"),
            ("camera_channel", "rear"),
            ("prev_frame_id", "previous"),
            ("next_frame_id", "next"),
            ("task_capabilities", None),
            ("ground_truth_refs", {PerceptionTask.DETECTION: ()}),
            ("metadata", {"a": "different"}),
        ):
            with pytest.raises(StorageConflictError, match="canonical frame payload conflicts"):
                repository.upsert_frame(frame.model_copy(update={field: value}))

        assert repository.get_frame_record(frame.dataset_id, frame.frame_id) == frame
    finally:
        close_database(connection)


def test_null_to_non_null_frame_metadata_conflicts(tmp_path: Path) -> None:
    database_path = tmp_path / "null-to-value.sqlite"
    frame = _frame("nullable-dataset", "nullable-frame")
    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        repository = DatasetRepository(connection)
        _persist(repository, _index(frame.dataset_id, [frame], compatibility="CORE"))
        with pytest.raises(StorageConflictError, match="canonical frame payload conflicts"):
            repository.upsert_frame(frame.model_copy(update={"scene": "scene-a"}))
        assert repository.get_frame_record(frame.dataset_id, frame.frame_id) == frame
    finally:
        close_database(connection)
