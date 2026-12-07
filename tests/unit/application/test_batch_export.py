from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fleet_miner.application.batch import BatchService
from fleet_miner.application.batch_export import BatchExportService, _PreparedLocalImageExport
from fleet_miner.api.main import create_app
from fleet_miner.application.review_artifacts import ReviewArtifactUnavailableError
from fleet_miner.application.ports import ReviewDecisionCommand
from fleet_miner.domain.enums import ReviewDecision
from fleet_miner.storage.database import transaction
from fleet_miner.storage.repositories import BatchRepository, ExportRepository, RunRepository, StorageLockedError, StorageNotFoundError, StorageValidationError
from tests.unit.application.test_review import _context


def _services(tmp_path: Path):
    connection, review, run_id, dataset_id, frame_id = _context(tmp_path)
    batches = BatchRepository(connection)
    batch = BatchService(RunRepository(connection), review._outputs, review._reviews, batches)
    exports = BatchExportService(review._outputs, batches, ExportRepository(connection), tmp_path / "exports")
    return connection, review, batch, exports, run_id, dataset_id, frame_id


def _approve_and_lock(review, batch, *, run_id: str, dataset_id: str, frame_id: str, key: str):
    summary = batch.ensure_batch(run_id)
    review.save_decision(
        run_id=run_id,
        dataset_id=dataset_id,
        frame_id=frame_id,
        actor_id="reviewer",
        idempotency_key=f"approve-{key}",
        command=ReviewDecisionCommand(run_id=run_id, dataset_id=dataset_id, batch_id=summary.batch_id, decision=ReviewDecision.APPROVE),
    )
    current = batch.get_summary(summary.batch_id)
    return batch.lock_batch(batch_id=current.batch_id, actor_id="manager", expected_revision=current.revision, idempotency_key=f"lock-{key}")


class _Datasets:
    def __init__(self, root: Path) -> None:
        self._root = root

    def get_dataset(self, _dataset_id: str):
        return {"source_uri": str(self._root)}


class _Artifacts:
    def __init__(self, source: Path | None) -> None:
        self._source = source

    def resolve_source_path(self, **_kwargs):
        if self._source is None:
            raise ReviewArtifactUnavailableError("missing source")
        return self._source


def test_batch_ensure_counts_and_pending_blocker(tmp_path: Path) -> None:
    connection, _, batch, _, run_id, _, _ = _services(tmp_path)
    try:
        summary = batch.ensure_batch(run_id)
        assert summary.selected_count == 1
        assert summary.pending_count == 1
        assert summary.lockable is False
        assert {item.code for item in summary.blocking_reasons} == {"PENDING_DECISIONS", "NO_APPROVED_CANDIDATES"}
    finally:
        connection.close()


def test_pending_reset_reopens_a_lockable_batch(tmp_path: Path) -> None:
    connection, review, batch, _, run_id, dataset_id, frame_id = _services(tmp_path)
    try:
        ensured = batch.ensure_batch(run_id)
        review.save_decision(
            run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, actor_id="reviewer", idempotency_key="approve-before-reset",
            command=ReviewDecisionCommand(run_id=run_id, dataset_id=dataset_id, batch_id=ensured.batch_id, decision=ReviewDecision.APPROVE, expected_version=0),
        )
        assert batch.get_summary(ensured.batch_id).lockable is True
        review.save_decision(
            run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, actor_id="reviewer", idempotency_key="pending-reset",
            command=ReviewDecisionCommand(run_id=run_id, dataset_id=dataset_id, batch_id=ensured.batch_id, decision=ReviewDecision.PENDING, expected_version=1),
        )
        reopened = batch.get_summary(ensured.batch_id)
        assert (reopened.approved_count, reopened.pending_count, reopened.lockable) == (0, 1, False)
        assert "PENDING_DECISIONS" in {item.code for item in reopened.blocking_reasons}
    finally:
        connection.close()


def test_locked_batch_rejects_pending_reset(tmp_path: Path) -> None:
    connection, review, batch, _, run_id, dataset_id, frame_id = _services(tmp_path)
    try:
        locked = _approve_and_lock(review, batch, run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, key="pending-lock")
        with pytest.raises(StorageLockedError):
            review.save_decision(
                run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, actor_id="reviewer", idempotency_key="pending-after-lock",
                command=ReviewDecisionCommand(run_id=run_id, dataset_id=dataset_id, batch_id=locked.batch_id, decision=ReviewDecision.PENDING, expected_version=1),
            )
        assert [(row["decision"], row["version"]) for row in review._reviews.get_history(1)] == [("APPROVE", 1)]
    finally:
        connection.close()


def test_lock_and_export_are_approved_only_and_idempotent(tmp_path: Path) -> None:
    connection, review, batch, exports, run_id, dataset_id, frame_id = _services(tmp_path)
    try:
        summary = batch.ensure_batch(run_id)
        command = ReviewDecisionCommand(run_id=run_id, dataset_id=dataset_id, batch_id=summary.batch_id, decision=ReviewDecision.APPROVE)
        review.save_decision(run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, actor_id="reviewer", idempotency_key="decision", command=command)
        summary = batch.get_summary(summary.batch_id)
        locked = batch.lock_batch(batch_id=summary.batch_id, actor_id="manager", expected_revision=summary.revision, idempotency_key="lock")
        assert locked.status.value == "LOCKED"
        replay = batch.lock_batch(batch_id=summary.batch_id, actor_id="manager", expected_revision=summary.revision, idempotency_key="lock")
        assert replay.status.value == "LOCKED"
        created = exports.create(batch_id=summary.batch_id, actor_id="manager", idempotency_key="export", format="JSON")
        assert created.item_count == 1
        assert exports.create(batch_id=summary.batch_id, actor_id="manager", idempotency_key="export", format="JSON").export_id == created.export_id
        payload, _, _ = exports.download(summary.batch_id, created.export_id)
        assert b"APPROVE" in payload
        csv_preview = exports.preview(summary.batch_id, "CSV")
        csv_export = exports.create(batch_id=summary.batch_id, actor_id="manager", idempotency_key="export-csv", format="CSV")
        csv_payload, csv_media, _ = exports.download(summary.batch_id, csv_export.export_id)
        assert csv_media == "text/csv"
        assert csv_preview.rendered_preview == csv_payload.decode("utf-8")
    finally:
        connection.close()


def test_locked_batch_can_copy_approved_source_images_to_a_new_local_folder(tmp_path: Path) -> None:
    connection, review, batch, _, run_id, dataset_id, frame_id = _services(tmp_path)
    try:
        locked = _approve_and_lock(review, batch, run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, key="images-local")
        source_root = tmp_path / "dataset" / "images"; source_root.mkdir(parents=True, exist_ok=True)
        source = source_root / "a.jpg"; source.write_bytes(b"image")
        destination = tmp_path / "destination"; destination.mkdir()
        service = BatchExportService(review._outputs, batch._batches, ExportRepository(connection), tmp_path / "exports", datasets=_Datasets(source_root.parent), artifacts=_Artifacts(source))

        result = service.export_images_local(batch_id=locked.batch_id, destination_root=str(destination), folder_name="fleet-approved-test")

        assert result.exported_count == 1
        assert (destination / "fleet-approved-test" / "images" / "a.jpg").read_bytes() == b"image"
    finally:
        connection.close()


def test_locked_batch_keeps_explicit_quoted_destination_behavior(tmp_path: Path) -> None:
    connection, review, batch, _, run_id, dataset_id, frame_id = _services(tmp_path)
    try:
        locked = _approve_and_lock(review, batch, run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, key="images-quoted")
        source = tmp_path / "source.jpg"; source.write_bytes(b"image")
        destination = tmp_path / "destination"; destination.mkdir()
        service = BatchExportService(review._outputs, batch._batches, ExportRepository(connection), tmp_path / "exports", datasets=_Datasets(tmp_path), artifacts=_Artifacts(source))

        result = service.export_images_local(batch_id=locked.batch_id, destination_root=f'"{destination}"', folder_name="quoted-output")

        assert Path(result.destination) == destination / "quoted-output"
        assert (destination / "quoted-output" / "images" / "source.jpg").is_file()
    finally:
        connection.close()


@pytest.mark.parametrize("destination_root", ("", "   "))
def test_locked_batch_uses_default_destination_for_blank_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, destination_root: str) -> None:
    connection, review, batch, _, run_id, dataset_id, frame_id = _services(tmp_path)
    try:
        locked = _approve_and_lock(review, batch, run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, key="images-default")
        source = tmp_path / "source.jpg"; source.write_bytes(b"image")
        default_root = tmp_path / "default-parent"; default_root.mkdir()
        from fleet_miner.application import batch_export as module
        monkeypatch.setattr(module, "default_image_export_root", lambda: default_root)
        service = BatchExportService(review._outputs, batch._batches, ExportRepository(connection), tmp_path / "exports", datasets=_Datasets(tmp_path), artifacts=_Artifacts(source))

        result = service.export_images_local(batch_id=locked.batch_id, destination_root=destination_root, folder_name="default-output")

        assert Path(result.destination) == default_root / "default-output"
        assert (default_root / "default-output" / "images" / "source.jpg").is_file()
    finally:
        connection.close()


def test_blank_async_export_completes_under_the_default_root_and_dedupes_equivalent_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    connection, review, batch, _, run_id, dataset_id, frame_id = _services(tmp_path)
    try:
        locked = _approve_and_lock(review, batch, run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, key="images-default-job")
        source = tmp_path / "source.jpg"; source.write_bytes(b"image")
        default_root = tmp_path / "default-parent"; default_root.mkdir()
        from fleet_miner.application import batch_export as module
        monkeypatch.setattr(module, "default_image_export_root", lambda: default_root)
        service = BatchExportService(review._outputs, batch._batches, ExportRepository(connection), tmp_path / "exports", datasets=_Datasets(tmp_path), artifacts=_Artifacts(source))

        blank = service.start_image_export_job(batch_id=locked.batch_id, destination_root="", folder_name="approved")
        explicit = service.start_image_export_job(batch_id=locked.batch_id, destination_root=str(default_root), folder_name="approved")
        quoted = service.start_image_export_job(batch_id=locked.batch_id, destination_root=f'"{default_root}"', folder_name="approved")

        assert explicit.job_id == blank.job_id == quoted.job_id
        service.run_image_export_job(job_id=blank.job_id)
        completed = service.get_image_export_job(batch_id=locked.batch_id, job_id=blank.job_id)
        assert (completed.state, completed.processed_count, completed.total_count) == ("COMPLETED", 1, 1)
        assert completed.destination == str(default_root / "approved")
        assert (default_root / "approved" / "images" / "source.jpg").is_file()
    finally:
        connection.close()


def test_blank_image_export_job_route_runs_the_real_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    connection, review, batch, _, run_id, dataset_id, frame_id = _services(tmp_path)
    try:
        locked = _approve_and_lock(review, batch, run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, key="images-default-route")
        source = tmp_path / "source.jpg"; source.write_bytes(b"image")
        default_root = tmp_path / "default-parent"; default_root.mkdir()
        from fleet_miner.application import batch_export as module
        monkeypatch.setattr(module, "default_image_export_root", lambda: default_root)
        service = BatchExportService(review._outputs, batch._batches, ExportRepository(connection), tmp_path / "exports", datasets=_Datasets(tmp_path), artifacts=_Artifacts(source))
        app = create_app(application_services=type("Services", (), {"export_service": service})())

        with TestClient(app) as client:
            started = client.post(f"/api/batches/{locked.batch_id}/exports/images/local/jobs", json={"destination_root": "", "folder_name": "approved"}, headers={"X-Actor-Role": "LABELING_MANAGER"})
            completed = client.get(f"/api/batches/{locked.batch_id}/exports/images/local/jobs/{started.json()['job_id']}", headers={"X-Actor-Role": "LABELING_MANAGER"})

        assert started.status_code == 202
        assert completed.json()["state"] == "COMPLETED"
        assert (default_root / "approved" / "images" / "source.jpg").is_file()
    finally:
        connection.close()


def test_local_image_export_translates_unavailable_source_artifact(tmp_path: Path) -> None:
    connection, review, batch, _, run_id, dataset_id, frame_id = _services(tmp_path)
    try:
        locked = _approve_and_lock(review, batch, run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, key="images-unavailable")
        destination = tmp_path / "destination"; destination.mkdir()
        service = BatchExportService(review._outputs, batch._batches, ExportRepository(connection), tmp_path / "exports", datasets=_Datasets(tmp_path), artifacts=_Artifacts(None))

        with pytest.raises(StorageValidationError, match="Không thể đọc ảnh nguồn"):
            service.export_images_local(batch_id=locked.batch_id, destination_root=str(destination), folder_name="fleet-approved-test")
    finally:
        connection.close()


def test_local_image_export_progress_is_reported_after_each_successful_copy(tmp_path: Path) -> None:
    root = tmp_path / "destination"; root.mkdir()
    sources = []
    for index in range(4):
        source = tmp_path / f"source-{index}.jpg"; source.write_bytes(f"image-{index}".encode())
        sources.append((f"frame-{index}", source))
    service = BatchExportService(None, None, None, tmp_path / "exports")
    progress: list[tuple[int, int, str]] = []

    result = service._copy_local_image_export(
        _PreparedLocalImageExport("batch", "run", root, root / "completed", tuple(sources)),
        on_progress=lambda processed, total, frame_id: progress.append((processed, total, frame_id)),
    )

    assert progress == [(1, 4, "frame-0"), (2, 4, "frame-1"), (3, 4, "frame-2"), (4, 4, "frame-3")]
    assert result.exported_count == 4


def test_local_image_export_failure_keeps_final_destination_absent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "destination"; root.mkdir()
    sources = []
    for index in range(4):
        source = tmp_path / f"source-{index}.jpg"; source.write_bytes(b"image")
        sources.append((f"frame-{index}", source))
    copied = 0
    from fleet_miner.application import batch_export as module
    original_copy = module.shutil.copy2

    def fail_on_third(source: Path, target: Path):
        nonlocal copied
        copied += 1
        if copied == 3: raise OSError("copy failed")
        return original_copy(source, target)

    monkeypatch.setattr(module.shutil, "copy2", fail_on_third)
    service = BatchExportService(None, None, None, tmp_path / "exports")
    progress: list[int] = []
    with pytest.raises(OSError):
        service._copy_local_image_export(
            _PreparedLocalImageExport("batch", "run", root, root / "failed", tuple(sources)),
            on_progress=lambda processed, _total, _frame: progress.append(processed),
        )

    assert progress == [1, 2]
    assert not (root / "failed").exists()
    assert not list(root.glob(".fleet-approved-*"))


def test_local_image_export_job_completes_with_actual_copy_count(tmp_path: Path) -> None:
    connection, review, batch, _, run_id, dataset_id, frame_id = _services(tmp_path)
    try:
        locked = _approve_and_lock(review, batch, run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, key="images-job")
        source = tmp_path / "source.jpg"; source.write_bytes(b"image")
        destination = tmp_path / "destination"; destination.mkdir()
        service = BatchExportService(review._outputs, batch._batches, ExportRepository(connection), tmp_path / "exports", datasets=_Datasets(tmp_path), artifacts=_Artifacts(source))
        started = service.start_image_export_job(batch_id=locked.batch_id, destination_root=str(destination), folder_name="job-output")
        assert (started.state, started.processed_count, started.total_count) == ("PENDING", 0, 1)
        assert service.start_image_export_job(batch_id=locked.batch_id, destination_root=str(destination), folder_name="job-output").job_id == started.job_id
        service.run_image_export_job(job_id=started.job_id)
        completed = service.get_image_export_job(batch_id=locked.batch_id, job_id=started.job_id)
        assert (completed.state, completed.processed_count, completed.total_count) == ("COMPLETED", 1, 1)
        assert completed.destination is not None and (Path(completed.destination) / "images" / "source.jpg").is_file()
    finally:
        connection.close()


def test_json_preview_is_pretty_while_download_stays_canonical(tmp_path: Path) -> None:
    connection, review, batch, exports, run_id, dataset_id, frame_id = _services(tmp_path)
    try:
        summary = batch.ensure_batch(run_id)
        review.save_decision(
            run_id=run_id,
            dataset_id=dataset_id,
            frame_id=frame_id,
            actor_id="reviewer",
            idempotency_key="approve-json-preview",
            command=ReviewDecisionCommand(
                run_id=run_id,
                dataset_id=dataset_id,
                batch_id=summary.batch_id,
                decision=ReviewDecision.APPROVE,
            ),
        )
        locked = batch.lock_batch(
            batch_id=summary.batch_id,
            actor_id="manager",
            expected_revision=batch.get_summary(summary.batch_id).revision,
            idempotency_key="lock-json-preview",
        )

        preview = exports.preview(locked.batch_id, "JSON")
        assert '\n  "batch_id"' in preview.rendered_preview
        assert '\n  "items": [' in preview.rendered_preview
        rendered = json.loads(preview.rendered_preview)
        assert rendered["batch_id"] == locked.batch_id
        assert rendered["item_count"] == len(preview.items)

        created = exports.create(batch_id=locked.batch_id, actor_id="manager", idempotency_key="json-preview-file", format="JSON")
        payload, media, _ = exports.download(locked.batch_id, created.export_id)
        assert media == "application/json"
        assert json.loads(payload) == rendered
        assert payload.decode("utf-8") != preview.rendered_preview
    finally:
        connection.close()


def test_jsonl_preview_is_pretty_while_download_remains_ndjson(tmp_path: Path) -> None:
    connection, review, batch, exports, run_id, dataset_id, frame_id = _services(tmp_path)
    try:
        summary = batch.ensure_batch(run_id)
        review.save_decision(
            run_id=run_id,
            dataset_id=dataset_id,
            frame_id=frame_id,
            actor_id="reviewer",
            idempotency_key="approve-jsonl-preview",
            command=ReviewDecisionCommand(
                run_id=run_id,
                dataset_id=dataset_id,
                batch_id=summary.batch_id,
                decision=ReviewDecision.APPROVE,
            ),
        )
        locked = batch.lock_batch(
            batch_id=summary.batch_id,
            actor_id="manager",
            expected_revision=batch.get_summary(summary.batch_id).revision,
            idempotency_key="lock-jsonl-preview",
        )

        preview = exports.preview(locked.batch_id, "JSONL")
        assert "{\n" in preview.rendered_preview
        assert "\n  \"batch_id\"" in preview.rendered_preview

        created = exports.create(batch_id=locked.batch_id, actor_id="manager", idempotency_key="jsonl-preview-file", format="JSONL")
        payload, media, _ = exports.download(locked.batch_id, created.export_id)
        assert media == "application/x-ndjson"
        lines = [line for line in payload.decode("utf-8").splitlines() if line.strip()]
        assert len(lines) == created.item_count
        assert [json.loads(line) for line in lines] == list(preview.items)
    finally:
        connection.close()


def test_delete_export_removes_artifact_and_export_only_dependents(tmp_path: Path) -> None:
    connection, review, batch, exports, run_id, dataset_id, frame_id = _services(tmp_path)
    try:
        locked = _approve_and_lock(review, batch, run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, key="delete")
        created = exports.create(batch_id=locked.batch_id, actor_id="manager", idempotency_key="delete-export", format="JSON")
        repository = ExportRepository(connection)
        artifact = Path(str(repository.get_export(created.export_id)["file_uri"]))
        repository.add_item(created.export_id, int(repository.get_approved_frames_for_export(locked.batch_id)[0]["run_frame_id"]), row_number=1)
        assert connection.execute("SELECT COUNT(*) FROM export_idempotency WHERE export_id = ?", (created.export_id,)).fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM export_items WHERE export_id = ?", (created.export_id,)).fetchone()[0] == 1

        assert exports.delete(batch_id=locked.batch_id, export_id=created.export_id) is True
        assert repository.get_export(created.export_id) is None
        assert not artifact.exists()
        assert exports.list_exports(locked.batch_id) == ()
        assert connection.execute("SELECT COUNT(*) FROM export_idempotency WHERE export_id = ?", (created.export_id,)).fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM export_items WHERE export_id = ?", (created.export_id,)).fetchone()[0] == 0
        assert batch.get_summary(locked.batch_id).status.value == "LOCKED"
    finally:
        connection.close()


def test_delete_export_rejects_wrong_batch_and_outside_root(tmp_path: Path) -> None:
    connection, review, batch, exports, run_id, dataset_id, frame_id = _services(tmp_path)
    try:
        locked = _approve_and_lock(review, batch, run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, key="delete-safety")
        created = exports.create(batch_id=locked.batch_id, actor_id="manager", idempotency_key="delete-safety-export", format="JSON")
        repository = ExportRepository(connection)
        row = repository.get_export(created.export_id)
        artifact = Path(str(row["file_uri"]))
        with pytest.raises(StorageNotFoundError):
            exports.delete(batch_id="another-batch", export_id=created.export_id)
        assert artifact.exists() and repository.get_export(created.export_id) is not None

        outside = tmp_path / "outside-export.json"
        outside.write_text("must remain", encoding="utf-8")
        with transaction(connection):
            connection.execute("UPDATE exports SET file_uri = ? WHERE export_id = ?", (str(outside), created.export_id))
        with pytest.raises(StorageValidationError):
            exports.delete(batch_id=locked.batch_id, export_id=created.export_id)
        assert outside.exists() and repository.get_export(created.export_id) is not None
    finally:
        connection.close()


def test_delete_export_cleans_stale_metadata_when_artifact_is_missing(tmp_path: Path) -> None:
    connection, review, batch, exports, run_id, dataset_id, frame_id = _services(tmp_path)
    try:
        locked = _approve_and_lock(review, batch, run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, key="delete-missing")
        created = exports.create(batch_id=locked.batch_id, actor_id="manager", idempotency_key="delete-missing-export", format="CSV")
        repository = ExportRepository(connection)
        artifact = Path(str(repository.get_export(created.export_id)["file_uri"]))
        artifact.unlink()
        assert exports.delete(batch_id=locked.batch_id, export_id=created.export_id) is True
        assert repository.get_export(created.export_id) is None
    finally:
        connection.close()
