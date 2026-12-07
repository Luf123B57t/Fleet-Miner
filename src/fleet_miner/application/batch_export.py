"""Approved-only Manifest v1 serialization and durable export orchestration."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import re
import tempfile
import uuid
import shutil
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

from fleet_miner.application.roots import default_image_export_root
from fleet_miner.application.ports import (
    ExportChecksumSnapshot,
    ExportFormat,
    ExportPreviewSnapshot,
    ExportSnapshot,
    LocalImageExportSnapshot,
)
from fleet_miner.application.review_artifacts import ReviewArtifactUnavailableError
from fleet_miner.local_uri import LocalURIError, normalize_user_path_input
from fleet_miner.storage.database import transaction
from fleet_miner.storage.repositories import (
    AIOutputRepository,
    BatchRepository,
    ExportRepository,
    StorageConflictError,
    StorageNotFoundError,
    StorageValidationError,
)

MANIFEST_SCHEMA = "fleet-miner-export-manifest/1.0"
logger = logging.getLogger(__name__)
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_PATH_KEYS = {
    "uri",
    "image_uri",
    "checkpoint_ref",
    "embedding_uri",
    "file_uri",
    "href",
    "path",
    "file_path",
    "raw_path",
    "source_path",
    "mask_path",
    "depth_path",
}
_CSV_FIELDS = (
    "schema_version", "run_id", "batch_id", "dataset_id", "frame_id", "task",
    "model_id", "model_family", "model_version", "rank", "final_score",
    "uncertainty", "novelty", "rarity", "reason_codes", "decision",
)


@dataclass(frozen=True, slots=True)
class LocalImageExportJobSnapshot:
    job_id: str
    batch_id: str
    run_id: str
    state: str
    processed_count: int
    total_count: int
    current_frame_id: str | None
    destination: str | None
    error: str | None

    def __post_init__(self) -> None:
        if not 0 <= self.processed_count <= self.total_count:
            raise ValueError("image export progress must be within total_count")
        if self.state == "COMPLETED" and (self.processed_count != self.total_count or self.destination is None or self.error is not None):
            raise ValueError("completed image export job is inconsistent")
        if self.state == "FAILED" and self.error is None:
            raise ValueError("failed image export job requires an error")


@dataclass(frozen=True, slots=True)
class _PreparedLocalImageExport:
    batch_id: str
    run_id: str
    root: Path
    final: Path
    sources: tuple[tuple[str, Path], ...]


@dataclass(frozen=True, slots=True)
class _LocalImageExportJob:
    snapshot: LocalImageExportJobSnapshot
    prepared: _PreparedLocalImageExport


def export_request_hash(*, batch_id: str, format: ExportFormat, schema_version: str) -> str:
    payload = json.dumps(
        {"batch_id": batch_id, "format": format, "schema_version": schema_version},
        sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _safe_value(value: object, *, artifact_type: str | None = None) -> object:
    if isinstance(value, Mapping):
        if isinstance(value.get("artifact_type"), str):
            return {
                "artifact_type": value["artifact_type"],
                "available": True,
                **{key: _safe_value(child) for key, child in value.items()
                   if key in {"format", "shape", "dtype", "checksum", "metadata"}},
            }
        return {
            str(key): _safe_value(child)
            for key, child in value.items()
            if str(key) not in _PATH_KEYS
        }
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [_safe_value(child) for child in value]
    return value


def _item(record: Mapping[str, object], *, batch_id: str) -> dict[str, object]:
    provenance = record.get("provenance") if isinstance(record.get("provenance"), Mapping) else {}
    frame = record.get("frame") if isinstance(record.get("frame"), Mapping) else {}
    perception = record.get("perception_output") if isinstance(record.get("perception_output"), Mapping) else {}
    selection = record.get("selection") if isinstance(record.get("selection"), Mapping) else {}
    scores = record.get("scores") if isinstance(record.get("scores"), Mapping) else {}
    uncertainty = record.get("uncertainty_result") if isinstance(record.get("uncertainty_result"), Mapping) else None
    return {
        "schema_version": MANIFEST_SCHEMA,
        "run_id": provenance.get("run_id"),
        "batch_id": batch_id,
        "dataset_id": frame.get("dataset_id"),
        "frame_id": frame.get("frame_id"),
        "task": perception.get("task_type"),
        "model": {
            "id": provenance.get("model_id"),
            "family": provenance.get("model_family"),
            "version": provenance.get("model_version"),
            "config_version": provenance.get("config_version"),
        },
        "rank": selection.get("rank"),
        "final_score": selection.get("final_score"),
        "reason_codes": selection.get("reason_codes", []),
        "decision": "APPROVE",
        "scores": {
            "uncertainty": _safe_value(scores.get("uncertainty")) if scores else None,
            "novelty": _safe_value(scores.get("novelty")) if scores else None,
            "rarity": _safe_value(scores.get("rarity")) if scores else None,
            "base_priority_score": scores.get("base_priority_score") if scores else None,
        },
        "uncertainty_result": _safe_value(uncertainty),
        "frame": _safe_value({key: value for key, value in frame.items() if key not in {"image_uri"}}),
        "prediction": _safe_value(perception),
    }


class BatchExportService:
    def __init__(self, outputs: AIOutputRepository, batches: BatchRepository, exports: ExportRepository, export_root: Path, datasets=None, artifacts=None) -> None:
        self._outputs = outputs
        self._batches = batches
        self._exports = exports
        self._root = export_root.resolve()
        self._datasets = datasets
        self._artifacts = artifacts
        self._image_export_jobs: dict[str, _LocalImageExportJob] = {}
        self._image_export_jobs_lock = threading.Lock()

    def export_images_local(self, *, batch_id: str, destination_root: str, folder_name: str) -> LocalImageExportSnapshot:
        return self._copy_local_image_export(self._prepare_local_image_export(
            batch_id=batch_id, destination_root=destination_root, folder_name=folder_name,
        ))

    def start_image_export_job(self, *, batch_id: str, destination_root: str, folder_name: str) -> LocalImageExportJobSnapshot:
        prepared = self._prepare_local_image_export(
            batch_id=batch_id, destination_root=destination_root, folder_name=folder_name,
        )
        with self._image_export_jobs_lock:
            for job in self._image_export_jobs.values():
                if job.snapshot.batch_id == batch_id and job.prepared.final == prepared.final and job.snapshot.state in {"PENDING", "RUNNING"}:
                    return job.snapshot
            snapshot = LocalImageExportJobSnapshot(
                job_id=f"image-export-{uuid.uuid4()}", batch_id=batch_id, run_id=prepared.run_id,
                state="PENDING", processed_count=0, total_count=len(prepared.sources),
                current_frame_id=None, destination=None, error=None,
            )
            self._image_export_jobs[snapshot.job_id] = _LocalImageExportJob(snapshot, prepared)
            logger.info("image export job prepared job_id=%s root=%s final=%s", snapshot.job_id, prepared.root, prepared.final)
            return snapshot

    def run_image_export_job(self, *, job_id: str) -> None:
        with self._image_export_jobs_lock:
            job = self._image_export_jobs.get(job_id)
            if job is None or job.snapshot.state != "PENDING":
                return
            self._replace_image_export_job(job, replace(job.snapshot, state="RUNNING"))

        def on_progress(processed_count: int, total_count: int, current_frame_id: str) -> None:
            with self._image_export_jobs_lock:
                current = self._image_export_jobs.get(job_id)
                if current is not None:
                    self._replace_image_export_job(current, replace(
                        current.snapshot, processed_count=processed_count,
                        total_count=total_count, current_frame_id=current_frame_id,
                    ))

        try:
            result = self._copy_local_image_export(job.prepared, on_progress=on_progress, job_id=job_id)
        except Exception:
            logger.exception("image export job failed job_id=%s root=%s final=%s", job_id, job.prepared.root, job.prepared.final)
            with self._image_export_jobs_lock:
                current = self._image_export_jobs.get(job_id)
                if current is not None:
                    self._replace_image_export_job(current, replace(
                        current.snapshot, state="FAILED", destination=None,
                        error="Không thể lưu ảnh đã chấp nhận.",
                    ))
            return
        with self._image_export_jobs_lock:
            current = self._image_export_jobs.get(job_id)
            if current is not None:
                self._replace_image_export_job(current, replace(
                    current.snapshot, state="COMPLETED",
                    processed_count=current.snapshot.total_count,
                    destination=result.destination, error=None,
                ))

    def get_image_export_job(self, *, batch_id: str, job_id: str) -> LocalImageExportJobSnapshot:
        with self._image_export_jobs_lock:
            job = self._image_export_jobs.get(job_id)
            if job is None or job.snapshot.batch_id != batch_id:
                raise StorageNotFoundError(f"image export job '{job_id}' does not exist")
            return job.snapshot

    def _replace_image_export_job(self, job: _LocalImageExportJob, snapshot: LocalImageExportJobSnapshot) -> None:
        self._image_export_jobs[snapshot.job_id] = replace(job, snapshot=snapshot)

    def _prepare_local_image_export(self, *, batch_id: str, destination_root: str, folder_name: str) -> _PreparedLocalImageExport:
        if not folder_name or folder_name in {".", ".."} or Path(folder_name).name != folder_name:
            raise StorageValidationError("folder_name must be one safe directory name")
        if self._datasets is None or self._artifacts is None:
            raise StorageValidationError("local image export is unavailable")
        batch = self._batches.get(batch_id)
        if batch is None: raise StorageNotFoundError(f"batches.batch_id '{batch_id}' does not exist")
        if batch["status"] != "LOCKED": raise StorageValidationError("batch must be LOCKED before local image export")
        raw_destination = destination_root.strip()
        if raw_destination:
            try:
                root = Path(normalize_user_path_input(raw_destination)).expanduser().resolve()
            except LocalURIError as exc:
                raise StorageValidationError(str(exc)) from exc
        else:
            root = default_image_export_root()
        if not root.is_dir(): raise StorageValidationError("destination_root must be an existing local directory")
        final = root / folder_name
        if final.exists(): raise StorageConflictError("local image export destination already exists")
        rows = self._exports.get_approved_frames_for_export(batch_id)
        if not rows: raise StorageValidationError("batch has no approved frames to export")
        sources: list[tuple[str, Path]] = []
        for row in rows:
            record = self._outputs.get_ai_output(str(row["run_id"]), str(row["dataset_id"]), str(row["frame_id"]))
            dataset = self._datasets.get_dataset(str(row["dataset_id"]))
            if record is None or dataset is None: raise StorageValidationError("approved source image is unavailable")
            try:
                source = self._artifacts.resolve_source_path(record=record, dataset_root_uri=dataset["source_uri"])
            except ReviewArtifactUnavailableError as exc:
                raise StorageValidationError("Không thể đọc ảnh nguồn của một frame đã được chấp nhận") from exc
            sources.append((str(row["frame_id"]), source))
        return _PreparedLocalImageExport(batch_id, str(batch["run_id"]), root, final, tuple(sources))

    def _copy_local_image_export(
        self,
        prepared: _PreparedLocalImageExport,
        *,
        on_progress: Callable[[int, int, str], None] | None = None,
        job_id: str | None = None,
    ) -> LocalImageExportSnapshot:
        stage = "CREATE_STAGING"
        try:
            logger.info("image export stage=%s job_id=%s root=%s final=%s", stage, job_id, prepared.root, prepared.final)
            temporary = Path(tempfile.mkdtemp(prefix=".fleet-approved-", dir=prepared.root))
            stage = "CREATE_IMAGES_DIRECTORY"
            image_dir = temporary / "images"; image_dir.mkdir()
            names = [path.name for _, path in prepared.sources]
            for index, (frame_id, source) in enumerate(prepared.sources, start=1):
                stage = "COPY"
                logger.debug("image export stage=%s job_id=%s index=%s frame_id=%s root=%s final=%s", stage, job_id, index, frame_id, prepared.root, prepared.final)
                name = source.name if names.count(source.name) == 1 else f"{source.stem}__{frame_id[:12]}{source.suffix}"
                shutil.copy2(source, image_dir / name)
                if on_progress is not None:
                    on_progress(index, len(prepared.sources), frame_id)
            if len(list(image_dir.iterdir())) != len(prepared.sources): raise StorageValidationError("local image export copy count mismatch")
            stage = "FINALIZE"
            logger.info("image export stage=%s job_id=%s root=%s final=%s", stage, job_id, prepared.root, prepared.final)
            os.replace(temporary, prepared.final)
        except Exception:
            logger.exception("image export stage failed stage=%s job_id=%s root=%s final=%s", stage, job_id, prepared.root, prepared.final)
            if "temporary" in locals():
                shutil.rmtree(temporary, ignore_errors=True)
            raise
        return LocalImageExportSnapshot(
            batch_id=prepared.batch_id, run_id=prepared.run_id, status="COMPLETED",
            exported_count=len(prepared.sources), destination=str(prepared.final),
        )

    def preview(self, batch_id: str, format: ExportFormat) -> ExportPreviewSnapshot:
        rows, items = self._approved_items(batch_id)
        preview_items = items[:10]
        rendered = self._render_preview(
            format,
            preview_items,
            batch_id=batch_id,
            run_id=str(rows[0]["run_id"]) if rows else "",
        )
        return ExportPreviewSnapshot(
            batch_id=batch_id,
            format=format,
            schema_version=MANIFEST_SCHEMA,
            item_count=len(items),
            items=tuple(preview_items),
            rendered_preview=rendered,
        )

    def create(self, *, batch_id: str, actor_id: str, idempotency_key: str, format: ExportFormat) -> ExportSnapshot:
        batch = self._batches.get(batch_id)
        if batch is None:
            raise StorageNotFoundError(f"batches.batch_id '{batch_id}' does not exist")
        if batch["status"] != "LOCKED":
            raise StorageValidationError("batch must be LOCKED before export")
        request_hash = export_request_hash(batch_id=batch_id, format=format, schema_version=MANIFEST_SCHEMA)
        replay = self._exports.get_export_by_idempotency(actor_id, idempotency_key)
        if replay is not None:
            if replay["request_hash"] != request_hash:
                raise StorageConflictError("idempotency key was already used with a different export request")
            return self._snapshot(replay, batch_id=batch_id, run_id=str(batch["run_id"]))
        rows, items = self._approved_items(batch_id)
        run_id = str(batch["run_id"])
        payload = self._serialize(format, items, batch_id=batch_id, run_id=run_id)
        digest = hashlib.sha256(payload).hexdigest()
        export_id = f"export-{uuid.uuid4()}"
        extension = {"CSV": "csv", "JSON": "json", "JSONL": "jsonl"}[format]
        filename = f"{_SAFE_NAME.sub('-', batch_id)}-{export_id}.{extension}"
        path = self._root / filename
        self._root.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=".fleet-export-", dir=self._root)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        try:
            with transaction(self._exports.connection):
                self._exports.create_export(
                    export_id, batch_id, format=format, schema_version=MANIFEST_SCHEMA,
                    file_uri=str(path), checksum=digest, checksum_algorithm="sha256",
                    item_count=len(items), filename=filename, batch_revision=int(batch["revision"]), created_by=actor_id,
                )
                self._exports.save_export_idempotency(
                    actor_id=actor_id, idempotency_key=idempotency_key, request_hash=request_hash, export_id=export_id
                )
        except Exception:
            path.unlink(missing_ok=True)
            replay = self._exports.get_export_by_idempotency(actor_id, idempotency_key)
            if replay is not None:
                if replay["request_hash"] != request_hash:
                    raise StorageConflictError("idempotency key was already used with a different export request")
                return self._snapshot(replay, batch_id=batch_id, run_id=run_id)
            raise
        row = self._exports.get_export(export_id)
        if row is None:
            raise StorageValidationError("export record was not persisted")
        return self._snapshot(row, batch_id=batch_id, run_id=run_id)

    def list_exports(self, batch_id: str) -> tuple[ExportSnapshot, ...]:
        batch = self._batches.get(batch_id)
        if batch is None:
            raise StorageNotFoundError(f"batches.batch_id '{batch_id}' does not exist")
        return tuple(self._snapshot(row, batch_id=batch_id, run_id=str(batch["run_id"])) for row in self._exports.list_exports(batch_id))

    def get_export(self, batch_id: str, export_id: str) -> ExportSnapshot:
        row = self._exports.get_export(export_id)
        if row is None or str(row["batch_id"]) != batch_id:
            raise StorageNotFoundError(f"exports.export_id '{export_id}' does not exist")
        batch = self._batches.get(batch_id)
        return self._snapshot(row, batch_id=batch_id, run_id=str(batch["run_id"]) if batch else "")

    def delete(self, *, batch_id: str, export_id: str) -> bool:
        row = self._exports.get_export(export_id)
        if row is None or str(row["batch_id"]) != batch_id:
            raise StorageNotFoundError(f"exports.export_id '{export_id}' does not exist")
        path = Path(str(row["file_uri"])).resolve()
        if path == self._root or self._root not in path.parents:
            raise StorageValidationError("export artifact is outside the trusted export root")

        tombstone: Path | None = None
        if path.exists():
            if not path.is_file():
                raise StorageValidationError("export artifact is not a file")
            tombstone = path.with_name(f".delete-export-{uuid.uuid4()}.tmp")
            os.replace(path, tombstone)
        try:
            with transaction(self._exports.connection):
                if not self._exports.delete_export(export_id):
                    raise StorageNotFoundError(f"exports.export_id '{export_id}' does not exist")
        except Exception:
            if tombstone is not None and tombstone.exists():
                os.replace(tombstone, path)
            raise
        if tombstone is not None:
            tombstone.unlink(missing_ok=True)
        return True

    def download(self, batch_id: str, export_id: str) -> tuple[bytes, str, str]:
        row = self._exports.get_export(export_id)
        if row is None or str(row["batch_id"]) != batch_id:
            raise StorageNotFoundError(f"exports.export_id '{export_id}' does not exist")
        path = Path(str(row["file_uri"])).resolve()
        if self._root not in path.parents or not path.is_file():
            raise StorageNotFoundError("export artifact is unavailable")
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != row["checksum"]:
            raise StorageConflictError("export artifact checksum does not match its persisted record")
        media = {"CSV": "text/csv", "JSON": "application/json", "JSONL": "application/x-ndjson"}[str(row["format"])]
        return payload, media, str(row["filename"])

    def _approved_items(self, batch_id: str) -> tuple[list[Any], list[dict[str, object]]]:
        rows = self._exports.get_approved_frames_for_export(batch_id)
        items: list[dict[str, object]] = []
        for row in rows:
            record = self._outputs.get_ai_output(str(row["run_id"]), str(row["dataset_id"]), str(row["frame_id"]))
            if record is None:
                raise StorageValidationError("approved candidate output is unavailable")
            items.append(_item(record, batch_id=batch_id))
        return rows, items

    @staticmethod
    def _serialize(format: ExportFormat, items: Sequence[Mapping[str, object]], *, batch_id: str, run_id: str) -> bytes:
        if format == "JSON":
            return (json.dumps({"schema_version": MANIFEST_SCHEMA, "run_id": run_id, "batch_id": batch_id, "item_count": len(items), "items": list(items)}, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        if format == "JSONL":
            return ("\n".join(json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False) for item in items) + ("\n" if items else "")).encode("utf-8")
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=_CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for item in items:
            model = item.get("model") if isinstance(item.get("model"), Mapping) else {}
            scores = item.get("scores") if isinstance(item.get("scores"), Mapping) else {}
            writer.writerow({
                "schema_version": item.get("schema_version", MANIFEST_SCHEMA), "run_id": item.get("run_id", run_id), "batch_id": batch_id,
                "dataset_id": item.get("dataset_id", ""), "frame_id": item.get("frame_id", ""), "task": item.get("task", ""),
                "model_id": model.get("id", ""), "model_family": model.get("family", ""), "model_version": model.get("version", ""),
                "rank": item.get("rank", ""), "final_score": item.get("final_score", ""),
                "uncertainty": scores.get("uncertainty", ""), "novelty": scores.get("novelty", ""), "rarity": scores.get("rarity", ""),
                "reason_codes": json.dumps(item.get("reason_codes", []), separators=(",", ":")), "decision": "APPROVE",
            })
        return buffer.getvalue().encode("utf-8")

    @staticmethod
    def _render_preview(format: ExportFormat, items: Sequence[Mapping[str, object]], *, batch_id: str, run_id: str) -> str:
        if format == "JSON":
            return json.dumps(
                {
                    "schema_version": MANIFEST_SCHEMA,
                    "run_id": run_id,
                    "batch_id": batch_id,
                    "item_count": len(items),
                    "items": list(items),
                },
                sort_keys=True,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
        if format == "JSONL":
            return "\n\n".join(
                json.dumps(item, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
                for item in items
            )
        return BatchExportService._serialize(format, items, batch_id=batch_id, run_id=run_id).decode("utf-8")

    @staticmethod
    def _snapshot(row: Mapping[str, object], *, batch_id: str, run_id: str) -> ExportSnapshot:
        return ExportSnapshot(
            export_id=str(row["export_id"]), batch_id=batch_id, run_id=run_id,
            format=str(row["format"]), schema_version=str(row["schema_version"]), filename=str(row["filename"]),
            item_count=int(row["item_count"]),
            checksum=ExportChecksumSnapshot(str(row["checksum_algorithm"]), str(row["checksum"])),
            created_at=datetime.fromisoformat(str(row["created_at"]).replace("Z", "+00:00")).replace(tzinfo=UTC),
            download_href=f"/api/batches/{batch_id}/exports/{row['export_id']}/download",
        )
