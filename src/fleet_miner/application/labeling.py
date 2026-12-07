"""Provider-neutral push and annotation synchronization application service."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import RLock

from fleet_miner.application.batch import BatchService
from fleet_miner.application.labeling_connectors import (
    AssetPayload,
    CapabilitySnapshot,
    CvatConnector,
    ExternalJobSpec,
    LabelingConnector,
    LabelStudioConnector,
)
from fleet_miner.application.review_artifacts import ReviewArtifactResolver
from fleet_miner.application.segmentation_labeling import SegmentationLabelingError, canonicalize, label_mapping
from fleet_miner.storage.database import transaction
from fleet_miner.storage.repositories import (
    AIOutputRepository,
    BatchRepository,
    DatasetRepository,
    ExportRepository,
    StorageConflictError,
    StorageNotFoundError,
    StorageValidationError,
)


class LabelingError(StorageValidationError):
    pass


@dataclass(frozen=True, slots=True)
class LabelingProviderSnapshot:
    provider: str
    configured: bool
    reachable: bool | None
    capabilities: tuple[dict[str, object], ...]
    base_url: str | None = None
    configuration_source: str | None = None


@dataclass(frozen=True, slots=True)
class LabelingBatchSnapshot:
    batch_id: str
    run_id: str
    dataset_id: str
    dataset_name: str | None
    task: str | None
    model_id: str | None
    selected_count: int
    approved_count: int
    locked_at: str | None
    eligible: bool
    blockers: tuple[dict[str, str], ...]


@dataclass(frozen=True, slots=True)
class LabelingPreflightSnapshot:
    batch_id: str
    provider: str
    project_id: str
    task: str | None
    approved_count: int
    asset_ready_count: int
    mapping_ready_count: int
    unsupported_count: int
    ready: bool
    can_push: bool
    annotation_ready: bool
    blockers: tuple[dict[str, str], ...]
    warnings: tuple[dict[str, str], ...]
    capabilities: tuple[dict[str, object], ...]


@dataclass(frozen=True, slots=True)
class LabelingJobSnapshot:
    labeling_job_id: str
    batch_id: str
    provider: str
    external_project_id: str
    external_project_name: str | None
    external_job_id: str | None
    state: str
    task: str
    item_count: int
    external_url: str | None
    created_at: str
    updated_at: str
    last_error: str | None


@dataclass(frozen=True, slots=True)
class LabelingMappingSnapshot:
    job_item_id: int
    run_frame_id: int
    dataset_id: str
    frame_id: str
    external_item_id: str | None
    state: str
    synced_at: str | None


@dataclass(frozen=True, slots=True)
class LabelingSyncSnapshot:
    sync_id: str
    labeling_job_id: str
    status: str
    imported_count: int
    unchanged_count: int
    warning_count: int
    failed_count: int
    items: tuple[dict[str, object], ...]


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class LabelingService:
    def __init__(
        self,
        *,
        batches: BatchRepository,
        exports: ExportRepository,
        outputs: AIOutputRepository,
        datasets: DatasetRepository,
        batch_service: BatchService,
        artifacts: ReviewArtifactResolver,
        connectors: Mapping[str, LabelingConnector],
    ) -> None:
        self._batches, self._exports, self._outputs, self._datasets = batches, exports, outputs, datasets
        self._batch_service, self._artifacts, self._connectors = batch_service, artifacts, dict(connectors)
        self._connector_sources = {provider.upper(): "ENV" for provider in connectors}
        self._connector_lock = RLock()

    def providers(self) -> tuple[LabelingProviderSnapshot, ...]:
        result: list[LabelingProviderSnapshot] = []
        with self._connector_lock:
            configured = dict(self._connectors)
            sources = dict(self._connector_sources)
        for provider, connector in configured.items():
            connection = connector.test_connection()
            result.append(LabelingProviderSnapshot(provider, True, connection.reachable, (), getattr(connector, "url", None), sources.get(provider)))
        for provider in ("CVAT", "LABEL_STUDIO"):
            if provider not in configured:
                result.append(LabelingProviderSnapshot(provider, False, None, ()))
        return tuple(result)

    def configure_provider(self, provider: str, base_url: str, api_token: str, verify_tls: bool, auth_scheme: str | None = None) -> dict[str, object]:
        normalized = provider.upper()
        if normalized not in {"CVAT", "LABEL_STUDIO"}:
            raise LabelingError("unsupported labeling provider")
        connector: LabelingConnector
        if normalized == "CVAT":
            connector = CvatConnector(base_url, api_token, verify_tls=verify_tls, auth_scheme=auth_scheme or "Token")
        else:
            connector = LabelStudioConnector(base_url, api_token, verify_tls=verify_tls)
        connection = connector.test_connection()
        if not connection.reachable:
            raise LabelingError(connection.message or "cannot connect to the supplied provider URL")
        with self._connector_lock:
            self._connectors[normalized] = connector
            self._connector_sources[normalized] = "RUNTIME"
        return {"provider": normalized, "configured": True, "reachable": True, "base_url": connector.url, "message": connection.message}

    def locked_batches(self) -> tuple[LabelingBatchSnapshot, ...]:
        snapshots: list[LabelingBatchSnapshot] = []
        for row in self._batches.list_locked_for_labeling():
            approved = int(row["approved_count"])
            blockers = () if approved else ({"code": "NO_APPROVED_ITEMS", "message": "Batch không có frame được chấp nhận."},)
            snapshots.append(LabelingBatchSnapshot(str(row["batch_id"]), str(row["run_id"]), str(row["dataset_id"]), row["dataset_name"], row["task"], row["model_id"], int(row["selected_count"]), approved, row["locked_at"], not blockers, blockers))
        return tuple(snapshots)

    def list_projects(self, provider: str) -> tuple[dict[str, object], ...]:
        connector = self._connector(provider)
        return tuple(
            {"project_id": item.project_id, "name": item.name, "capabilities": list(item.capabilities)}
            for item in connector.list_projects()
        )

    def connection_test(self, provider: str) -> dict[str, object]:
        connection = self._connector(provider).test_connection()
        return {"provider": provider, "reachable": connection.reachable, "message": connection.message}

    def preflight(self, batch_id: str, provider: str, project_id: str) -> LabelingPreflightSnapshot:
        connector = self._connector(provider)
        summary = self._batch_service.get_summary(batch_id)
        blockers: list[dict[str, str]] = []
        warnings: list[dict[str, str]] = []
        if summary.status.value != "LOCKED":
            blockers.append({"code": "BATCH_NOT_LOCKED", "message": "Batch phải được khóa trước khi gán nhãn."})
        if summary.approved_count == 0:
            blockers.append({"code": "NO_APPROVED_ITEMS", "message": "Batch không có item APPROVE."})
        try:
            project = connector.validate_project(project_id)
        except Exception:
            project = None
            blockers.append({"code": "PROJECT_UNAVAILABLE", "message": "Provider project không tồn tại hoặc không thể truy cập."})
        items = self._exports.get_approved_frames_for_export(batch_id) if summary.status.value == "LOCKED" else []
        task = self._task_for_items(items)
        capabilities = {item.task: item for item in connector.capabilities(project_id)} if project is not None else {}
        capability_details = tuple(
            {
                "task": capability.task,
                "supported": capability.supported,
                "reason": capability.reason,
                "code": capability.code,
                "evidence": dict(capability.evidence),
            }
            for capability in capabilities.values()
        )
        if task is None:
            blockers.append({"code": "TASK_UNAVAILABLE", "message": "Không xác định được task của batch."})
        elif project is not None and (task not in capabilities or not capabilities[task].supported):
            capability = capabilities.get(task, CapabilitySnapshot(task, False, "unsupported"))
            capability_issue = {
                "code": capability.code or "CAPABILITY_UNSUPPORTED",
                "message": capability.reason or "Provider không hỗ trợ task.",
            }
            if capability.code in {"PROJECT_LABELS_MISSING", "SEGMENTATION_PROJECT_LABELS_MISSING"}:
                warnings.append(capability_issue)
            else:
                blockers.append(capability_issue)
        asset_ready = 0
        for row in items:
            record = self._outputs.get_ai_output(str(summary.run_id), str(row["dataset_id"]), str(row["frame_id"]))
            if record is None:
                continue
            try:
                self._artifacts.render(
                    artifact_type="source", record=record, dataset_root_uri=self._dataset_root(str(row["dataset_id"]))
                )
                asset_ready += 1
            except Exception:
                pass
        if asset_ready != len(items):
            blockers.append({"code": "ASSET_UNAVAILABLE", "message": "Một số source asset không khả dụng an toàn."})

        can_push = not blockers and len(items) > 0
        annotation_ready = (
            task is not None
            and task in capabilities
            and capabilities[task].supported
            and not any(item["code"] in {"PROJECT_LABELS_MISSING", "SEGMENTATION_PROJECT_LABELS_MISSING"} for item in warnings)
        )
        return LabelingPreflightSnapshot(
            batch_id=batch_id,
            provider=provider,
            project_id=project.project_id if project is not None else project_id,
            task=task,
            approved_count=len(items),
            asset_ready_count=asset_ready,
            mapping_ready_count=len(items),
            unsupported_count=0,
            ready=can_push,
            can_push=can_push,
            annotation_ready=annotation_ready,
            blockers=tuple(blockers),
            warnings=tuple(warnings),
            capabilities=capability_details,
        )

    def push(
        self, batch_id: str, provider: str, project_id: str, actor_id: str, idempotency_key: str
    ) -> LabelingJobSnapshot:
        preflight = self.preflight(batch_id, provider, project_id)
        if not preflight.ready:
            raise LabelingError(", ".join(item["code"] for item in preflight.blockers) or "labeling preflight blocked")
        request_hash = _hash({"batch_id": batch_id, "provider": provider, "project_id": project_id})
        with transaction(self._batches.connection):
            replay = self._batches.connection.execute(
                "SELECT resource_id, request_hash FROM labeling_idempotency WHERE operation='PUSH' AND actor_id=? AND idempotency_key=?",
                (actor_id, idempotency_key),
            ).fetchone()
            if replay:
                if replay["request_hash"] != request_hash:
                    raise StorageConflictError("idempotency key was already used with a different labeling request")
                return self.get_job(str(replay["resource_id"]))
            job_id = f"label-{uuid.uuid4()}"
            now = _now()
            self._batches.connection.execute(
                "INSERT INTO labeling_jobs (labeling_job_id,batch_id,provider,external_project_id,external_project_name,task_type,state,item_count,correlation_id,request_hash,created_by,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    job_id,
                    batch_id,
                    provider,
                    project_id,
                    None,
                    preflight.task,
                    "CREATING",
                    preflight.approved_count,
                    job_id,
                    request_hash,
                    actor_id,
                    now,
                    now,
                ),
            )
            rows = self._exports.get_approved_frames_for_export(batch_id)
            assets: list[AssetPayload] = []
            # Batch ownership is the server-side source of the run identity.
            # A batch ID is not interchangeable with the run ID required by
            # canonical output lookup.
            run_id = str(self._batch_service.get_summary(batch_id).run_id)
            for row in rows:
                record = self._outputs.get_ai_output(
                    run_id, str(row["dataset_id"]), str(row["frame_id"])
                )
                if record is None:
                    raise LabelingError("canonical output unavailable")
                content, media_type = self._artifacts.render(
                    artifact_type="source", record=record, dataset_root_uri=self._dataset_root(str(row["dataset_id"]))
                )
                ext = ".png" if "png" in media_type.lower() else ".jpg"
                assets.append(AssetPayload(str(row["frame_id"]), f"{row['frame_id']}{ext}", content, media_type))
                self._batches.connection.execute(
                    "INSERT INTO labeling_job_items (labeling_job_id,run_frame_id,dataset_id,frame_id,mapping_state) VALUES (?,?,?,?,?)",
                    (job_id, int(row["run_frame_id"]), str(row["dataset_id"]), str(row["frame_id"]), "PENDING"),
                )
            self._batches.connection.execute(
                "INSERT INTO labeling_idempotency (operation,actor_id,idempotency_key,request_hash,resource_id) VALUES ('PUSH',?,?,?,?)",
                (actor_id, idempotency_key, request_hash, job_id),
            )
        try:
            result = self._connector(provider).create_or_reconcile_job(
                ExternalJobSpec(job_id, batch_id, provider, project_id, preflight.task or "", job_id), tuple(assets)
            )
        except Exception as error:
            err_msg = str(error) or repr(error)
            print(f"[LABELING_PUSH_ERROR] Job {job_id} failed: {err_msg}")
            self._batches.connection.execute(
                "UPDATE labeling_jobs SET state='UNKNOWN', last_error=?, updated_at=? WHERE labeling_job_id=?",
                (f"provider request failed: {err_msg}", _now(), job_id),
            )
            raise LabelingError(f"Provider request failed: {err_msg}") from error
        with transaction(self._batches.connection):
            self._batches.connection.execute(
                "UPDATE labeling_jobs SET external_job_id=?, external_identity_json=?, state=?, external_url=?, updated_at=? WHERE labeling_job_id=?",
                (
                    result.external_job_id,
                    json.dumps({"external_job_id": result.external_job_id}),
                    result.state,
                    result.external_url,
                    _now(),
                    job_id,
                ),
            )
            for frame_id, external_id in result.mappings.items():
                self._batches.connection.execute(
                    "UPDATE labeling_job_items SET external_item_id=?, external_identity_json=?, mapping_state='READY' WHERE labeling_job_id=? AND frame_id=?",
                    (external_id, json.dumps({"provider_native_item_id": external_id}), job_id, frame_id),
                )
        return self.get_job(job_id)

    def list_jobs(self, batch_id: str) -> tuple[LabelingJobSnapshot, ...]:
        rows = self._batches.connection.execute(
            "SELECT * FROM labeling_jobs WHERE batch_id=? ORDER BY created_at DESC", (batch_id,)
        ).fetchall()
        return tuple(self._job(row) for row in rows)

    def get_job(self, job_id: str) -> LabelingJobSnapshot:
        row = self._batches.connection.execute(
            "SELECT * FROM labeling_jobs WHERE labeling_job_id=?", (job_id,)
        ).fetchone()
        if row is None:
            raise StorageNotFoundError(f"labeling job '{job_id}' does not exist")
        return self._job(row)

    def mappings(self, job_id: str) -> tuple[LabelingMappingSnapshot, ...]:
        self.get_job(job_id)
        rows = self._batches.connection.execute(
            "SELECT * FROM labeling_job_items WHERE labeling_job_id=? ORDER BY job_item_id", (job_id,)
        ).fetchall()
        return tuple(
            LabelingMappingSnapshot(
                int(row["job_item_id"]),
                int(row["run_frame_id"]),
                str(row["dataset_id"]),
                str(row["frame_id"]),
                row["external_item_id"],
                str(row["mapping_state"]),
                row["synced_at"],
            )
            for row in rows
        )

    def refresh(self, job_id: str) -> LabelingJobSnapshot:
        job = self.get_job(job_id)
        identity = {"external_job_id": job.external_job_id}
        status = self._connector(job.provider).refresh_job(identity)
        self._batches.connection.execute(
            "UPDATE labeling_jobs SET state=?, updated_at=? WHERE labeling_job_id=?", (status.state, _now(), job_id)
        )
        return self.get_job(job_id)

    def sync(
        self, job_id: str, actor_id: str, idempotency_key: str, *, failed_only: bool = False
    ) -> LabelingSyncSnapshot:
        job = self.get_job(job_id)
        request_hash = _hash({"job_id": job_id, "failed_only": failed_only})
        with transaction(self._batches.connection):
            replay = self._batches.connection.execute(
                "SELECT resource_id, request_hash FROM labeling_idempotency WHERE operation='SYNC' AND actor_id=? AND idempotency_key=?",
                (actor_id, idempotency_key),
            ).fetchone()
            if replay:
                if replay["request_hash"] != request_hash:
                    raise StorageConflictError("idempotency key conflict")
                return self.get_sync(str(replay["resource_id"]))
            sync_id = f"sync-{uuid.uuid4()}"
            self._batches.connection.execute(
                "INSERT INTO labeling_sync_runs (sync_id,labeling_job_id,actor_id,status) VALUES (?,?,?,'RUNNING')",
                (sync_id, job_id, actor_id),
            )
            self._batches.connection.execute(
                "INSERT INTO labeling_idempotency (operation,actor_id,idempotency_key,request_hash,resource_id) VALUES ('SYNC',?,?,?,?)",
                (actor_id, idempotency_key, request_hash, sync_id),
            )
        rows = [
            row
            for row in self._batches.get_labeling_job_items(job_id, failed_only=failed_only)
            if row["external_item_id"] is not None
        ]
        annotations = (
            self._connector(job.provider).fetch_annotations(
                {"external_job_id": job.external_job_id}, tuple(str(row["external_item_id"]) for row in rows)
            )
            if rows
            else ()
        )
        by_item = {item.external_item_id: item for item in annotations}
        mapping: dict[str, int] | None = None
        mapping_error: str | None = None
        if job.task == "segmentation":
            try:
                project = self._connector(job.provider).validate_project(job.external_project_id)
                mapping = label_mapping(job.provider, project.raw)
            except Exception as error:
                mapping_error = str(error)
        run_id = str(self._batch_service.get_summary(job.batch_id).run_id)
        counts = {"IMPORTED": 0, "UNCHANGED": 0, "WARNING": 0, "FAILED": 0}
        items: list[dict[str, object]] = []
        for row in rows:
            annotation = by_item.get(str(row["external_item_id"]))
            result = "FAILED" if annotation is None else "IMPORTED"
            if annotation is not None:
                exists = self._batches.connection.execute(
                    "SELECT 1 FROM labeling_annotation_versions WHERE job_item_id=? AND external_annotation_id=? AND fingerprint=?",
                    (row["job_item_id"], annotation.annotation_id, annotation.fingerprint),
                ).fetchone()
                if exists:
                    result = "UNCHANGED"
                else:
                    provenance: dict[str, object] = {
                        "provider": job.provider,
                        "job_id": job_id,
                        "external_item_id": annotation.external_item_id,
                    }
                    canonical_error: str | None = None
                    if job.task == "segmentation":
                        try:
                            if mapping_error is not None:
                                raise SegmentationLabelingError(mapping_error)
                            record = self._outputs.get_ai_output(run_id, str(row["dataset_id"]), str(row["frame_id"]))
                            if record is None:
                                raise SegmentationLabelingError("canonical output unavailable")
                            source = self._artifacts.resolve_source_path(
                                record=record, dataset_root_uri=self._dataset_root(str(row["dataset_id"]))
                            )
                            from PIL import Image

                            with Image.open(source) as image:
                                width, height = image.size
                            canonical = canonicalize(job.provider, annotation.payload, width=width, height=height, mapping=dict(mapping or {}))
                            artifact = self._artifacts.write_labeling_segmentation_mask(
                                job_id=job_id, frame_id=str(row["frame_id"]), fingerprint=annotation.fingerprint, mask=canonical.mask
                            )
                            provenance.update(
                                {
                                    "canonical_artifact_ref": {
                                        "uri": str(artifact), "artifact_type": "segmentation_ground_truth", "format": "png",
                                        "shape": list(canonical.mask.shape), "dtype": str(canonical.mask.dtype),
                                        "encoding": "class_id_mask", "background_id": 0,
                                    },
                                    "label_mapping": canonical.mapping,
                                    "label_mapping_identity": canonical.mapping_identity,
                                }
                            )
                        except (OSError, ValueError, SegmentationLabelingError) as error:
                            canonical_error = str(error)
                            provenance["canonicalization_error"] = canonical_error
                    self._batches.connection.execute(
                        "INSERT INTO labeling_annotation_versions (job_item_id,run_frame_id,provider,task_type,external_annotation_id,external_version,fingerprint,payload_json,provenance_json) VALUES (?,?,?,?,?,?,?,?,?)",
                        (
                            row["job_item_id"],
                            row["run_frame_id"],
                            job.provider,
                            job.task,
                            annotation.annotation_id,
                            annotation.version,
                            annotation.fingerprint,
                            json.dumps(annotation.payload),
                            json.dumps(provenance),
                        ),
                    )
                    if canonical_error is not None:
                        result = "WARNING"
            counts[result] += 1
            self._batches.connection.execute(
                "INSERT OR REPLACE INTO labeling_sync_items (sync_id,job_item_id,result,message,annotation_fingerprint) VALUES (?,?,?,?,?)",
                (
                    sync_id,
                    row["job_item_id"],
                    result,
                    None if annotation else "annotation unavailable",
                    annotation.fingerprint if annotation else None,
                ),
            )
            items.append({"frame_id": row["frame_id"], "result": result})
        status = "COMPLETED" if counts["FAILED"] == 0 else "PARTIAL"
        self._batches.connection.execute(
            "UPDATE labeling_sync_runs SET status=?, imported_count=?, unchanged_count=?, warning_count=?, failed_count=?, updated_at=? WHERE sync_id=?",
            (status, counts["IMPORTED"], counts["UNCHANGED"], counts["WARNING"], counts["FAILED"], _now(), sync_id),
        )
        return LabelingSyncSnapshot(
            sync_id,
            job_id,
            status,
            counts["IMPORTED"],
            counts["UNCHANGED"],
            counts["WARNING"],
            counts["FAILED"],
            tuple(items),
        )

    def get_sync(self, sync_id: str) -> LabelingSyncSnapshot:
        row = self._batches.connection.execute(
            "SELECT * FROM labeling_sync_runs WHERE sync_id=?", (sync_id,)
        ).fetchone()
        if row is None:
            raise StorageNotFoundError(f"sync '{sync_id}' does not exist")
        items = tuple(
            dict(item)
            for item in self._batches.connection.execute(
                "SELECT * FROM labeling_sync_items WHERE sync_id=? ORDER BY job_item_id", (sync_id,)
            ).fetchall()
        )
        return LabelingSyncSnapshot(
            str(row["sync_id"]),
            str(row["labeling_job_id"]),
            str(row["status"]),
            int(row["imported_count"]),
            int(row["unchanged_count"]),
            int(row["warning_count"]),
            int(row["failed_count"]),
            items,
        )

    def sync_history(self, job_id: str) -> tuple[LabelingSyncSnapshot, ...]:
        rows = self._batches.connection.execute(
            "SELECT sync_id FROM labeling_sync_runs WHERE labeling_job_id=? ORDER BY created_at DESC", (job_id,)
        ).fetchall()
        return tuple(self.get_sync(str(row["sync_id"])) for row in rows)

    def _connector(self, provider: str) -> LabelingConnector:
        try:
            with self._connector_lock:
                return self._connectors[provider.upper()]
        except KeyError as error:
            raise LabelingError("provider is not configured") from error

    def _dataset_root(self, dataset_id: str) -> str | None:
        row = self._datasets.get_dataset(dataset_id)
        return None if row is None else row["source_uri"]

    def _task_for_items(self, items: list[Mapping[str, object]]) -> str | None:
        tasks: set[str] = set()
        for row in items:
            record = self._outputs.get_ai_output(str(row["run_id"]), str(row["dataset_id"]), str(row["frame_id"]))
            if record and isinstance(record.get("perception_output"), Mapping):
                tasks.add(str(record["perception_output"].get("task_type", "")))
        return tasks.pop() if len(tasks) == 1 else None

    @staticmethod
    def _job(row: Mapping[str, object]) -> LabelingJobSnapshot:
        return LabelingJobSnapshot(
            str(row["labeling_job_id"]),
            str(row["batch_id"]),
            str(row["provider"]),
            str(row["external_project_id"]),
            row["external_project_name"],
            row["external_job_id"],
            str(row["state"]),
            str(row["task_type"]),
            int(row["item_count"]),
            row["external_url"],
            str(row["created_at"]),
            str(row["updated_at"]),
            row["last_error"],
        )
