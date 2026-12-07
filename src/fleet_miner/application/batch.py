"""Batch ownership, summary, and locking orchestration."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Mapping
from datetime import datetime

from fleet_miner.application.ports import (
    BatchContractSnapshot,
    BatchLockBlockerSnapshot,
)
from fleet_miner.domain.enums import BatchStatus
from fleet_miner.storage.database import transaction
from fleet_miner.storage.repositories import (
    AIOutputRepository,
    BatchRepository,
    ReviewRepository,
    RunRepository,
    StorageConflictError,
    StorageNotFoundError,
    StorageValidationError,
)


class BatchNotLockableError(StorageValidationError):
    """The server re-evaluated lock conditions and found blockers."""


def lock_request_hash(*, batch_id: str, expected_revision: int) -> str:
    payload = json.dumps(
        {"batch_id": batch_id, "expected_revision": expected_revision},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _timestamp(value: object) -> datetime:
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


class BatchService:
    """Expose one deterministic batch per completed run."""

    def __init__(
        self,
        runs: RunRepository,
        outputs: AIOutputRepository,
        reviews: ReviewRepository,
        batches: BatchRepository,
    ) -> None:
        self._runs = runs
        self._outputs = outputs
        self._reviews = reviews
        self._batches = batches

    def ensure_batch(self, run_id: str) -> BatchContractSnapshot:
        run = self._runs.get_run(run_id)
        if run is None:
            raise StorageNotFoundError(f"run '{run_id}' does not exist")
        if str(run["status"]).upper() != "COMPLETED":
            raise BatchNotLockableError("run must be completed before a batch can be created")
        selected = self._outputs.list_selected_candidate_rows(run_id)
        if not selected:
            raise BatchNotLockableError("run has no selected candidates")

        with transaction(self._batches.connection):
            batch = self._batches.get_by_run(run_id)
            if batch is None:
                batch_uuid = uuid.uuid5(uuid.NAMESPACE_URL, f"fleet-miner:{run_id}")
                batch_id = f"batch-{batch_uuid}"
                try:
                    self._batches.create_batch(batch_id, run_id, status=BatchStatus.DRAFT.value)
                except Exception as error:
                    raise StorageConflictError("could not create the canonical batch") from error
                batch = self._batches.get(batch_id)
            if batch is None:
                raise StorageValidationError("canonical batch was not persisted")
            existing = self._batches.get_items(str(batch["batch_id"]))
            existing_ids = [int(row["run_frame_id"]) for row in existing]
            selected_ids = [int(row["run_frame_id"]) for row in selected]
            if existing_ids != selected_ids:
                if batch["status"] == BatchStatus.LOCKED.value:
                    raise StorageConflictError("locked batch membership differs from persisted selection")
                if existing_ids and set(existing_ids) != set(selected_ids):
                    raise StorageConflictError("draft batch membership differs from persisted selection")
                for order, run_frame_id in enumerate(selected_ids, start=1):
                    self._batches.connection.execute(
                        "INSERT OR IGNORE INTO batch_items (batch_id, run_frame_id, display_order) VALUES (?, ?, ?)",
                        (batch["batch_id"], run_frame_id, order),
                    )
                self._batches.connection.execute(
                    "UPDATE batches SET revision = revision + 1, updated_at = CURRENT_TIMESTAMP WHERE batch_id = ?",
                    (batch["batch_id"],),
                )
        return self.get_summary(str(batch["batch_id"]))

    def get_summary(self, batch_id: str) -> BatchContractSnapshot:
        batch = self._batches.get(batch_id)
        if batch is None:
            raise StorageNotFoundError(f"batches.batch_id '{batch_id}' does not exist")
        return self._snapshot(batch)

    def lock_batch(
        self,
        *,
        batch_id: str,
        actor_id: str,
        expected_revision: int,
        idempotency_key: str,
    ) -> BatchContractSnapshot:
        def check(batch: Mapping[str, object]) -> None:
            summary = self._snapshot(batch)
            if not summary.lockable:
                codes = ", ".join(item.code for item in summary.blocking_reasons)
                raise BatchNotLockableError(codes or "batch is not lockable")

        row = self._batches.lock_batch_atomic(
            batch_id=batch_id,
            expected_revision=expected_revision,
            actor_id=actor_id,
            idempotency_key=idempotency_key,
            request_hash=lock_request_hash(batch_id=batch_id, expected_revision=expected_revision),
            blocker_check=check,
        )
        return self.get_summary(str(row["batch_id"]))

    def _snapshot(self, batch: Mapping[str, object]) -> BatchContractSnapshot:
        batch_id = str(batch["batch_id"])
        run_id = str(batch["run_id"])
        items = self._batches.get_items(batch_id)
        run = self._runs.get_run(run_id)
        blockers: list[BatchLockBlockerSnapshot] = []
        if run is None:
            blockers.append(BatchLockBlockerSnapshot("RUN_NOT_FOUND", "Run không tồn tại."))
        elif str(run["status"]).upper() != "COMPLETED":
            blockers.append(BatchLockBlockerSnapshot("RUN_NOT_COMPLETED", "Run chưa hoàn tất."))
        selected = self._outputs.list_selected_candidate_rows(run_id)
        if not items:
            blockers.append(BatchLockBlockerSnapshot("NO_SELECTED_CANDIDATES", "Batch chưa có candidate được chọn."))
        if len(items) != len(selected) or [int(row["run_frame_id"]) for row in items] != [int(row["run_frame_id"]) for row in selected]:
            blockers.append(BatchLockBlockerSnapshot("MEMBERSHIP_MISMATCH", "Membership không khớp selection đã lưu."))
        decisions = self._reviews.latest_decisions(tuple(int(row["run_frame_id"]) for row in items))
        approved = sum(row["decision"] == "APPROVE" for row in decisions.values())
        rejected = sum(row["decision"] == "REJECT" for row in decisions.values())
        pending = len(items) - approved - rejected
        if pending > 0 and batch["status"] != BatchStatus.LOCKED.value:
            blockers.append(BatchLockBlockerSnapshot("PENDING_DECISIONS", "Còn candidate chưa duyệt."))
        if approved == 0 and batch["status"] != BatchStatus.LOCKED.value:
            blockers.append(BatchLockBlockerSnapshot("NO_APPROVED_CANDIDATES", "Batch cần ít nhất một candidate được chấp nhận."))
        lockable = batch["status"] == BatchStatus.DRAFT.value and not blockers
        return BatchContractSnapshot(
            batch_id=batch_id,
            run_id=run_id,
            status=BatchStatus(str(batch["status"])),
            revision=int(batch["revision"]),
            selected_count=len(items),
            approved_count=approved,
            rejected_count=rejected,
            pending_count=pending,
            lockable=lockable,
            blocking_reasons=tuple(blockers),
            created_at=_timestamp(batch["created_at"]),
            updated_at=_timestamp(batch["updated_at"]),
            locked_at=_timestamp(batch["locked_at"]) if batch["locked_at"] else None,
        )
