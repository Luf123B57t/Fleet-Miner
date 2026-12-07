"""SQLite-backed durable run checkpoints."""

from __future__ import annotations

import json
import pickle
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fleet_miner.application.orchestrator import (
    OrchestrationStage,
    RunCheckpoint,
    StageFailure,
)
from fleet_miner.application.ports import CreateRunCommand
from fleet_miner.domain.enums import RunStatus
from fleet_miner.storage.database import close_database, connect_database, connect_database_readonly


class SQLiteRunCheckpointRepository:
    """Persist opaque stage values while keeping every connection thread-local.

    Checkpoint payloads are application-owned values written by this process;
    they are not an import format.  The explicit columns keep status reads and
    recovery diagnostics inspectable without deserializing stage payloads.
    """

    def __init__(self, database_path: str | Path, *, read_only: bool = False) -> None:
        self._database_path = Path(database_path)
        self._read_only = read_only

    def _connect(self):
        return connect_database_readonly(self._database_path) if self._read_only else connect_database(self._database_path)

    def get(self, run_id: str) -> RunCheckpoint:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM run_checkpoints WHERE run_id = ?", (run_id,)
            ).fetchone()
        finally:
            close_database(connection)
        if row is None:
            raise KeyError(f"run '{run_id}' does not exist")
        return self._checkpoint_from_row(row)

    def save(self, checkpoint: RunCheckpoint) -> None:
        if self._read_only:
            raise RuntimeError("checkpoint repository is read-only")
        command_payload = sqlite_payload(
            {"command": checkpoint.command, "encoder_identity": checkpoint.encoder_identity,
             "model_checkpoint_identity": checkpoint.model_checkpoint_identity}
        )
        stage_data_payload = sqlite_payload(dict(checkpoint.stage_data))
        failure = checkpoint.failure
        connection = self._connect()
        try:
            connection.execute(
                """
                INSERT INTO run_checkpoints (
                    run_id, command_payload, state, completed_stages_json,
                    current_stage, restart_from, stage_data_payload, total_frames,
                    processed_frames, failed_frames, failure_stage, failure_message,
                    failure_retryable, failure_code, revision, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    command_payload = excluded.command_payload,
                    state = excluded.state,
                    completed_stages_json = excluded.completed_stages_json,
                    current_stage = excluded.current_stage,
                    restart_from = excluded.restart_from,
                    stage_data_payload = excluded.stage_data_payload,
                    total_frames = excluded.total_frames,
                    processed_frames = excluded.processed_frames,
                    failed_frames = excluded.failed_frames,
                    failure_stage = excluded.failure_stage,
                    failure_message = excluded.failure_message,
                    failure_retryable = excluded.failure_retryable,
                    failure_code = excluded.failure_code,
                    revision = excluded.revision,
                    updated_at = excluded.updated_at
                """,
                (
                    checkpoint.run_id,
                    command_payload,
                    checkpoint.state.value,
                    json.dumps([stage.value for stage in checkpoint.completed_stages]),
                    checkpoint.current_stage.value if checkpoint.current_stage else None,
                    checkpoint.restart_from.value if checkpoint.restart_from else None,
                    stage_data_payload,
                    checkpoint.total_frames,
                    checkpoint.processed_frames,
                    checkpoint.failed_frames,
                    failure.stage.value if failure else None,
                    failure.message if failure else None,
                    int(failure.retryable) if failure else None,
                    failure.code if failure else None,
                    checkpoint.revision,
                    checkpoint.updated_at.isoformat(),
                ),
            )
        finally:
            close_database(connection)

    def list_nonterminal(self) -> tuple[RunCheckpoint, ...]:
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT * FROM run_checkpoints WHERE state IN (?, ?)",
                (RunStatus.QUEUED.value, RunStatus.RUNNING.value),
            ).fetchall()
        finally:
            close_database(connection)
        return tuple(self._checkpoint_from_row(row) for row in rows)

    def get_active_stage_progress(self, run_id: str):
        connection = self._connect()
        try:
            row = connection.execute(
                """
                SELECT * FROM run_stage_progress WHERE run_id = ?
                ORDER BY CASE status WHEN 'running' THEN 0 WHEN 'failed' THEN 1 ELSE 2 END, updated_at DESC
                LIMIT 1
                """,
                (run_id,),
            ).fetchone()
        finally:
            close_database(connection)
        return None if row is None else self._progress_from_row(row)

    def upsert_stage_progress(
        self,
        *,
        run_id: str,
        stage: OrchestrationStage,
        status: str,
        completed_units: int,
        total_units: int | None,
        unit_type: str | None,
        current_frame_id: str | None,
        detail: dict[str, int | str | None] | None = None,
    ) -> None:
        if self._read_only:
            raise RuntimeError("checkpoint repository is read-only")
        if completed_units < 0 or (total_units is not None and (total_units < 0 or completed_units > total_units)):
            raise ValueError("invalid stage progress units")
        connection = self._connect()
        try:
            existing = connection.execute(
                "SELECT * FROM run_stage_progress WHERE run_id = ? AND stage = ?", (run_id, stage.value)
            ).fetchone()
            if existing is not None:
                if completed_units < int(existing["completed_units"]):
                    raise ValueError("stage progress cannot decrease without retry reset")
                if existing["status"] == "completed" and status != "completed":
                    raise ValueError("completed stage progress requires retry reset")
                existing_total = existing["total_units"]
                if existing_total is not None and total_units is not None and int(existing_total) != total_units:
                    raise ValueError("known stage progress total cannot change")
            connection.execute(
                """
                INSERT INTO run_stage_progress (
                    run_id, stage, status, completed_units, total_units, unit_type, current_frame_id, detail_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, stage) DO UPDATE SET
                    status = excluded.status, completed_units = excluded.completed_units,
                    total_units = COALESCE(run_stage_progress.total_units, excluded.total_units),
                    unit_type = COALESCE(run_stage_progress.unit_type, excluded.unit_type),
                    current_frame_id = excluded.current_frame_id, detail_json = excluded.detail_json,
                    updated_at = excluded.updated_at
                """,
                (
                    run_id, stage.value, status, completed_units, total_units, unit_type,
                    current_frame_id,
                    None if detail is None else json.dumps(detail, separators=(",", ":")),
                    datetime.now(UTC).isoformat(),
                ),
            )
        finally:
            close_database(connection)

    def reset_stage_progress_from(self, run_id: str, stage: OrchestrationStage) -> None:
        if self._read_only:
            raise RuntimeError("checkpoint repository is read-only")
        order = tuple(OrchestrationStage)
        values = tuple(item.value for item in order[order.index(stage):])
        placeholders = ", ".join("?" for _ in values)
        connection = self._connect()
        try:
            connection.execute(
                f"DELETE FROM run_stage_progress WHERE run_id = ? AND stage IN ({placeholders})",
                (run_id, *values),
            )
        finally:
            close_database(connection)

    @staticmethod
    def _progress_from_row(row: Any):
        from fleet_miner.application.ports import RunStageProgressSnapshot

        detail = {}
        try:
            parsed = json.loads(row["detail_json"]) if row["detail_json"] else {}
            detail = parsed if isinstance(parsed, dict) else {}
        except (TypeError, ValueError):
            pass
        return RunStageProgressSnapshot(
            stage=row["stage"],
            status=row["status"],
            completed_units=int(row["completed_units"]),
            total_units=None if row["total_units"] is None else int(row["total_units"]),
            unit_type=row["unit_type"],
            current_frame_id=row["current_frame_id"],
            updated_at=datetime.fromisoformat(row["updated_at"]),
            substage=detail.get("substage") if isinstance(detail.get("substage"), str) else None,
            current_frame_index=detail.get("current_frame_index") if isinstance(detail.get("current_frame_index"), int) else None,
            current_frame_total=detail.get("current_frame_total") if isinstance(detail.get("current_frame_total"), int) else None,
            substage_completed_units=detail.get("substage_completed_units") if isinstance(detail.get("substage_completed_units"), int) else None,
            substage_total_units=detail.get("substage_total_units") if isinstance(detail.get("substage_total_units"), int) else None,
            activity=detail.get("activity") if isinstance(detail.get("activity"), str) else None,
            current_frame_start_index=detail.get("current_frame_start_index") if isinstance(detail.get("current_frame_start_index"), int) else None,
            current_frame_end_index=detail.get("current_frame_end_index") if isinstance(detail.get("current_frame_end_index"), int) else None,
            batch_index=detail.get("batch_index") if isinstance(detail.get("batch_index"), int) else None,
            total_batches=detail.get("total_batches") if isinstance(detail.get("total_batches"), int) else None,
            activity_started_at=(
                datetime.fromisoformat(detail["activity_started_at"])
                if isinstance(detail.get("activity_started_at"), str) else None
            ),
        )

    @staticmethod
    def _checkpoint_from_row(row: Any) -> RunCheckpoint:
        command_payload = pickle.loads(row["command_payload"])
        if isinstance(command_payload, dict) and "command" in command_payload:
            command = command_payload["command"]
            encoder_identity = command_payload.get("encoder_identity")
            model_checkpoint_identity = command_payload.get("model_checkpoint_identity")
        else:
            command = command_payload
            encoder_identity = None
            model_checkpoint_identity = None
        stage_data = pickle.loads(row["stage_data_payload"])
        if not isinstance(command, CreateRunCommand):
            raise ValueError("persisted checkpoint command is invalid")
        if not isinstance(stage_data, dict):
            raise ValueError("persisted checkpoint stage data is invalid")
        failure = None
        if row["failure_stage"] is not None:
            failure = StageFailure(
                stage=OrchestrationStage(row["failure_stage"]),
                message=str(row["failure_message"]),
                retryable=bool(row["failure_retryable"]),
                code=str(row["failure_code"] or "PIPELINE_STAGE_FAILED"),
            )
        return RunCheckpoint(
            run_id=row["run_id"],
            command=command,
            state=RunStatus(row["state"]),
            completed_stages=tuple(
                OrchestrationStage(value) for value in json.loads(row["completed_stages_json"])
            ),
            current_stage=(
                OrchestrationStage(row["current_stage"])
                if row["current_stage"] is not None
                else None
            ),
            stage_data=stage_data,
            total_frames=int(row["total_frames"]),
            processed_frames=int(row["processed_frames"]),
            failed_frames=int(row["failed_frames"]),
            failure=failure,
            restart_from=(
                OrchestrationStage(row["restart_from"])
                if row["restart_from"] is not None
                else None
            ),
            revision=int(row["revision"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            encoder_identity=encoder_identity,
            model_checkpoint_identity=model_checkpoint_identity,
        )


def sqlite_payload(value: object) -> bytes:
    """Serialize application-owned checkpoint values without a JSON shape loss."""

    return pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
