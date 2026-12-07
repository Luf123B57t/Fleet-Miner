"""Dependency-injected orchestration of the Fleet Miner processing pipeline.

The orchestrator deliberately has no detector, encoder, scoring, selection, or
storage implementation.  Those concerns are supplied by the stage port; this
module records durable stage boundaries and run-level processing state only.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Protocol

from fleet_miner.application.ports import (
    CreateRunCommand,
    ModelConfigCommand,
    PipelineStage,
    RunFailureSnapshot,
    RunProgressSnapshot,
    RunStageProgressSnapshot,
    RunStageSnapshot,
    RunStatusSnapshot,
)
from fleet_miner.application.state_machine import transition
from fleet_miner.domain.enums import RunStatus
from fleet_miner.domain.models import CanonicalAIOutput
from fleet_miner.inference.perception import PerceptionAdapter, PerceptionAdapterRegistry
from fleet_miner.storage.repositories import AIOutputRepository


class OrchestrationStage(StrEnum):
    """Durable run checkpoints expressed using application stage names."""

    INGESTION = "INGESTION"
    QUALITY = "QUALITY"
    PERCEPTION = "PERCEPTION"
    EMBEDDING = "EMBEDDING"
    SCORING = "SCORING"
    SELECTION = "SELECTION"
    PERSISTENCE = "PERSISTENCE"


class PipelineExecutionError(RuntimeError):
    """Raised after a pipeline exception has been durably recorded."""


class ModelRiskUnavailableError(PipelineExecutionError):
    """A model-risk result that cannot satisfy a required U component."""

    def __init__(self, failure_code: str, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.failure_code = failure_code
        self.retryable = retryable


def _bounded_message(error: Exception, limit: int = 500) -> str:
    """Keep persisted failures readable and bounded without storing tracebacks."""

    return str(error).replace("\n", " ")[:limit]


def _failure_code(error: Exception) -> str:
    from fleet_miner.inference.embedding import OpenCLIPRuntimeUnavailableError

    if isinstance(error, OpenCLIPRuntimeUnavailableError | ModelRiskUnavailableError):
        return error.failure_code
    return "CALIBRATION_BUILD_FAILED" if str(error).startswith("CALIBRATION_BUILD_FAILED:") else "PIPELINE_STAGE_FAILED"


def _failure_retryable(error: Exception) -> bool:
    return error.retryable if isinstance(error, ModelRiskUnavailableError) else True


@dataclass(frozen=True, slots=True)
class StageFailure:
    stage: OrchestrationStage
    message: str
    retryable: bool = True
    code: str = "PIPELINE_STAGE_FAILED"


@dataclass(frozen=True, slots=True)
class RunCheckpoint:
    """Application-level run state; repository implementations choose durability."""

    run_id: str
    command: CreateRunCommand
    state: RunStatus = RunStatus.CREATED
    completed_stages: tuple[OrchestrationStage, ...] = ()
    current_stage: OrchestrationStage | None = None
    stage_data: Mapping[OrchestrationStage, object] = field(default_factory=dict)
    processed_frames: int = 0
    total_frames: int = 0
    failed_frames: int = 0
    failure: StageFailure | None = None
    restart_from: OrchestrationStage | None = None
    revision: int = 0
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    encoder_identity: Mapping[str, str] | None = None
    model_checkpoint_identity: Mapping[str, str] | None = None

    def status_snapshot(self, stage_progress: RunStageProgressSnapshot | None = None) -> RunStatusSnapshot:
        canonical_completed = tuple(
            stage for stage in OrchestrationStage if stage in self.completed_stages
        )
        stage = (
            self.current_stage
            or (canonical_completed[-1] if canonical_completed else OrchestrationStage.INGESTION)
        ).value
        total = self.total_frames
        percent = 0.0 if total == 0 else min(100.0, (self.processed_frames / total) * 100)
        failed_stage = self.failure.stage if self.failure else None
        stages = tuple(
            RunStageSnapshot(
                code=stage.value,  # type: ignore[arg-type]
                status=(
                    "completed"
                    if stage in canonical_completed
                    else "failed"
                    if failed_stage == stage and self.state == RunStatus.FAILED
                    else "running"
                    if self.state == RunStatus.RUNNING and self.current_stage == stage
                    else "waiting"
                ),
            )
            for stage in OrchestrationStage
        )
        return RunStatusSnapshot(
            run_id=self.run_id,
            state=self.state,
            progress=RunProgressSnapshot(
                stage=stage,  # type: ignore[arg-type]
                processed_frames=self.processed_frames,
                total_frames=total,
                failed_frames=self.failed_frames,
                percent=percent,
            ),
            revision=self.revision,
            updated_at=self.updated_at,
            last_error=self.failure.message if self.failure else None,
            failed_stage=(failed_stage.value if failed_stage else None),  # type: ignore[arg-type]
            retryable=self.failure.retryable if self.failure else None,
            completed_stages=tuple(stage.value for stage in canonical_completed),  # type: ignore[arg-type]
            stages=stages,
            stage_progress=stage_progress,
            overall_percent=100.0 if self.state is RunStatus.COMPLETED else None,
            failure=(
                RunFailureSnapshot(
                    code=self.failure.code,
                    message=self.failure.message,
                    stage=self.failure.stage.value,  # type: ignore[arg-type]
                    retryable=self.failure.retryable,
                )
                if self.failure
                else None
            ),
        )


class RunCheckpointRepository(Protocol):
    """State repository, intentionally separate from the existing output store."""

    def get(self, run_id: str) -> RunCheckpoint: ...

    def save(self, checkpoint: RunCheckpoint) -> None: ...


@dataclass(frozen=True, slots=True)
class PipelineContext:
    run_id: str
    command: CreateRunCommand
    perception: PerceptionAdapter | None
    completed: Mapping[OrchestrationStage, object]
    progress: StageProgressReporter | None = None


class StageProgressReporter:
    """Stage-local durable progress writer; absent for legacy test repositories."""

    def __init__(self, repository: RunCheckpointRepository, run_id: str, stage: OrchestrationStage) -> None:
        self._repository = repository
        self._run_id = run_id
        self._stage = stage
        self._completed = 0
        self._total: int | None = None
        self._unit_type: str | None = None
        self._started = False
        self._detail: dict[str, int | str | None] | None = None

    @property
    def started(self) -> bool:
        return self._started

    def start(self, *, total_units: int | None, unit_type: str) -> None:
        self._total = total_units
        self._unit_type = unit_type
        self._started = True
        self._detail = None
        self._write("running", current_frame_id=None)

    def set_substage(
        self,
        substage: str,
        *,
        current_frame_id: str | None = None,
        current_frame_index: int | None = None,
        current_frame_total: int | None = None,
        substage_completed_units: int | None = None,
        substage_total_units: int | None = None,
    ) -> None:
        activity = substage
        activity_started_at = self._activity_started_at(substage, activity)
        self._detail = {
            "substage": substage,
            "current_frame_index": current_frame_index,
            "current_frame_total": current_frame_total,
            "substage_completed_units": substage_completed_units,
            "substage_total_units": substage_total_units,
            "activity": activity,
            "activity_started_at": activity_started_at,
        }
        self._write("running", current_frame_id=current_frame_id)

    def begin_frame(
        self,
        *,
        index: int,
        total: int,
        frame_id: str,
        substage: str,
        activity: str | None = None,
    ) -> None:
        if not 1 <= index <= total:
            raise ValueError("active frame index must be within its total")
        activity_started_at = self._activity_started_at(substage, activity or substage)
        self._detail = {
            "substage": substage,
            "current_frame_index": index,
            "current_frame_total": total,
            "current_frame_start_index": index,
            "current_frame_end_index": index,
            "batch_index": None,
            "total_batches": None,
            "substage_completed_units": None,
            "substage_total_units": None,
            "activity": activity or substage,
            "activity_started_at": activity_started_at,
        }
        self._write("running", current_frame_id=frame_id)

    def begin_frame_batch(
        self,
        *,
        start_index: int,
        end_index: int,
        total: int,
        batch_index: int,
        total_batches: int,
        substage: str,
        activity: str | None = None,
    ) -> None:
        if not (1 <= start_index <= end_index <= total and 1 <= batch_index <= total_batches):
            raise ValueError("active batch range must be within its total")
        activity_started_at = self._activity_started_at(substage, activity or substage)
        self._detail = {
            "substage": substage,
            "current_frame_index": None,
            "current_frame_total": total,
            "current_frame_start_index": start_index,
            "current_frame_end_index": end_index,
            "batch_index": batch_index,
            "total_batches": total_batches,
            "substage_completed_units": None,
            "substage_total_units": None,
            "activity": activity or substage,
            "activity_started_at": activity_started_at,
        }
        self._write("running", current_frame_id=None)

    def update_substage_progress(
        self,
        completed_units: int,
        total_units: int,
        *,
        current_frame_id: str | None = None,
    ) -> None:
        if self._detail is None:
            return
        self._detail["substage_completed_units"] = completed_units
        self._detail["substage_total_units"] = total_units
        self._write("running", current_frame_id=current_frame_id)

    def advance(self, completed_units: int, *, current_frame_id: str | None = None) -> None:
        self._completed = completed_units
        self._write("running", current_frame_id=current_frame_id)

    def complete(self, *, total_units: int | None = None, unit_type: str | None = None) -> None:
        if total_units is not None:
            self._total = total_units
        if unit_type is not None:
            self._unit_type = unit_type
        if self._total is not None:
            self._completed = self._total
        self._started = True
        self._detail = None
        self._write("completed", current_frame_id=None)

    def fail(self) -> None:
        if self._started:
            self._write("failed", current_frame_id=None)

    def _activity_started_at(self, substage: str, activity: str) -> str:
        previous = self._detail.get("activity_started_at") if self._detail is not None else None
        if self._detail is not None and (
            self._detail.get("substage"), self._detail.get("activity")
        ) == (substage, activity) and isinstance(previous, str):
            return previous
        started = datetime.now(UTC)
        if isinstance(previous, str):
            try:
                previous_at = datetime.fromisoformat(previous)
                if started <= previous_at:
                    started = previous_at + timedelta(microseconds=1)
            except ValueError:
                pass
        return started.isoformat()

    def _write(self, status: str, *, current_frame_id: str | None) -> None:
        writer = getattr(self._repository, "upsert_stage_progress", None)
        if writer is not None:
            writer(
                run_id=self._run_id,
                stage=self._stage,
                status=status,
                completed_units=self._completed,
                total_units=self._total,
                unit_type=self._unit_type,
                current_frame_id=current_frame_id,
                detail=self._detail,
            )


class PipelineStages(Protocol):
    """Production stage services composed by the orchestrator."""

    def index(self, context: PipelineContext) -> object: ...
    def quality(self, context: PipelineContext) -> object: ...
    def perception(self, context: PipelineContext) -> object: ...
    def embedding(self, context: PipelineContext) -> object: ...
    def scoring(self, context: PipelineContext) -> object: ...
    def selection(self, context: PipelineContext) -> object: ...
    def persist(self, context: PipelineContext) -> object: ...


class StageExecutionObserver(Protocol):
    """Optional non-business instrumentation for real stage timings."""

    def on_stage_completed(self, run_id: str, stage: OrchestrationStage, elapsed_seconds: float) -> None: ...


class PerceptionProvider(Protocol):
    """Resolve a perception adapter from one immutable run configuration."""

    def resolve(self, model: ModelConfigCommand) -> PerceptionAdapter: ...


class CanonicalPersistenceStage:
    """Persist the canonical selection-stage records through the existing repository.

    Selection algorithms supply canonical records; this adapter only validates
    and writes them. ``AIOutputRepository`` provides the run-frame identity and
    idempotent canonical-output behavior, so retries cannot duplicate outputs.
    """

    def __init__(
        self,
        outputs: AIOutputRepository,
        artifact_service: object | None = None,
        partitions: object | None = None,
    ) -> None:
        self._outputs = outputs
        self._artifact_service = artifact_service
        self._partitions = partitions

    def persist(self, context: PipelineContext) -> dict[str, object]:
        source = context.completed.get(OrchestrationStage.SELECTION)
        records = self._records(source)
        validated: list[CanonicalAIOutput] = []
        canonical_schema_version: str | None = None
        if context.progress is not None:
            context.progress.start(total_units=len(records), unit_type="selected_outputs_written")
        for index, record in enumerate(records, start=1):
            if context.progress is not None:
                context.progress.begin_frame(
                    index=index, total=len(records), frame_id=getattr(getattr(record, "frame", None), "frame_id", ""),
                    substage="persistence_validate", activity="persistence_validate",
                )
            try:
                canonical = CanonicalAIOutput.model_validate(record)
            except Exception as error:
                raise PipelineExecutionError(
                    f"selection record {index - 1} is not a CanonicalAIOutput: {error}"
                ) from error
            if canonical.provenance.run_id != context.run_id:
                raise PipelineExecutionError("canonical output run_id does not match persistence context")
            if canonical.frame.dataset_id != context.command.dataset_id:
                raise PipelineExecutionError("canonical output dataset_id does not match run command")
            provenance = canonical.provenance
            model = context.command.model
            if provenance.config_version != context.command.schema_version:
                raise PipelineExecutionError("canonical output config_version does not match run command schema_version")
            expected_model_id = provenance.model_id or provenance.model_name
            if expected_model_id != model.model_id:
                raise PipelineExecutionError("canonical output model_id does not match run command")
            for field_name, actual, expected in (
                ("model_family", provenance.model_family, model.model_family),
                ("model_version", provenance.model_version, model.model_version),
                ("checkpoint_ref", provenance.checkpoint_ref, model.checkpoint_ref),
                ("config_hash", provenance.config_hash, model.config_hash),
                ("encoder_name", provenance.encoder_name, context.command.encoder.encoder_name),
                ("encoder_version", provenance.encoder_version, context.command.encoder.encoder_version),
            ):
                if actual != expected:
                    raise PipelineExecutionError(f"canonical output {field_name} does not match run command")
            if canonical.perception_output.task_type is not model.perception_task:
                raise PipelineExecutionError("canonical output task does not match run command")
            if canonical_schema_version is None:
                canonical_schema_version = canonical.provenance.schema_version
            elif canonical.provenance.schema_version != canonical_schema_version:
                raise PipelineExecutionError("canonical output schema_version differs across records")
            validated.append(canonical)

        if context.command.partition_id:
            if self._partitions is None:
                raise PipelineExecutionError("DatasetPartition persistence is unavailable")
            partition = self._partitions.get(context.command.partition_id)
            if partition is None:
                raise PipelineExecutionError("DatasetPartition is unavailable for final selection")
            allowed = set(partition.unlabeled_frame_ids)
            if any(record.frame.frame_id not in allowed for record in validated):
                raise PipelineExecutionError("selected frame is outside DatasetPartition U")

        # Validate every record before the first durable write.  A malformed
        # later record must not leave a partially persisted batch behind.
        run_frame_ids: list[int] = []
        for completed_units, record in enumerate(validated, start=1):
            if context.progress is not None:
                context.progress.begin_frame(
                    index=completed_units, total=len(validated), frame_id=record.frame.frame_id,
                    substage="persistence_write", activity="persistence_write",
                )
            run_frame_ids.append(self._outputs.save_ai_output(record.model_dump(mode="json")))
            if context.progress is not None:
                context.progress.advance(completed_units, current_frame_id=record.frame.frame_id)
        if context.progress is not None:
            context.progress.complete()
        result: dict[str, object] = {
            "persisted_run_frame_ids": tuple(run_frame_ids),
            "persisted_output_count": len(validated),
            "selected_output_count": len(validated),
        }
        if self._artifact_service is not None:
            artifact = self._artifact_service.create_for_run(
                context.run_id,
                config_version=context.command.schema_version,
                schema_version=canonical_schema_version or context.command.schema_version,
            )
            result["artifact"] = artifact
        return result

    @staticmethod
    def _records(source: object) -> Sequence[CanonicalAIOutput | Mapping[str, object]]:
        if isinstance(source, Mapping):
            source = source.get("records")
        if not isinstance(source, Sequence) or isinstance(source, str | bytes):
            raise PipelineExecutionError(
                "selection stage must provide a sequence of canonical records or {'records': ...}"
            )
        return source


class PipelineOrchestrator:
    """Coordinates stage ports and checkpoints; all algorithmic work is injected."""

    _STAGES = tuple(OrchestrationStage)
    _METHODS = {
        OrchestrationStage.INGESTION: "index",
        OrchestrationStage.QUALITY: "quality",
        OrchestrationStage.PERCEPTION: "perception",
        OrchestrationStage.EMBEDDING: "embedding",
        OrchestrationStage.SCORING: "scoring",
        OrchestrationStage.SELECTION: "selection",
        OrchestrationStage.PERSISTENCE: "persist",
    }

    def __init__(
        self,
        repository: RunCheckpointRepository,
        perception_registry: PerceptionAdapterRegistry,
        stages: PipelineStages,
        perception_provider: PerceptionProvider | None = None,
        stage_observer: StageExecutionObserver | None = None,
    ) -> None:
        self._repository = repository
        self._perception_registry = perception_registry
        self._stages = stages
        self._perception_provider = perception_provider
        self._stage_observer = stage_observer

    def execute(
        self,
        run_id: str,
        *,
        from_stage: PipelineStage | str | None = None,
    ) -> RunCheckpoint:
        checkpoint = self._repository.get(run_id)
        if checkpoint.state is RunStatus.QUEUED:
            checkpoint = self._save(
                replace(
                    checkpoint,
                    state=transition(checkpoint.state, RunStatus.RUNNING),
                    failure=None,
                )
            )
        elif checkpoint.state is not RunStatus.RUNNING:
            raise PipelineExecutionError(f"run '{run_id}' must be queued before execution")

        restart = (
            self.coerce_stage(from_stage) if from_stage is not None else checkpoint.restart_from
        )
        if restart is not None:
            checkpoint = self._discard_from(checkpoint, restart)
        remaining = tuple(stage for stage in self._STAGES if stage not in checkpoint.completed_stages)
        model_dependency_stage = (
            OrchestrationStage.PERCEPTION if OrchestrationStage.PERCEPTION in remaining
            else OrchestrationStage.SCORING if OrchestrationStage.SCORING in remaining else None
        )
        try:
            perception = self._resolve_perception(checkpoint.command.model) if model_dependency_stage else None
        except Exception as exc:
            failed = replace(
                checkpoint,
                state=transition(RunStatus.RUNNING, RunStatus.FAILED),
                current_stage=model_dependency_stage,
                failure=StageFailure(model_dependency_stage, _bounded_message(exc)),
            )
            self._save(failed)
            raise PipelineExecutionError(f"{model_dependency_stage}: {exc}") from exc
        for stage in self._STAGES:
            if stage in checkpoint.completed_stages:
                continue
            checkpoint = self._save(replace(checkpoint, current_stage=stage))
            reporter = StageProgressReporter(self._repository, checkpoint.run_id, stage)
            context = PipelineContext(
                checkpoint.run_id,
                checkpoint.command,
                perception,
                checkpoint.stage_data,
                reporter,
            )
            try:
                started = time.perf_counter()
                output = getattr(self._stages, self._METHODS[stage])(context)
                if self._stage_observer is not None:
                    self._stage_observer.on_stage_completed(
                        checkpoint.run_id, stage, time.perf_counter() - started
                    )
                if not reporter.started:
                    reporter.complete(unit_type="operation")
            except Exception as exc:
                reporter.fail()
                failed = replace(
                    checkpoint,
                    state=transition(RunStatus.RUNNING, RunStatus.FAILED),
                    failure=StageFailure(
                        stage,
                        _bounded_message(exc),
                        retryable=_failure_retryable(exc),
                        code=_failure_code(exc),
                    ),
                )
                self._save(failed)
                raise PipelineExecutionError(f"{stage}: {exc}") from exc
            data = dict(checkpoint.stage_data)
            data[stage] = output
            completed = (*checkpoint.completed_stages, stage)
            total, processed = self._counts(
                output,
                checkpoint.total_frames,
                checkpoint.processed_frames,
                stage,
            )
            checkpoint = self._save(
                replace(
                    checkpoint,
                    stage_data=data,
                    completed_stages=completed,
                    total_frames=total,
                    processed_frames=processed,
                )
            )
        return self._save(
            replace(
                checkpoint,
                state=transition(RunStatus.RUNNING, RunStatus.COMPLETED),
                current_stage=None,
                restart_from=None,
            )
        )

    def _discard_from(self, checkpoint: RunCheckpoint, stage: OrchestrationStage) -> RunCheckpoint:
        index = self._STAGES.index(stage)
        retained = tuple(
            value for value in checkpoint.completed_stages if self._STAGES.index(value) < index
        )
        data = {key: value for key, value in checkpoint.stage_data.items() if key in retained}
        total = processed = 0
        for retained_stage in self._STAGES:
            if retained_stage not in retained:
                break
            total, processed = self._counts(data.get(retained_stage), total, processed, retained_stage)
        reset_progress = getattr(self._repository, "reset_stage_progress_from", None)
        if reset_progress is not None:
            reset_progress(checkpoint.run_id, stage)
        return self._save(
            replace(
                checkpoint,
                completed_stages=retained,
                stage_data=data,
                total_frames=total,
                processed_frames=processed,
                current_stage=stage,
                restart_from=None,
            )
        )

    @staticmethod
    def _counts(
        output: object,
        total: int,
        processed: int,
        stage: OrchestrationStage,
    ) -> tuple[int, int]:
        if stage is OrchestrationStage.PERSISTENCE and total:
            return total, total
        if isinstance(output, Mapping):
            next_total = output.get("total_frames", total)
            next_processed = output.get("processed_frames", processed)
            if (
                isinstance(next_total, int)
                and next_total >= 0
                and isinstance(next_processed, int)
                and next_processed >= 0
            ):
                return next_total, next_processed
        if stage is OrchestrationStage.INGESTION and isinstance(output, tuple | list):
            return len(output), processed
        return total, processed

    @staticmethod
    def coerce_stage(value: PipelineStage | str) -> OrchestrationStage:
        try:
            return OrchestrationStage(value)
        except ValueError as exc:
            raise ValueError(f"'{value}' is not a durable processing stage") from exc

    def _resolve_perception(self, model: ModelConfigCommand) -> PerceptionAdapter:
        if self._perception_provider is not None:
            return self._perception_provider.resolve(model)
        return self._perception_registry.resolve(model.perception_task, model.model_id)

    def _save(self, checkpoint: RunCheckpoint) -> RunCheckpoint:
        saved = replace(checkpoint, revision=checkpoint.revision + 1, updated_at=datetime.now(UTC))
        self._repository.save(saved)
        return saved
