"""Transport-neutral run lifecycle service."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, replace
from datetime import UTC, datetime
from typing import Protocol
from uuid import uuid4

from fleet_miner.application.model_verification import ModelVerificationResult
from fleet_miner.application.orchestrator import (
    OrchestrationStage,
    PipelineOrchestrator,
    RunCheckpoint,
    RunCheckpointRepository,
    StageFailure,
)
from fleet_miner.application.ports import (
    CreateRunCommand,
    JobReceipt,
    PipelineStage,
    RunStatusSnapshot,
)
from fleet_miner.application.preflight import normalize_novelty_without_reference
from fleet_miner.application.state_machine import retry, transition
from fleet_miner.domain.enums import RunStatus
from fleet_miner.domain.models import SelectionRun
from fleet_miner.scoring.memory_manifest import KnownMemoryProvider
from fleet_miner.storage.repositories import RunRepository, StorageConflictError


class RunMetadataPersistence(Protocol):
    """Persist reproducibility metadata using the existing run repositories."""

    def create_run(
        self,
        run_id: str,
        command: CreateRunCommand,
        verification: ModelVerificationResult | None = None,
        calibration=None,
    ) -> None: ...

    def update_run_status(
        self,
        run_id: str,
        status: str,
        *,
        started_at: str | None = None,
        completed_at: str | None = None,
    ) -> None: ...


class RunDispatcher(Protocol):
    """Application boundary for non-blocking queued-run execution."""

    def submit(self, run_id: str, from_stage: PipelineStage | None = None) -> None: ...

    def shutdown(self) -> None: ...


class RunDispatchError(RuntimeError):
    """Raised only after durable queue submission has been rolled back to FAILED."""


class ModelConfigIdentityResolver(Protocol):
    """Production boundary for canonical model identity during run creation."""

    def canonicalize_new(self, command: CreateRunCommand) -> CreateRunCommand: ...

    def canonicalize_existing(
        self,
        command: CreateRunCommand,
        locked_command: CreateRunCommand,
    ) -> CreateRunCommand: ...


class RepositoryRunMetadataPersistence:
    """Adapter over ``RunRepository``; it introduces no new storage schema."""

    def __init__(self, runs: RunRepository) -> None:
        self._runs = runs

    def create_run(
        self,
        run_id: str,
        command: CreateRunCommand,
        verification: ModelVerificationResult | None = None,
        calibration=None,
    ) -> None:
        config = asdict(command)
        payload = json.dumps(config, allow_nan=False, sort_keys=True, separators=(",", ":"))
        config_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        existing_config = self._runs.get_config_by_hash(config_hash)
        if existing_config is None:
            config_id = f"run-config-{config_hash[:20]}"
            self._runs.create_run_config(
                config_id,
                command.schema_version,
                config_hash,
                config,
            )
        else:
            config_id = existing_config["config_id"]
        existing_run = self._runs.get_run(run_id)
        if existing_run is None:
            self._runs.create_run(
                run_id,
                command.dataset_id,
                config_id,
                model_name=command.model.model_id,
                model_version=command.model.model_version,
                encoder_name=command.encoder.encoder_name,
                encoder_version=command.encoder.encoder_version,
                partition_id=command.partition_id,
            )
        elif (
            existing_run["dataset_id"] != command.dataset_id
            or existing_run["config_id"] != config_id
            or existing_run["partition_id"] != command.partition_id
        ):
            raise StorageConflictError(f"run '{run_id}' conflicts with persisted configuration")
        self._runs.ensure_perception_config(
            run_id,
            perception_task=command.model.perception_task.value,
            model_id=command.model.model_id,
            model_family=command.model.model_family,
            model_version=command.model.model_version,
            checkpoint_ref=(
                command.model.checkpoint_ref
                if verification is None or verification.resolved_checkpoint_ref is None
                else verification.resolved_checkpoint_ref
            ),
            config_hash=command.model.config_hash,
            config_version=command.schema_version,
            architecture=None if verification is None else verification.architecture,
            variant=None if verification is None else verification.variant,
            checkpoint_kind=None if verification is None else verification.checkpoint_kind,
            verification_version=None if verification is None else verification.verification_version,
            verification_fingerprint=None if verification is None else verification.verification_fingerprint,
            declared_capabilities=None if verification is None else verification.declared_capabilities,
            verified_capabilities=None if verification is None else verification.verified_capabilities,
            uncertainty_method=None if verification is None else verification.uncertainty_method,
            calibration_required=None if verification is None else verification.calibration_required,
            calibration_status=None if calibration is None else calibration.status,
            calibration_identity=(
                None if calibration is None or calibration.identity is None else calibration.identity._payload()
            ),
            calibration_artifact_id=None if calibration is None else calibration.artifact_id,
        )

    def update_run_status(
        self,
        run_id: str,
        status: str,
        *,
        started_at: str | None = None,
        completed_at: str | None = None,
    ) -> None:
        self._runs.update_run_status(
            run_id,
            status,
            started_at=started_at,
            completed_at=completed_at,
        )

    def reset_calibration_for_retry(self, run_id: str) -> None:
        self._runs.reset_calibration_for_retry(run_id)


class RunService:
    """Creates, queues and retries runs without owning a worker or algorithms."""

    def __init__(
        self,
        repository: RunCheckpointRepository,
        orchestrator: PipelineOrchestrator,
        metadata_persistence: RunMetadataPersistence | None = None,
        dispatcher: RunDispatcher | None = None,
        encoder_identity_resolver: Callable[[CreateRunCommand], Mapping[str, str] | None] | None = None,
        preflight_validator: Callable[[CreateRunCommand], None] | None = None,
        model_checkpoint_identity_resolver: Callable[[CreateRunCommand], Mapping[str, str] | None] | None = None,
        model_config_identity_resolver: ModelConfigIdentityResolver | None = None,
        model_verification_service=None,
        calibration_lifecycle_service=None,
    ) -> None:
        self._repository = repository
        self._orchestrator = orchestrator
        self._metadata_persistence = metadata_persistence
        self._dispatcher = dispatcher
        self._encoder_identity_resolver = encoder_identity_resolver
        self._preflight_validator = preflight_validator
        self._model_checkpoint_identity_resolver = model_checkpoint_identity_resolver
        self._model_config_identity_resolver = model_config_identity_resolver
        self._model_verification_service = model_verification_service
        self._calibration_lifecycle_service = calibration_lifecycle_service
        self._receipts: dict[tuple[str, str], JobReceipt] = {}

    def create_run(
        self,
        command: CreateRunCommand,
        actor_id: str,
        *,
        run_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> SelectionRun:
        command = normalize_novelty_without_reference(command)
        if run_id is not None and idempotency_key is not None:
            raise ValueError("provide either run_id or idempotency_key, not both")
        identifier = run_id or self._idempotency_run_id(actor_id, idempotency_key) or str(uuid4())
        encoder_identity = None
        model_checkpoint_identity = None
        verification = None
        calibration = None
        try:
            checkpoint = self._repository.get(identifier)
        except KeyError:
            if self._model_config_identity_resolver is not None:
                command = self._model_config_identity_resolver.canonicalize_new(command)
            if self._encoder_identity_resolver is not None:
                encoder_identity = self._encoder_identity_resolver(command)
            if command.reference_set_ref and not command.reference_set_hash:
                manifest = KnownMemoryProvider().resolve(command.reference_set_ref)
                command = replace(command, reference_set_hash=manifest.manifest_hash)
            if self._preflight_validator is not None:
                self._preflight_validator(command)
            if self._model_verification_service is not None:
                verification = self._model_verification_service.require_verified_model_config(command.model)
                if verification.resolved_checkpoint_ref:
                    command = replace(
                        command,
                        model=replace(command.model, checkpoint_ref=verification.resolved_checkpoint_ref),
                    )
            if self._calibration_lifecycle_service is not None:
                if verification is None:
                    raise ValueError("model verification is required for calibration lifecycle")
                calibration = self._calibration_lifecycle_service.inspect(command, verification)
                if calibration.status == "blocked":
                    raise ValueError(f"CALIBRATION_BLOCKED: {calibration.blocker_reason}")
            if self._model_checkpoint_identity_resolver is not None:
                model_checkpoint_identity = self._model_checkpoint_identity_resolver(command)
            if self._metadata_persistence is not None:
                self._metadata_persistence.create_run(identifier, command, verification, calibration)
            checkpoint = RunCheckpoint(
                run_id=identifier,
                command=command,
                encoder_identity=encoder_identity,
                model_checkpoint_identity=model_checkpoint_identity,
            )
            self._repository.save(checkpoint)
        else:
            if self._model_config_identity_resolver is not None:
                command = self._model_config_identity_resolver.canonicalize_existing(
                    command,
                    checkpoint.command,
                )
            # Existing idempotent requests are compared with the originally
            # locked manifest identity; do not require the mutable external
            # reference to be readable again just to retrieve the run.
            if (
                command.reference_set_ref == checkpoint.command.reference_set_ref
                and not command.reference_set_hash
            ):
                command = replace(command, reference_set_hash=checkpoint.command.reference_set_hash)
            if checkpoint.command != command:
                raise ValueError(
                    f"run_id '{identifier}' already exists with a different configuration"
                )
            if encoder_identity is not None and encoder_identity != checkpoint.encoder_identity:
                raise ValueError("encoder checkpoint identity changed after run creation")
        return SelectionRun(
            run_id=identifier,
            strategy=command.selection.strategy,
            status=checkpoint.state,
            seed=command.selection.seed,
            created_at=checkpoint.updated_at,
        )

    @staticmethod
    def _idempotency_run_id(actor_id: str, idempotency_key: str | None) -> str | None:
        if idempotency_key is None:
            return None
        key = idempotency_key.strip()
        if not key:
            raise ValueError("idempotency_key must not be blank")
        digest = hashlib.sha256(f"{actor_id}:{key}".encode()).hexdigest()
        return f"idempotent-{digest[:32]}"

    def start_run(self, run_id: str, actor_id: str, idempotency_key: str) -> JobReceipt:
        del actor_id
        receipt, queued = self._queue(run_id, idempotency_key, require_failed=False, stage="INGESTION")
        if queued:
            self._submit_or_fail(receipt, None)
        return receipt

    def retry_run(
        self,
        run_id: str,
        actor_id: str,
        idempotency_key: str,
        from_stage: PipelineStage | None = None,
        invalidate_stale_cache: bool = True,
    ) -> JobReceipt:
        del actor_id
        if not invalidate_stale_cache:
            raise ValueError("Retry requires downstream stage invalidation")
        checkpoint = self._repository.get(run_id)
        if checkpoint.failure is None:
            raise ValueError("retry requires a failed run with a failure stage")
        failure = checkpoint.failure
        if not failure.retryable:
            raise ValueError("retry is unavailable for this non-retryable failure")
        failed_stage = failure.stage
        if from_stage is not None and self._orchestrator.coerce_stage(from_stage) is not failed_stage:
            raise ValueError("retry from_stage must equal the recorded failure stage")
        effective_stage = failed_stage
        receipt, queued = self._queue(
            run_id,
            idempotency_key,
            require_failed=True,
            stage=effective_stage.value,
        )
        checkpoint = self._repository.get(run_id)
        self._repository.save(replace(checkpoint, restart_from=effective_stage))
        if failure.code == "CALIBRATION_BUILD_FAILED":
            reset_calibration = getattr(self._metadata_persistence, "reset_calibration_for_retry", None)
            if reset_calibration is not None:
                reset_calibration(run_id)
        if queued:
            self._submit_or_fail(receipt, effective_stage.value)
        return receipt

    def execute_run(self, run_id: str, *, from_stage: PipelineStage | None = None) -> RunStatusSnapshot:
        checkpoint_for_model = self._repository.get(run_id)
        restart_for_model = from_stage or checkpoint_for_model.restart_from
        order_for_model = tuple(OrchestrationStage)
        start_for_model = order_for_model.index(self._orchestrator.coerce_stage(restart_for_model)) if restart_for_model is not None else 0
        remaining_for_model = tuple(stage for stage in order_for_model[start_for_model:] if stage not in checkpoint_for_model.completed_stages or restart_for_model is not None)
        model_stage = OrchestrationStage.PERCEPTION if OrchestrationStage.PERCEPTION in remaining_for_model else (OrchestrationStage.SCORING if OrchestrationStage.SCORING in remaining_for_model else None)
        if model_stage is not None and self._model_checkpoint_identity_resolver is not None:
            try:
                expected_model = checkpoint_for_model.model_checkpoint_identity
                if expected_model is None:
                    raise ValueError("MODEL_CHECKPOINT_LOCK_MISSING: legacy checkpoint cannot execute model-dependent stages")
                actual_model = self._model_checkpoint_identity_resolver(checkpoint_for_model.command)
                if actual_model != expected_model:
                    raise ValueError("model checkpoint identity changed after run creation")
            except Exception as error:
                failed = replace(checkpoint_for_model, state=RunStatus.FAILED, current_stage=model_stage, failure=StageFailure(model_stage, str(error)))
                self._repository.save(failed)
                self._update_legacy_status(run_id, RunStatus.FAILED)
                return failed.status_snapshot()
        if self._encoder_identity_resolver is not None:
            checkpoint = self._repository.get(run_id)
            expected = checkpoint.encoder_identity
            restart = from_stage or checkpoint.restart_from
            stage_order = tuple(OrchestrationStage)
            start_index = stage_order.index(self._orchestrator.coerce_stage(restart)) if restart is not None else 0
            remaining = tuple(
                stage for stage in stage_order[start_index:]
                if stage not in checkpoint.completed_stages or restart is not None
            )
            if OrchestrationStage.EMBEDDING not in remaining:
                return self._execute_without_encoder_check(run_id, from_stage)
            try:
                actual = self._encoder_identity_resolver(checkpoint.command)
                if actual != expected:
                    raise ValueError("encoder checkpoint identity changed after run creation")
            except Exception as error:
                failed = replace(
                    checkpoint,
                    state=RunStatus.FAILED,
                    current_stage=OrchestrationStage.EMBEDDING,
                    failure=StageFailure(OrchestrationStage.EMBEDDING, str(error)),
                )
                self._repository.save(failed)
                self._update_legacy_status(run_id, RunStatus.FAILED)
                return failed.status_snapshot()
        self._update_legacy_status(run_id, RunStatus.RUNNING)
        try:
            snapshot = self._orchestrator.execute(run_id, from_stage=from_stage).status_snapshot()
        except Exception:
            self._update_legacy_status(run_id, RunStatus.FAILED)
            raise
        if snapshot.state is RunStatus.COMPLETED:
            self._update_legacy_status(
                run_id,
                RunStatus.COMPLETED,
                completed_at=datetime.now(UTC).isoformat(),
            )
        return snapshot

    def _execute_without_encoder_check(self, run_id: str, from_stage: PipelineStage | None) -> RunStatusSnapshot:
        self._update_legacy_status(run_id, RunStatus.RUNNING)
        try:
            snapshot = self._orchestrator.execute(run_id, from_stage=from_stage).status_snapshot()
        except Exception:
            self._update_legacy_status(run_id, RunStatus.FAILED)
            raise
        if snapshot.state is RunStatus.COMPLETED:
            self._update_legacy_status(run_id, RunStatus.COMPLETED, completed_at=datetime.now(UTC).isoformat())
        return snapshot

    def get_run(self, run_id: str, actor_id: str) -> SelectionRun:
        del actor_id
        checkpoint = self._repository.get(run_id)
        return SelectionRun(
            run_id=run_id,
            strategy=checkpoint.command.selection.strategy,
            status=checkpoint.state,
            seed=checkpoint.command.selection.seed,
            created_at=checkpoint.updated_at,
        )

    def get_run_command(self, run_id: str, actor_id: str) -> CreateRunCommand:
        """Expose the canonical run configuration to a transport summary."""

        del actor_id
        return self._repository.get(run_id).command

    def get_run_status(self, run_id: str, actor_id: str) -> RunStatusSnapshot:
        del actor_id
        checkpoint = self._repository.get(run_id)
        reader = getattr(self._repository, "get_active_stage_progress", None)
        return checkpoint.status_snapshot(None if reader is None else reader(run_id))

    def reconcile_orphaned_runs(self) -> int:
        """Fail closed after restart; this dispatcher cannot honestly resume work."""

        lister = getattr(self._repository, "list_nonterminal", None)
        if lister is None:
            return 0
        reconciled = 0
        for checkpoint in lister():
            stage = checkpoint.current_stage or OrchestrationStage.INGESTION
            failed = replace(
                checkpoint,
                state=transition(checkpoint.state, RunStatus.FAILED),
                current_stage=stage,
                failure=StageFailure(
                    stage,
                    "execution was interrupted by application restart",
                    retryable=True,
                    code="ORPHANED_EXECUTION_AFTER_RESTART",
                ),
            )
            self._repository.save(failed)
            self._update_legacy_status(checkpoint.run_id, RunStatus.FAILED)
            reconciled += 1
        return reconciled

    def _queue(
        self,
        run_id: str,
        idempotency_key: str,
        *,
        require_failed: bool,
        stage: PipelineStage,
    ) -> tuple[JobReceipt, bool]:
        key = (run_id, idempotency_key)
        if key in self._receipts:
            return self._receipts[key], False
        checkpoint = self._repository.get(run_id)
        if require_failed:
            next_state = retry(checkpoint.state)
        else:
            next_state = transition(checkpoint.state, RunStatus.QUEUED)
        checkpoint = replace(checkpoint, state=next_state, failure=None)
        self._repository.save(checkpoint)
        self._update_legacy_status(run_id, RunStatus.QUEUED)
        receipt = JobReceipt(
            job_id=str(uuid4()),
            run_id=run_id,
            state="PENDING",
            stage=stage,
            created_at=datetime.now(UTC),
            idempotency_key=idempotency_key,
        )
        return receipt, True

    def _submit_or_fail(self, receipt: JobReceipt, from_stage: PipelineStage | None) -> None:
        try:
            if self._dispatcher is not None:
                self._dispatcher.submit(receipt.run_id, from_stage=from_stage)
        except Exception as error:
            checkpoint = self._repository.get(receipt.run_id)
            failed = replace(
                checkpoint,
                state=transition(checkpoint.state, RunStatus.FAILED),
                current_stage=self._orchestrator.coerce_stage(from_stage or receipt.stage),
                failure=StageFailure(
                    self._orchestrator.coerce_stage(from_stage or receipt.stage),
                    str(error).replace("\n", " ")[:500],
                    retryable=True,
                    code="DISPATCH_SUBMISSION_FAILED",
                ),
            )
            self._repository.save(failed)
            self._update_legacy_status(receipt.run_id, RunStatus.FAILED)
            raise RunDispatchError("run dispatch submission failed") from error
        self._receipts[(receipt.run_id, receipt.idempotency_key or "")] = receipt

    def _update_legacy_status(
        self,
        run_id: str,
        status: RunStatus,
        *,
        started_at: str | None = None,
        completed_at: str | None = None,
    ) -> None:
        updater = getattr(self._metadata_persistence, "update_run_status", None)
        if updater is not None:
            updater(
                run_id,
                status.value.upper(),
                started_at=started_at or (
                    datetime.now(UTC).isoformat() if status is RunStatus.RUNNING else None
                ),
                completed_at=completed_at,
            )
