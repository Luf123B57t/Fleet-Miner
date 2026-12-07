"""Framework-neutral Review read/write orchestration."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from fleet_miner.application.ports import (
    ReviewArtifactSnapshot,
    ReviewCandidateDetailSnapshot,
    ReviewCandidateSnapshot,
    ReviewBatchRefinementSnapshot,
    ReviewDecisionCommand,
    ReviewDecisionSnapshot,
    ReviewRareCaseEvidenceSnapshot,
    ReviewSelectionEvidenceSnapshot,
    ReviewSummarySnapshot,
)
from fleet_miner.storage.repositories import (
    AIOutputRepository,
    DatasetRepository,
    ReviewRepository,
    RunRepository,
    StorageNotFoundError,
    StorageValidationError,
)


class ReviewDataError(RuntimeError):
    """Raised when persisted Review data cannot be reconstructed safely."""


class ReviewUnavailableError(ReviewDataError):
    """Raised when a run has not reached the canonical completed review state."""


def canonical_review_request_hash(
    *,
    run_id: str,
    dataset_id: str,
    frame_id: str,
    decision: str,
    reject_reason: str | None,
    note: str | None,
    expected_version: int,
) -> str:
    payload = {
        "run_id": run_id,
        "dataset_id": dataset_id,
        "frame_id": frame_id,
        "decision": decision,
        "reject_reason": reject_reason,
        "note": note,
        "expected_version": expected_version,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ReviewService:
    """Expose persisted selection truth without rerunning AI logic."""

    def __init__(
        self,
        runs: RunRepository,
        outputs: AIOutputRepository,
        datasets: DatasetRepository,
        reviews: ReviewRepository,
        artifacts: Any,
    ) -> None:
        self._runs = runs
        self._outputs = outputs
        self._datasets = datasets
        self._reviews = reviews
        self._artifacts = artifacts

    def get_summary(self, run_id: str) -> ReviewSummarySnapshot:
        run = self._runs.get_review_run(run_id)
        if run is None:
            raise StorageNotFoundError(f"run '{run_id}' does not exist")
        requested_top_k = run["requested_top_k"]
        total = self._outputs.count_selected_candidates(run_id)
        rows = self._outputs.list_selected_candidate_rows(run_id)
        decisions = self._reviews.latest_decisions(tuple(int(row["run_frame_id"]) for row in rows))
        approved = sum(row["decision"] == "APPROVE" for row in decisions.values())
        rejected = sum(row["decision"] == "REJECT" for row in decisions.values())
        reviewed = approved + rejected
        locked = any(self._reviews.is_locked_candidate(int(row["run_frame_id"])) for row in rows)
        ready = self._is_completed(run) and total > 0 and len(rows) == total
        return ReviewSummarySnapshot(
            run_id=run_id,
            ready=ready,
            requested_top_k=(int(requested_top_k) if isinstance(requested_top_k, int | float) else None),
            candidate_count=total,
            reviewed_count=reviewed,
            approved_count=approved,
            rejected_count=rejected,
            pending_count=total - reviewed,
            editable=ready and not locked,
            locked=locked,
        )

    def list_candidates(self, run_id: str, *, offset: int, limit: int, decision: str | None = None) -> tuple[int, tuple[ReviewCandidateSnapshot, ...]]:
        run = self._require_completed_run(run_id)
        total = self._outputs.count_selected_candidates(run_id, decision=decision)
        rows = self._outputs.list_selected_candidate_rows(run_id, offset=offset, limit=limit, decision=decision)
        decisions = self._reviews.latest_decisions(tuple(int(row["run_frame_id"]) for row in rows))
        candidates = tuple(self._candidate_snapshot(run, run_id, row, decisions.get(int(row["run_frame_id"]))) for row in rows)
        return total, candidates

    def get_candidate_detail(self, run_id: str, dataset_id: str, frame_id: str) -> ReviewCandidateDetailSnapshot:
        run = self._require_completed_run(run_id)
        row = self._outputs.get_selected_candidate(run_id, dataset_id, frame_id)
        if row is None:
            raise StorageNotFoundError(f"selected candidate '{frame_id}' does not exist")
        record = self._outputs.get_ai_output(run_id, dataset_id, frame_id)
        if record is None:
            raise ReviewDataError("selected candidate output is unavailable")
        decision_row = self._reviews.get_latest_decision(int(row["run_frame_id"]))
        candidate = self._candidate_snapshot(run, run_id, row, decision_row, record)
        artifacts = self._artifacts.describe(
            run_id=run_id,
            dataset_id=dataset_id,
            frame_id=frame_id,
            record=record,
            dataset_root_uri=self._dataset_root(dataset_id),
        )
        frame = record.get("frame")
        if not isinstance(frame, Mapping):
            raise ReviewDataError("canonical frame payload is unavailable")
        prediction = record.get("perception_output")
        if not isinstance(prediction, Mapping):
            raise ReviewDataError("canonical perception output is unavailable")
        model_id = self._model_id(run)
        return ReviewCandidateDetailSnapshot(
            candidate=candidate,
            metadata={key: value for key, value in frame.items() if key != "image_uri"},
            task=str(prediction.get("task_type", "")),
            prediction=self._redact_artifact_refs(prediction, artifacts),
            scores=self._scores(record),
            decision=self._decision_snapshot(decision_row),
            artifacts=artifacts,
            provenance=self._provenance(run, record, row),
            segmentation_legend=self._artifacts.segmentation_legend(
                record=record,
                model_id=model_id,
            ),
        )

    def save_decision(
        self,
        *,
        run_id: str,
        dataset_id: str,
        frame_id: str,
        actor_id: str,
        idempotency_key: str,
        command: ReviewDecisionCommand,
    ) -> ReviewDecisionSnapshot:
        self._require_completed_run(run_id)
        row = self._outputs.get_selected_candidate(run_id, dataset_id, frame_id)
        if row is None:
            raise StorageNotFoundError(f"selected candidate '{frame_id}' does not exist")
        reject_reason = command.reject_reason.strip() if command.reject_reason is not None else None
        if reject_reason == "":
            reject_reason = None
        if reject_reason is not None and len(reject_reason) > 1000:
            raise StorageValidationError("reject_reason must be at most 1000 characters")
        decision = str(command.decision.value)
        request_hash = canonical_review_request_hash(
            run_id=run_id,
            dataset_id=dataset_id,
            frame_id=frame_id,
            decision=decision,
            reject_reason=reject_reason,
            note=command.note,
            expected_version=command.expected_version,
        )
        saved = self._reviews.save_decision_atomic(
            run_frame_id=int(row["run_frame_id"]),
            actor_id=actor_id,
            idempotency_key=idempotency_key,
            request_hash=request_hash,
            decision=decision,
            reject_reason=reject_reason,
            note=command.note,
            expected_version=command.expected_version,
        )
        return self._decision_snapshot(saved)

    def render_artifact(
        self, *, run_id: str, dataset_id: str, frame_id: str, artifact_type: str
    ) -> tuple[bytes, str]:
        run = self._require_completed_run(run_id)
        row = self._outputs.get_selected_candidate(run_id, dataset_id, frame_id)
        if row is None:
            raise StorageNotFoundError(f"selected candidate '{frame_id}' does not exist")
        record = self._outputs.get_ai_output(run_id, dataset_id, frame_id)
        if record is None:
            raise ReviewDataError("selected candidate output is unavailable")
        return self._artifacts.render(
            artifact_type=artifact_type,
            record=record,
            dataset_root_uri=self._dataset_root(dataset_id),
            model_id=self._model_id(run),
        )

    def _dataset_root(self, dataset_id: str) -> str | None:
        row = self._datasets.get_dataset(dataset_id)
        return None if row is None else row["source_uri"]

    @staticmethod
    def _model_id(run: Mapping[str, object]) -> str | None:
        for key in ("model_id", "model_name"):
            try:
                value = run[key]
            except (IndexError, KeyError):
                continue
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    def _require_completed_run(self, run_id: str) -> Mapping[str, object]:
        run = self._runs.get_review_run(run_id)
        if run is None:
            raise StorageNotFoundError(f"run '{run_id}' does not exist")
        if not self._is_completed(run):
            raise ReviewUnavailableError("review is unavailable until the run is completed")
        return run

    @staticmethod
    def _is_completed(run: Mapping[str, object]) -> bool:
        state = run["checkpoint_state"] or run["legacy_status"]
        return str(state).upper() == "COMPLETED"

    @staticmethod
    def _scores(record: Mapping[str, object]) -> Mapping[str, object]:
        scores = record.get("scores")
        return scores if isinstance(scores, Mapping) else {}

    def _candidate_snapshot(
        self,
        run: Mapping[str, object],
        run_id: str,
        row: Mapping[str, object],
        decision_row: Mapping[str, object] | None,
        record: Mapping[str, object] | None = None,
    ) -> ReviewCandidateSnapshot:
        if record is None:
            record = self._outputs.get_ai_output(run_id, str(row["dataset_id"]), str(row["frame_id"]))
        output_available = record is not None
        if record is None:
            frame = self._datasets.get_frame_record(str(row["dataset_id"]), str(row["frame_id"]))
            record = {} if frame is None else {"frame": frame.model_dump(mode="json")}
        artifacts = self._artifacts.describe(
            run_id=run_id,
            dataset_id=str(row["dataset_id"]),
            frame_id=str(row["frame_id"]),
            record=record,
            dataset_root_uri=self._dataset_root(str(row["dataset_id"])),
        )
        reason_codes = self._outputs.get_selection_reason_codes(int(row["run_frame_id"]))
        return ReviewCandidateSnapshot(
            run_id=run_id,
            dataset_id=str(row["dataset_id"]),
            frame_id=str(row["frame_id"]),
            rank=None if row["rank"] is None else int(row["rank"]),
            reason_codes=reason_codes,
            decision="PENDING" if decision_row is None else str(decision_row["decision"]),
            decision_version=0 if decision_row is None else int(decision_row["version"]),
            preview_available=any(item.available for item in artifacts),
            available_artifact_types=tuple(item.artifact_type for item in artifacts if item.available),
            task=(
                str(row["output_task"] or row["configured_task"])
                if row["output_task"] or row["configured_task"]
                else None
            ),
            canonical_output_available=output_available,
            score_evidence=self._score_evidence(row),
            final_score=self._float_or_none(row["final_score"]),
            base_priority_score=self._float_or_none(row["base_priority_score"]),
            selection_evidence=self._selection_evidence(run, row, reason_codes),
            artifacts=artifacts,
        )

    @classmethod
    def _selection_evidence(
        cls, run: Mapping[str, object], row: Mapping[str, object], reason_codes: tuple[str, ...]
    ) -> ReviewSelectionEvidenceSnapshot:
        strategy = run["selection_strategy"] if isinstance(run["selection_strategy"], str) else None
        seed = int(run["selection_seed"]) if isinstance(run["selection_seed"], int | float) else None
        requested_top_k = int(run["requested_top_k"]) if isinstance(run["requested_top_k"], int | float) else None
        candidate_pool_size = int(row["preselection_pool_size"]) if isinstance(row["preselection_pool_size"], int | float) else None
        sampling_probability = (
            min(requested_top_k, candidate_pool_size) / candidate_pool_size
            if strategy == "random" and requested_top_k is not None and candidate_pool_size is not None and candidate_pool_size > 0
            else None
        )
        return ReviewSelectionEvidenceSnapshot(
            preselection_rank=None if row["preselection_rank"] is None else int(row["preselection_rank"]),
            preselection_pool_size=None if row["preselection_pool_size"] is None else int(row["preselection_pool_size"]),
            final_rank=None if row["rank"] is None else int(row["rank"]),
            base_priority_score=cls._float_or_none(row["base_priority_score"]),
            rare_case=ReviewRareCaseEvidenceSnapshot(
                used=bool(row["rare_case_used"]) or row["fallback_reason"] == "GUIDE_RESCUE_LIUS_CLASS_CALIBRATION",
                normalized=cls._float_or_none(row["rare_case_score"]),
                route=row["selection_route"] if isinstance(row["selection_route"], str) else None,
            ),
            batch_refinement=ReviewBatchRefinementSnapshot(
                duplicate_status=row["duplicate_status"] if isinstance(row["duplicate_status"], str) else None,
                similarity=cls._float_or_none(row["similarity_value"]),
                diversity_score=cls._float_or_none(row["diversity_score"]),
                temporal_status=row["temporal_status"] if isinstance(row["temporal_status"], str) else None,
                class_quota="SOFT_QUOTA_CLASS" in reason_codes,
                cluster_quota="SOFT_QUOTA_CLUSTER" in reason_codes,
            ),
            fallback_reason=row["fallback_reason"] if isinstance(row["fallback_reason"], str) else None,
            strategy=strategy,
            seed=seed,
            requested_top_k=requested_top_k,
            candidate_pool_size=candidate_pool_size,
            sampling_probability=sampling_probability,
        )

    @classmethod
    def _score_evidence(cls, row: Mapping[str, object]) -> Mapping[str, object]:
        return {
            "model_risk": cls._component(
                row["uncertainty_raw"], row["uncertainty_normalized"], row["uncertainty_method"], row["uncertainty_status"]
            ),
            "novelty": cls._component(row["novelty_raw"], row["novelty_normalized"], row["novelty_method"]),
            "rarity": cls._component(row["rarity_raw"], row["rarity_normalized"], row["rarity_method"]),
        }

    @classmethod
    def _component(
        cls, raw: object, normalized: object, method: object, status: object | None = None
    ) -> Mapping[str, object] | None:
        if raw is None and normalized is None and method is None and status is None:
            return None
        value: dict[str, object] = {
            "raw": cls._float_or_none(raw),
            "normalized": cls._float_or_none(normalized),
            "method": method if isinstance(method, str) else None,
        }
        if status is not None:
            value["status"] = str(status)
        return value

    @staticmethod
    def _float_or_none(value: object) -> float | None:
        return float(value) if isinstance(value, int | float) else None

    @staticmethod
    def _decision_snapshot(row: Mapping[str, object] | None) -> ReviewDecisionSnapshot:
        if row is None:
            return ReviewDecisionSnapshot("PENDING", None, None, None, 0, None, None)
        return ReviewDecisionSnapshot(
            decision=str(row["decision"]),
            reject_reason=row["reject_reason"],
            note=row["note"],
            reviewer_id=row["reviewer_id"],
            version=int(row["version"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @classmethod
    def _redact_artifact_refs(
        cls, value: Mapping[str, object], artifacts: tuple[ReviewArtifactSnapshot, ...]
    ) -> Mapping[str, object]:
        by_type = {item.artifact_type: item for item in artifacts}
        route_type = {
            "mask_ref": "segmentation_mask",
            "probability_map_ref": "segmentation_probability_map",
            "depth_map_ref": "depth_preview",
        }

        def redact(item: object, key: str | None = None) -> object:
            if isinstance(item, Mapping):
                if isinstance(item.get("uri"), str) and isinstance(item.get("artifact_type"), str):
                    descriptor = by_type.get(route_type.get(key or "", ""))
                    return {
                        "artifact_type": str(item["artifact_type"]),
                        "available": bool(descriptor and descriptor.available),
                        "href": None if descriptor is None else descriptor.href,
                        "reason": None if descriptor is None else descriptor.reason,
                    }
                return {str(child_key): redact(child, str(child_key)) for child_key, child in item.items()}
            if isinstance(item, list):
                return [redact(child, key) for child in item]
            return item
        return redact(value)  # type: ignore[return-value]

    @staticmethod
    def _provenance(
        run: Mapping[str, object], record: Mapping[str, object], row: Mapping[str, object]
    ) -> Mapping[str, object]:
        output = record.get("provenance")
        output = output if isinstance(output, Mapping) else {}
        return {
            "run_id": run["run_id"],
            "dataset_id": run["dataset_id"],
            "frame_id": row["frame_id"],
            "partition_id": run["partition_id"],
            "task": run["perception_task"],
            "model_id": run["model_id"] or run["model_name"],
            "model_family": run["model_family"],
            "model_version": run["perception_model_version"] or run["model_version"],
            "architecture": run["architecture"],
            "variant": run["variant"],
            "checkpoint_kind": run["checkpoint_kind"],
            "verification_fingerprint": run["verification_fingerprint"],
            "risk_method": run["uncertainty_method"],
            "calibration_status": run["calibration_status"],
            "calibration_artifact_id": run["calibration_artifact_id"],
            "selection_rank": row["rank"],
            "selection_final_score": row["final_score"],
            "output_schema_version": output.get("schema_version"),
            "output_config_version": output.get("config_version"),
        }
