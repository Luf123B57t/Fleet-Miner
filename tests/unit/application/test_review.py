from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from fleet_miner.application.ports import ReviewDecisionCommand
from fleet_miner.application.review import ReviewService, ReviewUnavailableError
from fleet_miner.application.review_artifacts import ReviewArtifactResolver
from fleet_miner.domain.enums import ReviewDecision
from fleet_miner.storage.database import connect_database, initialize_database
from fleet_miner.storage.repositories import (
    AIOutputRepository,
    DatasetRepository,
    ReviewRepository,
    RunRepository,
    StorageConflictError,
)


def _context(tmp_path: Path, *, status: str = "COMPLETED"):
    db_path = tmp_path / "review.sqlite"
    initialize_database(db_path)
    connection = connect_database(db_path)
    record = json.loads(Path("tests/fixtures/ai_output_valid.json").read_text(encoding="utf-8"))
    dataset_root = tmp_path / "dataset"
    image = dataset_root / "images" / "frame.jpg"
    image.parent.mkdir(parents=True)
    record["frame"]["image_uri"] = str(image)
    image.write_bytes(b"not-a-real-image")
    dataset_id = record["frame"]["dataset_id"]
    run_id = record["provenance"]["run_id"]
    datasets = DatasetRepository(connection)
    datasets.create_dataset(dataset_id, "Review dataset", str(dataset_root))
    runs = RunRepository(connection)
    runs.create_run_config("config-1", "v1", "hash-1", {"selection": {"top_k": 10}})
    runs.create_run(
        run_id,
        dataset_id,
        "config-1",
        model_name="detector",
        model_version="1",
        encoder_name="encoder",
        encoder_version="1",
        status=status,
    )
    AIOutputRepository(connection).save_ai_output(record)
    service = ReviewService(
        runs,
        AIOutputRepository(connection),
        datasets,
        ReviewRepository(connection),
        ReviewArtifactResolver(artifact_root=tmp_path, data_root=tmp_path / "data"),
    )
    return connection, service, run_id, dataset_id, record["frame"]["frame_id"]


def test_review_readiness_requires_completed_persisted_selected_queue(tmp_path: Path) -> None:
    connection, service, run_id, _, _ = _context(tmp_path, status="RUNNING")
    try:
        assert service.get_summary(run_id).ready is False
    finally:
        connection.close()


def test_nonterminal_run_cannot_list_or_read_review_candidates(tmp_path: Path) -> None:
    connection, service, run_id, dataset_id, frame_id = _context(tmp_path, status="RUNNING")
    try:
        with pytest.raises(ReviewUnavailableError, match="until the run is completed"):
            service.list_candidates(run_id, offset=0, limit=10)
        with pytest.raises(ReviewUnavailableError, match="until the run is completed"):
            service.get_candidate_detail(run_id, dataset_id, frame_id)
    finally:
        connection.close()


def test_missing_canonical_output_retains_selected_list_membership(tmp_path: Path) -> None:
    connection, service, run_id, _, _ = _context(tmp_path)
    try:
        connection.execute("UPDATE run_frames SET raw_record_json = NULL WHERE run_id = ?", (run_id,))
        total, candidates = service.list_candidates(run_id, offset=0, limit=10)
        assert total == 1
        assert len(candidates) == 1
        assert candidates[0].canonical_output_available is False
        assert candidates[0].preview_available is True
        assert service.get_summary(run_id).ready is True
    finally:
        connection.close()


def test_historic_review_candidates_preserve_unavailable_preselection_evidence(tmp_path: Path) -> None:
    connection, service, run_id, dataset_id, frame_id = _context(tmp_path)
    try:
        _, candidates = service.list_candidates(run_id, offset=0, limit=10)
        detail = service.get_candidate_detail(run_id, dataset_id, frame_id)

        assert candidates[0].preview_available is True
        assert candidates[0].available_artifact_types == ("source",)
        assert detail.artifacts[0].available is True
        assert detail.artifacts[0].href is not None
        assert detail.segmentation_legend == ()
        evidence = candidates[0].selection_evidence
        assert evidence is not None
        assert evidence.final_rank == 1
        assert evidence.preselection_rank is None
        assert evidence.batch_refinement.diversity_score is None
        assert evidence.rare_case.used is False
    finally:
        connection.close()


def test_review_exposes_random_sampling_evidence_from_run_config(tmp_path: Path) -> None:
    connection, service, run_id, _, _ = _context(tmp_path)
    try:
        connection.execute(
            "UPDATE run_configs SET config_json = ? WHERE config_id = 'config-1'",
            (json.dumps({"selection": {"strategy": "random", "seed": 42, "top_k": 6}}),),
        )
        connection.execute(
            "UPDATE selection_results SET preselection_rank = 1, preselection_pool_size = 12, final_score = NULL, selection_route = 'RANDOM_UNIFORM'"
        )
        _, candidates = service.list_candidates(run_id, offset=0, limit=10)
        evidence = candidates[0].selection_evidence

        assert evidence is not None
        assert (evidence.strategy, evidence.seed, evidence.requested_top_k, evidence.candidate_pool_size) == ("random", 42, 6, 12)
        assert evidence.sampling_probability == pytest.approx(0.5)
    finally:
        connection.close()


def test_review_summary_counts_latest_decision_only(tmp_path: Path) -> None:
    connection, service, run_id, dataset_id, frame_id = _context(tmp_path)
    try:
        command = ReviewDecisionCommand(
            run_id=run_id,
            dataset_id=dataset_id,
            batch_id="",
            decision=ReviewDecision.APPROVE,
            expected_version=0,
        )
        service.save_decision(
            run_id=run_id,
            dataset_id=dataset_id,
            frame_id=frame_id,
            actor_id="reviewer",
            idempotency_key="approve-1",
            command=command,
        )
        command = ReviewDecisionCommand(
            run_id=run_id,
            dataset_id=dataset_id,
            batch_id="",
            decision=ReviewDecision.REJECT,
            reject_reason="bad frame",
            expected_version=1,
        )
        service.save_decision(
            run_id=run_id,
            dataset_id=dataset_id,
            frame_id=frame_id,
            actor_id="reviewer",
            idempotency_key="reject-1",
            command=command,
        )
        summary = service.get_summary(run_id)
        assert (summary.requested_top_k, summary.candidate_count, summary.reviewed_count, summary.approved_count) == (10, 1, 1, 0)
        assert (summary.rejected_count, summary.pending_count) == (1, 0)
    finally:
        connection.close()


def test_review_pending_reopens_an_approved_candidate_without_losing_history(tmp_path: Path) -> None:
    connection, service, run_id, dataset_id, frame_id = _context(tmp_path)
    try:
        approved = service.save_decision(
            run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, actor_id="reviewer", idempotency_key="approve-pending",
            command=ReviewDecisionCommand(run_id=run_id, dataset_id=dataset_id, batch_id="", decision=ReviewDecision.APPROVE, expected_version=0),
        )
        pending_command = ReviewDecisionCommand(run_id=run_id, dataset_id=dataset_id, batch_id="", decision=ReviewDecision.PENDING, note="Ask the team", expected_version=1)
        pending = service.save_decision(
            run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, actor_id="reviewer", idempotency_key="pending-reset", command=pending_command,
        )
        replay = service.save_decision(
            run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, actor_id="reviewer", idempotency_key="pending-reset", command=pending_command,
        )
        assert (approved.decision, approved.version, pending.decision, pending.version, pending.reject_reason, pending.note) == ("APPROVE", 1, "PENDING", 2, None, "Ask the team")
        assert replay.version == 2
        history = ReviewRepository(connection).get_history(1)
        assert [(row["decision"], row["version"]) for row in history] == [("APPROVE", 1), ("PENDING", 2)]
        summary = service.get_summary(run_id)
        assert (summary.reviewed_count, summary.approved_count, summary.rejected_count, summary.pending_count) == (0, 0, 0, 1)
        with pytest.raises(StorageConflictError):
            service.save_decision(
                run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, actor_id="reviewer", idempotency_key="pending-stale",
                command=ReviewDecisionCommand(run_id=run_id, dataset_id=dataset_id, batch_id="", decision=ReviewDecision.PENDING, expected_version=1),
            )
    finally:
        connection.close()


def test_review_pending_clears_latest_rejection_reason_and_preserves_audit(tmp_path: Path) -> None:
    connection, service, run_id, dataset_id, frame_id = _context(tmp_path)
    try:
        service.save_decision(
            run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, actor_id="reviewer", idempotency_key="reject-pending",
            command=ReviewDecisionCommand(run_id=run_id, dataset_id=dataset_id, batch_id="", decision=ReviewDecision.REJECT, reject_reason="Ảnh trùng hoặc gần trùng", expected_version=0),
        )
        pending = service.save_decision(
            run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, actor_id="reviewer", idempotency_key="pending-after-reject",
            command=ReviewDecisionCommand(run_id=run_id, dataset_id=dataset_id, batch_id="", decision=ReviewDecision.PENDING, expected_version=1),
        )
        history = ReviewRepository(connection).get_history(1)
        assert (history[0]["decision"], history[0]["reject_reason"]) == ("REJECT", "Ảnh trùng hoặc gần trùng")
        assert (pending.decision, pending.version, pending.reject_reason) == ("PENDING", 2, None)
        assert service.get_summary(run_id).pending_count == 1
    finally:
        connection.close()


def test_review_decision_idempotency_and_stale_version(tmp_path: Path) -> None:
    connection, service, run_id, dataset_id, frame_id = _context(tmp_path)
    try:
        command = ReviewDecisionCommand(
            run_id=run_id,
            dataset_id=dataset_id,
            batch_id="",
            decision=ReviewDecision.APPROVE,
            expected_version=0,
        )
        first = service.save_decision(
            run_id=run_id,
            dataset_id=dataset_id,
            frame_id=frame_id,
            actor_id="reviewer",
            idempotency_key="same-key",
            command=command,
        )
        replay = service.save_decision(
            run_id=run_id,
            dataset_id=dataset_id,
            frame_id=frame_id,
            actor_id="reviewer",
            idempotency_key="same-key",
            command=command,
        )
        assert (first.version, replay.version) == (1, 1)
        with pytest.raises(StorageConflictError):
            service.save_decision(
                run_id=run_id,
                dataset_id=dataset_id,
                frame_id=frame_id,
                actor_id="reviewer",
                idempotency_key="stale-key",
                command=command,
            )
        assert len(ReviewRepository(connection).get_history(1)) == 1
    finally:
        connection.close()


def test_concurrent_same_version_writers_have_one_winner(tmp_path: Path) -> None:
    connection, service, run_id, dataset_id, frame_id = _context(tmp_path)
    second_connection = connect_database(tmp_path / "review.sqlite")
    second = ReviewService(
        RunRepository(second_connection),
        AIOutputRepository(second_connection),
        DatasetRepository(second_connection),
        ReviewRepository(second_connection),
        ReviewArtifactResolver(artifact_root=tmp_path, data_root=tmp_path),
    )
    command = ReviewDecisionCommand(
        run_id=run_id,
        dataset_id=dataset_id,
        batch_id="",
        decision=ReviewDecision.APPROVE,
        expected_version=0,
    )

    def save(target: ReviewService, key: str):
        try:
            return target.save_decision(
                run_id=run_id,
                dataset_id=dataset_id,
                frame_id=frame_id,
                actor_id="reviewer",
                idempotency_key=key,
                command=command,
            )
        except Exception as error:  # the loser is expected to report a conflict
            return error

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda item: save(*item), [(service, "a-key"), (second, "b-key")]))
        assert sum(result.version == 1 for result in results if not isinstance(result, Exception)) == 1
        assert sum(isinstance(result, Exception) for result in results) == 1
    finally:
        second_connection.close()
        connection.close()
