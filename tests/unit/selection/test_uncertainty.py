from fleet_miner.application.ports import SelectionConfigCommand, SelectionConstraintsCommand, SelectionWeightsCommand
from fleet_miner.domain.enums import PerceptionTask, SelectionStrategy, UncertaintyStatus
from fleet_miner.domain.models import FrameRecord, UncertaintyResult
from fleet_miner.inference.embedding import EmbeddingResult, EncoderMetadata
from fleet_miner.scoring.guide_like import GuideLikeScore
from fleet_miner.selection.hybrid import SelectionCandidate
from fleet_miner.selection.uncertainty import UncertaintySelectionEngine, validate_uncertainty_selection_config


def _candidate(frame_id: str, uncertainty: UncertaintyResult) -> SelectionCandidate:
    frame = FrameRecord(dataset_id="dataset", frame_id=frame_id, native_id=frame_id, image_uri=f"memory://{frame_id}")
    vector = (1.0, 0.0) if frame_id == "A" else (0.0, 1.0) if frame_id == "B" else (-1.0, 0.0)
    return SelectionCandidate(
        frame=frame,
        embedding=EmbeddingResult(dataset_id="dataset", frame_id=frame_id, vector=vector, metadata=EncoderMetadata("encoder", "v1", "hash", expected_dimension=2)),
        uncertainty=uncertainty,
    )


def _risk(frame_id: str, score: float | None, *, gap: bool = False) -> UncertaintyResult:
    return UncertaintyResult(
        task_type=PerceptionTask.DETECTION,
        method="lius",
        status=UncertaintyStatus.UNCALIBRATED if gap else UncertaintyStatus.OK,
        frame_score_raw=score,
        frame_score_normalized=score,
        components={"diagnostic_code": "lius_class_calibration_unavailable", "missing_class_id": 7} if gap else {},
    )


def _config(*, top_k: int = 2) -> SelectionConfigCommand:
    return SelectionConfigCommand(
        strategy=SelectionStrategy.UNCERTAINTY, top_k=top_k, seed=42, config_version="uncertainty-v1",
        weights=SelectionWeightsCommand(uncertainty=1, novelty=0, rarity=0, quality=0), constraints=SelectionConstraintsCommand(),
    )


def test_uncertainty_accepts_only_the_exact_canonical_weight_contract() -> None:
    validate_uncertainty_selection_config(_config())
    invalid = SelectionConfigCommand(
        strategy=SelectionStrategy.UNCERTAINTY, top_k=1, seed=1, config_version="v1",
        weights=SelectionWeightsCommand(uncertainty=.5, novelty=0, rarity=.5, quality=0), constraints=SelectionConstraintsCommand(),
    )
    try:
        validate_uncertainty_selection_config(invalid)
    except Exception as error:
        assert "U=1" in str(error)
    else:
        raise AssertionError("invalid uncertainty weights were accepted")


def test_lius_gap_is_a_guide_rescue_not_numeric_uncertainty() -> None:
    candidates = (_candidate("A", _risk("A", .9)), _candidate("B", _risk("B", .4)), _candidate("C", _risk("C", None, gap=True)))
    guide = {
        "A": GuideLikeScore("A", .1, .1, .1, (), "fleet-guide-like-v1"),
        "B": GuideLikeScore("B", .2, .2, .2, (), "fleet-guide-like-v1"),
        "C": GuideLikeScore("C", .95, .95, .95, (7,), "fleet-guide-like-v1"),
    }

    batch = UncertaintySelectionEngine().select(candidates, _config(), guide, frozenset({"C"}))

    assert "C" in batch.selected_frame_ids
    decision = next(item for item in batch.decisions if item.frame_id == "C")
    assert decision.components.uncertainty is None
    assert all(item.selection.preselection_rank is not None for item in batch.decisions if item.selection.selected)
    assert {item.selection.preselection_pool_size for item in batch.decisions if item.selection.selected} == {3}


def test_uncertainty_uses_shared_fixed_k_cosine_relaxation_without_changing_u() -> None:
    candidates = (
        _candidate("A", _risk("A", .9)),
        _candidate("C", _risk("C", .8)),
        _candidate("D", _risk("D", .7)),
        _candidate("E", _risk("E", .6)),
    )

    batch = UncertaintySelectionEngine().select(candidates, _config(top_k=3), {}, frozenset())

    assert len(batch.selected_frame_ids) == 3
    rescued = next(item for item in batch.decisions if item.selection.fallback_reason == "FIXED_K_RELAXED_COSINE_DEDUP")
    assert rescued.components.uncertainty == .7
    assert rescued.selection.duplicate_status == "SUPPRESSED"
    assert batch.refinement_trace is not None
    assert batch.refinement_trace.relaxed_dedup_fill_count == 1


def test_uncertainty_propagates_shared_refinement_progress_without_changing_the_batch() -> None:
    candidates = (
        _candidate("A", _risk("A", .9)),
        _candidate("B", _risk("B", .8)),
        _candidate("C", _risk("C", .7)),
    )
    events = []
    engine = UncertaintySelectionEngine()
    assert engine.select(candidates, _config(), {}, frozenset()) == engine.select(
        candidates, _config(), {}, frozenset(), progress_callback=events.append,
    )
    assert list(dict.fromkeys(event.phase for event in events)) == [
        "selection_ranking", "selection_constraints", "selection_diversity",
        "selection_soft_quota", "selection_finalize",
    ]
