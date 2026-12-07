import math
import random

from fleet_miner.application.ports import SelectionConfigCommand, SelectionConstraintsCommand, SelectionWeightsCommand
from fleet_miner.data.models import FrameRecord
from fleet_miner.domain.enums import PerceptionTask, SelectionStrategy, UncertaintyStatus
from fleet_miner.domain.models import ScoreComponent, UncertaintyResult
from fleet_miner.inference.embedding import EmbeddingResult, EncoderMetadata
from fleet_miner.selection.hybrid import HybridSelectionEngine, SelectionCandidate
from tests.reference.retained_selection_reference import retained_selection_modules


def _candidate(index: int, vector: tuple[float, ...], *, duplicate_of: int | None = None) -> SelectionCandidate:
    frame_id = f"frame-{index:03d}"
    if duplicate_of is not None:
        frame_id = f"frame-{index:03d}"
    frame = FrameRecord(dataset_id="parity", frame_id=frame_id, native_id=frame_id, image_uri=f"{frame_id}.jpg", scene="s" if index < 8 else "t", timestamp=index)
    embedding = EmbeddingResult(dataset_id="parity", frame_id=frame_id, vector=vector, metadata=EncoderMetadata(encoder_name="p", encoder_version="1", config_hash="h", expected_dimension=len(vector)))
    risk = UncertaintyResult(task_type=PerceptionTask.DETECTION, method="lius", status=UncertaintyStatus.OK, frame_score_raw=index / 20, frame_score_normalized=index / 20, method_config_version="v", model_id="m", model_version="1", config_hash="c")
    return SelectionCandidate(frame=frame, embedding=embedding, uncertainty=risk, rarity=ScoreComponent(raw=index / 20, normalized=index / 20, method="r"))


def _fixture() -> tuple[SelectionCandidate, ...]:
    rng = random.Random(17)
    vectors = []
    for index in range(16):
        raw = tuple(rng.uniform(-1, 1) for _ in range(8))
        norm = math.sqrt(sum(value * value for value in raw))
        vectors.append(tuple(value / norm for value in raw))
    vectors[12] = vectors[0]
    vectors[13] = vectors[1]
    return tuple(_candidate(index, vector) for index, vector in enumerate(vectors))


def _observable(batch):
    return (batch.selected_frame_ids, tuple((d.frame_id, d.selection.reason_codes, d.selection.selected, d.selection.rank) for d in batch.decisions))


def test_git_head_retained_full_selection_matches_current_optimized_path():
    config = SelectionConfigCommand(strategy=SelectionStrategy.HYBRID, top_k=12, seed=7, config_version="parity", weights=SelectionWeightsCommand(uncertainty=.7, novelty=0, rarity=.3, quality=0), constraints=SelectionConstraintsCommand(candidate_multiplier=3, cosine_duplicate_threshold=.98, deterministic_fallback=True))
    candidates = _fixture()
    with retained_selection_modules() as retained:
        reference_candidates = tuple(
            retained.SelectionCandidate(
                frame=candidate.frame, embedding=candidate.embedding, uncertainty=candidate.uncertainty,
                novelty=candidate.novelty, rarity=candidate.rarity,
            ) for candidate in candidates
        )
        reference = retained.HybridSelectionEngine().select(reference_candidates, config)
    current = HybridSelectionEngine().select(candidates, config)
    assert _observable(reference) == _observable(current)
