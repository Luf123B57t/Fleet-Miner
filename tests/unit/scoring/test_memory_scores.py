import math

import pytest

from fleet_miner.domain.enums import MemoryScoreStatus
from fleet_miner.inference.embedding import EmbeddingResult, EncoderMetadata
from fleet_miner.scoring.memory import (
    BulkKNNProgress,
    MemoryScoreInputError,
    NoveltyScorer,
    RarityScorer,
)
from fleet_miner.scoring.normalization import FrozenPercentileNormalizer


def _embedding(
    frame_id: str,
    vector: tuple[float, ...],
    *,
    dataset_id: str = "dataset-a",
    version: str = "v1",
    config_hash: str = "hash-a",
) -> EmbeddingResult:
    return EmbeddingResult(
        dataset_id=dataset_id,
        frame_id=frame_id,
        vector=vector,
        metadata=EncoderMetadata("encoder", version, config_hash, expected_dimension=len(vector)),
    )


def _normalizer(reference_type: str, calibration_id: str = "cal-v1") -> FrozenPercentileNormalizer:
    return FrozenPercentileNormalizer(
        calibration_id=calibration_id,
        config_version="normalizer-v1",
        reference_type=reference_type,  # type: ignore[arg-type]
        encoder_name="encoder",
        encoder_version="v1",
        encoder_config_hash="hash-a",
        q_low_value=0.0,
        q_high_value=2.0,
    )


def test_novelty_allows_compatible_cross_dataset_memory_and_uses_small_memory() -> None:
    query = _embedding("query", (1.0, 0.0), dataset_id="run-dataset")
    known = (_embedding("known", (0.0, 1.0), dataset_id="historical-dataset"),)

    result = NoveltyScorer(k=20, config_version="novelty-v1", normalizer=_normalizer("known_memory")).score(
        query,
        known,
    )

    assert result.status is MemoryScoreStatus.OK
    assert result.raw_score == pytest.approx(1.0)
    assert result.normalized_score == pytest.approx(0.5)
    assert result.components["effective_k"] == 1


def test_novelty_empty_memory_and_missing_calibration_are_explicit() -> None:
    query = _embedding("query", (1.0, 0.0))
    unavailable = NoveltyScorer(k=10, config_version="novelty-v1", normalizer=None).score(query, ())
    uncalibrated = NoveltyScorer(k=10, config_version="novelty-v1", normalizer=None).score(
        query,
        (_embedding("known", (0.0, 1.0)),),
    )

    assert unavailable.status is MemoryScoreStatus.UNAVAILABLE
    assert unavailable.raw_score is None
    assert unavailable.components["diagnostic_code"] == "empty_known_memory"
    assert uncalibrated.status is MemoryScoreStatus.UNCALIBRATED
    assert uncalibrated.raw_score == pytest.approx(1.0)
    assert uncalibrated.normalized_score is None


def test_rarity_excludes_self_before_k_and_singleton_is_unavailable() -> None:
    query = _embedding("query", (1.0, 0.0))
    scorer = RarityScorer(k=20, config_version="rarity-v1", normalizer=_normalizer("current_pool"))

    result = scorer.score(query, (query, _embedding("other", (-1.0, 0.0))))
    singleton = scorer.score(query, (query,))

    assert result.status is MemoryScoreStatus.OK
    assert result.raw_score == pytest.approx(2.0)
    assert result.components["effective_k"] == 1
    assert singleton.status is MemoryScoreStatus.UNAVAILABLE
    assert singleton.components["diagnostic_code"] == "insufficient_pool_neighbors"


def test_bulk_knn_scores_match_single_query_reference_for_novelty_and_rarity() -> None:
    queries = (
        _embedding("a", (1.0, 0.0)),
        _embedding("b", (0.0, 1.0)),
        _embedding("c", (-1.0, 0.0)),
        _embedding("d", (0.0, -1.0)),
    )
    known = (
        _embedding("known-a", (1.0, 0.0), dataset_id="history"),
        _embedding("known-b", (0.0, 1.0), dataset_id="history"),
        _embedding("known-c", (-1.0, 0.0), dataset_id="history"),
    )
    novelty = NoveltyScorer(k=20, config_version="novelty-v1", normalizer=_normalizer("known_memory"))
    rarity = RarityScorer(k=20, config_version="rarity-v1", normalizer=_normalizer("current_pool"))

    for actual, expected in zip(novelty.score_many(queries, known), (novelty.score(query, known) for query in queries), strict=True):
        assert actual.status is expected.status
        assert actual.components == expected.components
        assert actual.raw_score == pytest.approx(expected.raw_score, abs=1e-12)
        assert actual.normalized_score == pytest.approx(expected.normalized_score, abs=1e-12)
    for actual, expected in zip(rarity.score_many(queries, queries), (rarity.score(query, queries) for query in queries), strict=True):
        assert actual.status is expected.status
        assert actual.components == expected.components
        assert actual.raw_score == pytest.approx(expected.raw_score, abs=1e-12)
        assert actual.normalized_score == pytest.approx(expected.normalized_score, abs=1e-12)


def test_bulk_rarity_preserves_self_exclusion_and_duplicate_id_rejection() -> None:
    query = _embedding("query", (1.0, 0.0))
    scorer = RarityScorer(k=20, config_version="rarity-v1", normalizer=_normalizer("current_pool"))

    assert scorer.score_many((query,), (query,))[0].status is MemoryScoreStatus.UNAVAILABLE
    with pytest.raises(MemoryScoreInputError, match="duplicate reference frame_id 'query'"):
        scorer.score_many((query,), (query, query))


def test_memory_spaces_must_match_but_dataset_identity_is_not_required() -> None:
    query = _embedding("query", (1.0, 0.0), dataset_id="one")
    mismatched = _embedding("other", (0.0, 1.0), dataset_id="two", config_hash="other")

    with pytest.raises(MemoryScoreInputError, match="config_hash"):
        NoveltyScorer(k=10, config_version="novelty-v1", normalizer=None).score(query, (mismatched,))


def test_known_and_current_pool_memories_are_semantically_separate() -> None:
    query = _embedding("query", (1.0, 0.0))
    known_near = (_embedding("known", (1.0, 0.0), dataset_id="history"),)
    known_far = (_embedding("known", (-1.0, 0.0), dataset_id="history"),)
    pool_near = (query, _embedding("pool", (1.0, 0.0)))
    pool_far = (query, _embedding("pool", (-1.0, 0.0)))
    novelty = NoveltyScorer(k=10, config_version="novelty-v1", normalizer=_normalizer("known_memory"))
    rarity = RarityScorer(k=10, config_version="rarity-v1", normalizer=_normalizer("current_pool"))

    novelty_near = novelty.score(query, known_near).raw_score
    novelty_far = novelty.score(query, known_far).raw_score
    rarity_near = rarity.score(query, pool_near).raw_score
    rarity_far = rarity.score(query, pool_far).raw_score

    assert novelty_near != novelty_far
    assert rarity_near != rarity_far
    assert novelty_near == novelty.score(query, known_near).raw_score
    assert rarity_near == rarity.score(query, pool_near).raw_score


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (0, ()),
        (1, (BulkKNNProgress(1, 1, 1, 1, 1),)),
        (512, (BulkKNNProgress(1, 256, 512, 1, 2), BulkKNNProgress(257, 512, 512, 2, 2))),
        (600, (
            BulkKNNProgress(1, 256, 600, 1, 3),
            BulkKNNProgress(257, 512, 600, 2, 3),
            BulkKNNProgress(513, 600, 600, 3, 3),
        )),
    ],
)
def test_bulk_knn_progress_reports_real_chunk_boundaries_without_changing_results(
    count: int, expected: tuple[BulkKNNProgress, ...],
) -> None:
    queries = tuple(
        _embedding(f"query-{index}", (math.cos(index / 10), math.sin(index / 10)))
        for index in range(count)
    )
    known = (_embedding("known", (1.0, 0.0), dataset_id="history"),)
    novelty = NoveltyScorer(k=20, config_version="novelty-v1", normalizer=_normalizer("known_memory"))
    rarity = RarityScorer(k=20, config_version="rarity-v1", normalizer=_normalizer("current_pool"))

    novelty_events: list[BulkKNNProgress] = []
    rarity_events: list[BulkKNNProgress] = []
    assert novelty.score_many(queries, known) == novelty.score_many(
        queries, known, progress_callback=novelty_events.append,
    )
    assert rarity.score_many(queries, queries) == rarity.score_many(
        queries, queries, progress_callback=rarity_events.append,
    )
    assert tuple(novelty_events) == expected
    assert tuple(rarity_events) == expected
