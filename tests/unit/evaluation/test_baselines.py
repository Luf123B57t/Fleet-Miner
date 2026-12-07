"""Tests for ranking-only legacy baseline helpers."""

from __future__ import annotations

import pytest

from fleet_miner.evaluation.baselines import (
    InvalidRankingConfigError,
    InvalidRankingPoolError,
    InvalidSignalScoresError,
    rank_random,
    rank_random_many,
    rank_signal,
    rank_signals,
)

POOL = tuple(f"frame-{i:03d}" for i in range(20))
U_SCORES = {"frame-a": 0.9, "frame-b": 0.7, "frame-c": 0.5, "frame-d": 0.2}


def test_random_ranking_is_seeded_and_input_order_independent() -> None:
    first = rank_random(POOL, seed=11, config_version="s3-eval/1.0", constraints_id="x")
    second = rank_random(tuple(reversed(POOL)), seed=11, config_version="s3-eval/1.0", constraints_id="x")
    assert first.ranked_frame_ids == second.ranked_frame_ids
    assert first.pool_size == len(POOL)
    assert first.constraints_id == "x"


def test_random_ranking_changes_with_seed() -> None:
    first = rank_random(POOL, seed=11, config_version="v1", constraints_id="x")
    second = rank_random(POOL, seed=97, config_version="v1", constraints_id="x")
    assert first.ranked_frame_ids != second.ranked_frame_ids


def test_random_ranking_returns_full_pool_for_runner_budgeting() -> None:
    ranking = rank_random(POOL[:3], seed=11, config_version="v1", constraints_id="x")
    assert ranking.ranked_frame_ids == tuple(sorted(POOL[:3])) or set(ranking.ranked_frame_ids) == set(POOL[:3])


def test_random_ranking_rejects_invalid_pool_and_seed() -> None:
    with pytest.raises(InvalidRankingPoolError):
        rank_random((), seed=11, config_version="v1", constraints_id="x")
    with pytest.raises(InvalidRankingPoolError):
        rank_random(("frame-a", "frame-a"), seed=11, config_version="v1", constraints_id="x")
    with pytest.raises(InvalidRankingConfigError):
        rank_random(POOL, seed=-1, config_version="v1", constraints_id="x")


def test_rank_random_many_returns_one_full_order_per_seed() -> None:
    seeds = (11, 23, 37)
    rankings = rank_random_many(POOL, seeds=seeds, config_version="v1", constraints_id="x")
    assert [item.seed for item in rankings] == list(seeds)
    assert all(len(item.ranked_frame_ids) == len(POOL) for item in rankings)
    with pytest.raises(InvalidRankingConfigError):
        rank_random_many(POOL, seeds=(), config_version="v1", constraints_id="x")
    with pytest.raises(InvalidRankingConfigError):
        rank_random_many(POOL, seeds=(11, 11), config_version="v1", constraints_id="x")


def test_signal_ranking_orders_descending_with_frame_id_ties() -> None:
    ranking = rank_signal(U_SCORES, signal_name="U", config_version="v1", constraints_id="x")
    assert ranking.ranked_frame_ids == ("frame-a", "frame-b", "frame-c", "frame-d")
    tied = rank_signal({"frame-b": 0.5, "frame-a": 0.5}, signal_name="N", config_version="v1", constraints_id="x")
    assert tied.ranked_frame_ids == ("frame-a", "frame-b")


def test_signal_ranking_rejects_empty_or_nonfinite_scores() -> None:
    with pytest.raises(InvalidSignalScoresError):
        rank_signal({}, signal_name="U", config_version="v1", constraints_id="x")
    with pytest.raises(InvalidSignalScoresError):
        rank_signal({"frame-a": float("nan")}, signal_name="U", config_version="v1", constraints_id="x")


def test_rank_signals_requires_one_common_pool() -> None:
    result = rank_signals(
        u_scores=U_SCORES,
        n_scores={"frame-a": 0.1, "frame-b": 0.4, "frame-c": 0.9, "frame-d": 0.3},
        r_scores={"frame-a": 0.6, "frame-b": 0.6, "frame-c": 0.1, "frame-d": 0.9},
        config_version="v1",
        constraints_id="x",
    )
    assert set(result) == {"U", "N", "R"}
    assert result["N"].ranked_frame_ids[:2] == ("frame-c", "frame-b")
    assert result["R"].ranked_frame_ids[:2] == ("frame-d", "frame-a")
    with pytest.raises(InvalidSignalScoresError):
        rank_signals(u_scores=U_SCORES, n_scores={"frame-a": 0.1}, config_version="v1", constraints_id="x")
    with pytest.raises(InvalidSignalScoresError):
        rank_signals(config_version="v1", constraints_id="x")
