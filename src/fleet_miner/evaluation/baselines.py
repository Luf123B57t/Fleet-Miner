"""Ranking-only evaluation helpers.

These helpers produce deterministic priority orders only. They do not perform
candidate budgeting, Temporal filtering, deduplication, diversity, Soft Quota
or Fixed-K selection. StrategyComparisonRunner is the sole end-to-end
five-strategy comparison entry point.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from fleet_miner.domain.errors import FleetMinerError


class RankingError(FleetMinerError):
    """Base error for ranking-only helper failures."""


class InvalidRankingPoolError(RankingError):
    """Raised when an eligible ranking pool is malformed."""


class InvalidRankingConfigError(RankingError):
    """Raised when ranking seed configuration is invalid."""


class InvalidSignalScoresError(RankingError):
    """Raised when a single-signal score map is malformed."""


@dataclass(frozen=True, slots=True)
class RandomRanking:
    """One deterministic random priority order, not a final selection."""

    seed: int
    config_version: str
    constraints_id: str
    ranked_frame_ids: tuple[str, ...]

    @property
    def pool_size(self) -> int:
        return len(self.ranked_frame_ids)


def rank_random(
    eligible_pool: Sequence[str],
    *,
    seed: int,
    config_version: str,
    constraints_id: str,
) -> RandomRanking:
    """Return a seeded random order for the canonical runner."""

    _validate_pool(eligible_pool)
    _validate_seed(seed)
    canonical_pool = sorted(eligible_pool)
    if len(canonical_pool) != len(set(canonical_pool)):
        raise InvalidRankingPoolError("eligible_pool must not contain duplicate frame_id values")
    random.Random(seed).shuffle(canonical_pool)
    return RandomRanking(
        seed=seed,
        config_version=config_version,
        constraints_id=constraints_id,
        ranked_frame_ids=tuple(canonical_pool),
    )


def rank_random_many(
    eligible_pool: Sequence[str],
    *,
    seeds: Sequence[int],
    config_version: str,
    constraints_id: str,
) -> tuple[RandomRanking, ...]:
    """Return one deterministic random ranking per seed."""

    if not seeds:
        raise InvalidRankingConfigError("seeds must be a non-empty sequence")
    if len(set(seeds)) != len(seeds):
        raise InvalidRankingConfigError("seeds must not contain duplicates")
    return tuple(
        rank_random(
            eligible_pool,
            seed=seed,
            config_version=config_version,
            constraints_id=constraints_id,
        )
        for seed in seeds
    )


@dataclass(frozen=True, slots=True)
class SignalRanking:
    """One deterministic U/N/R priority order, not a final selection."""

    signal_name: str
    config_version: str
    constraints_id: str
    ranked_frame_ids: tuple[str, ...]

    @property
    def pool_size(self) -> int:
        return len(self.ranked_frame_ids)


def rank_signal(
    candidate_scores: Mapping[str, float],
    *,
    signal_name: str,
    config_version: str,
    constraints_id: str,
) -> SignalRanking:
    """Return a descending single-signal order with deterministic ties."""

    _validate_signal_scores(candidate_scores, signal_name=signal_name)
    ranked = sorted(candidate_scores.items(), key=lambda item: (-item[1], item[0]))
    return SignalRanking(
        signal_name=signal_name,
        config_version=config_version,
        constraints_id=constraints_id,
        ranked_frame_ids=tuple(frame_id for frame_id, _ in ranked),
    )


def rank_signals(
    *,
    u_scores: Mapping[str, float] | None = None,
    n_scores: Mapping[str, float] | None = None,
    r_scores: Mapping[str, float] | None = None,
    config_version: str,
    constraints_id: str,
) -> dict[str, SignalRanking]:
    """Return available U-only/N-only/R-only orders over one common pool."""

    provided = {
        name: scores
        for name, scores in (("U", u_scores), ("N", n_scores), ("R", r_scores))
        if scores is not None
    }
    if not provided:
        raise InvalidSignalScoresError("at least one signal score map is required")
    pools = {name: frozenset(scores) for name, scores in provided.items()}
    reference_name, reference_pool = next(iter(pools.items()))
    for name, pool in pools.items():
        if pool != reference_pool:
            raise InvalidSignalScoresError(
                f"{name}_scores covers a different frame_id set than {reference_name}_scores"
            )
    return {
        name: rank_signal(
            scores,
            signal_name=name,
            config_version=config_version,
            constraints_id=constraints_id,
        )
        for name, scores in provided.items()
    }


def _validate_signal_scores(candidate_scores: Mapping[str, float], *, signal_name: str) -> None:
    if not signal_name.strip():
        raise InvalidSignalScoresError("signal_name must not be empty")
    if not isinstance(candidate_scores, Mapping) or not candidate_scores:
        raise InvalidSignalScoresError("candidate_scores must be a non-empty mapping")
    for frame_id, score in candidate_scores.items():
        if not isinstance(frame_id, str) or not frame_id.strip():
            raise InvalidSignalScoresError("every score key must be a non-empty frame_id string")
        if isinstance(score, bool) or not isinstance(score, int | float):
            raise InvalidSignalScoresError(f"score for {frame_id!r} must be numeric")
        if not math.isfinite(score):
            raise InvalidSignalScoresError(f"score for {frame_id!r} must be finite")


def _validate_pool(eligible_pool: Sequence[str]) -> None:
    if (
        eligible_pool is None
        or not isinstance(eligible_pool, Sequence)
        or isinstance(eligible_pool, str | bytes)
    ):
        raise InvalidRankingPoolError("eligible_pool must be a sequence of frame_id strings")
    if not eligible_pool:
        raise InvalidRankingPoolError("eligible_pool must not be empty")
    for frame_id in eligible_pool:
        if not isinstance(frame_id, str) or not frame_id.strip():
            raise InvalidRankingPoolError("every eligible_pool entry must be a non-empty string")


def _validate_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise InvalidRankingConfigError("seed must be a non-negative integer")
