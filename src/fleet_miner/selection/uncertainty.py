"""Uncertainty acquisition: Model Risk candidate generation plus shared refinement."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace

from fleet_miner.application.ports import SelectionConfigCommand
from fleet_miner.domain.enums import SelectionStrategy, UncertaintyStatus
from fleet_miner.scoring.guide_like import GuideLikeScore
from fleet_miner.selection.hybrid import (
    HybridConfigurationError,
    HybridSelectionBatch,
    HybridSelectionEngine,
    SelectionCandidate,
    validate_hybrid_selection_config,
)
from fleet_miner.selection.progress import SelectionProgressCallback


def validate_uncertainty_selection_config(config: SelectionConfigCommand) -> None:
    if config.strategy is not SelectionStrategy.UNCERTAINTY:
        raise HybridConfigurationError("Uncertainty selection requires the UNCERTAINTY strategy")
    weights = config.weights
    if (weights.uncertainty, weights.novelty, weights.rarity, weights.quality) != (1, 0, 0, 0):
        raise HybridConfigurationError("UNCERTAINTY requires canonical weights U=1, N=R=Quality=0")
    validate_hybrid_selection_config(replace(config, strategy=SelectionStrategy.HYBRID))


class UncertaintySelectionEngine:
    """Keep Model Risk U distinct from LIUS class-gap GUIDE-like rescue evidence."""

    def __init__(self, refiner: HybridSelectionEngine | None = None) -> None:
        self._refiner = refiner or HybridSelectionEngine()

    def select(
        self,
        candidates: Sequence[SelectionCandidate],
        config: SelectionConfigCommand,
        guide_like_by_id: Mapping[str, GuideLikeScore],
        rescue_frame_ids: frozenset[str],
        *,
        progress_callback: SelectionProgressCallback | None = None,
    ) -> HybridSelectionBatch:
        validate_uncertainty_selection_config(config)
        by_id = {candidate.frame.frame_id: candidate for candidate in candidates}
        if set(guide_like_by_id).intersection(by_id):
            valid = sorted(
                (candidate for candidate in candidates if candidate.frame.frame_id not in rescue_frame_ids and _numeric_u(candidate) is not None),
                key=lambda candidate: (-_numeric_u(candidate), candidate.frame.frame_id),
            )
            rescue = sorted(
                (candidate for candidate in candidates if candidate.frame.frame_id in rescue_frame_ids),
                key=lambda candidate: (-guide_like_by_id[candidate.frame.frame_id].normalized_score, candidate.frame.frame_id),
            )
            limit = math.ceil(config.top_k * config.constraints.candidate_multiplier)
            pool = {candidate.frame.frame_id: candidate for candidate in (*valid[:limit], *rescue[:limit])}
            ranked = sorted(
                pool.values(),
                key=lambda candidate: (
                    -guide_like_by_id[candidate.frame.frame_id].normalized_score,
                    -(_numeric_u(candidate) if _numeric_u(candidate) is not None else -1),
                    candidate.frame.frame_id,
                ),
            )
            refined_config = replace(
                config,
                strategy=SelectionStrategy.HYBRID,
                constraints=replace(
                    config.constraints,
                    candidate_multiplier=max(config.constraints.candidate_multiplier, 2.0),
                ),
            )
            return self._refiner.refine_ranked(
                tuple(ranked),
                refined_config,
                tuple(candidate.frame.frame_id for candidate in ranked),
                allowed_lius_guide_rescue_frame_ids=frozenset(rescue_frame_ids.intersection(pool)),
                progress_callback=progress_callback,
            )
        ranked = sorted(
            candidates,
            key=lambda candidate: (
                -(_numeric_u(candidate) if _numeric_u(candidate) is not None else -1),
                candidate.frame.frame_id,
            ),
        )
        return self._refiner.refine_ranked(
            tuple(ranked),
            replace(config, strategy=SelectionStrategy.HYBRID),
            tuple(candidate.frame.frame_id for candidate in ranked),
            progress_callback=progress_callback,
        )


def _numeric_u(candidate: SelectionCandidate) -> float | None:
    result = candidate.uncertainty
    if result is None or result.status is not UncertaintyStatus.OK:
        return None
    return result.frame_score_normalized
