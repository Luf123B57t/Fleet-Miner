"""Deterministic uniform Random baseline over production candidates."""

from __future__ import annotations

import random
from collections.abc import Sequence

from fleet_miner.application.ports import SelectionConfigCommand
from fleet_miner.domain.enums import SelectionReasonCode, SelectionStatus, SelectionStrategy
from fleet_miner.domain.errors import ConfigurationError
from fleet_miner.domain.models import FrameRecord, SelectionResult
from fleet_miner.selection.hybrid import (
    ComponentTrace,
    HybridDecision,
    HybridSelectionBatch,
    InvalidSelectionCandidateError,
    SelectionCandidate,
)
from fleet_miner.selection.progress import SelectionProgressCallback, SelectionProgressEvent


class RandomSelectionConfigurationError(ConfigurationError):
    """Raised when the Random baseline cannot honor its explicit configuration."""


def validate_random_selection_config(config: SelectionConfigCommand) -> None:
    if not isinstance(config, SelectionConfigCommand):
        raise RandomSelectionConfigurationError("config must use SelectionConfigCommand")
    if config.strategy is not SelectionStrategy.RANDOM:
        raise RandomSelectionConfigurationError("Random selection requires the RANDOM strategy")
    if isinstance(config.top_k, bool) or not isinstance(config.top_k, int) or config.top_k <= 0:
        raise RandomSelectionConfigurationError("top_k must be a positive integer")
    if isinstance(config.seed, bool) or not isinstance(config.seed, int) or config.seed < 0:
        raise RandomSelectionConfigurationError("seed must be a non-negative integer")


class RandomSelectionEngine:
    """Uniform seeded sampling without replacement or Hybrid refinement.

    Random samples from the same quality-eligible candidate pool as other
    production strategies. Only the selection policy differs.
    """

    def select(
        self,
        candidates: Sequence[SelectionCandidate],
        config: SelectionConfigCommand,
        *,
        progress_callback: SelectionProgressCallback | None = None,
    ) -> HybridSelectionBatch:
        validate_random_selection_config(config)
        validated = self._validate_candidates(candidates)
        if config.top_k > len(validated):
            raise RandomSelectionConfigurationError(
                f"top_k ({config.top_k}) exceeds candidate pool size ({len(validated)})"
            )

        ordered = list(sorted(validated, key=lambda candidate: candidate.frame.frame_id))
        random.Random(config.seed).shuffle(ordered)
        if progress_callback is not None:
            progress_callback(SelectionProgressEvent(
                "selection_random_draw", len(ordered), len(ordered), config.top_k, config.top_k,
            ))
        position_by_id = {
            candidate.frame.frame_id: position
            for position, candidate in enumerate(ordered, start=1)
        }
        selected_ids = {candidate.frame.frame_id for candidate in ordered[: config.top_k]}
        decisions = []
        for completed, candidate in enumerate(sorted(validated, key=lambda item: item.frame.frame_id), start=1):
            decisions.append(self._decision(
                candidate,
                position=position_by_id[candidate.frame.frame_id],
                pool_size=len(ordered),
                selected=candidate.frame.frame_id in selected_ids,
            ))
            if progress_callback is not None:
                progress_callback(SelectionProgressEvent(
                    "selection_finalize", completed, len(ordered), config.top_k, config.top_k, candidate.frame.frame_id,
                ))
        return HybridSelectionBatch(
            config_version=config.config_version,
            seed=config.seed,
            requested_top_k=config.top_k,
            decisions=tuple(decisions),
        )

    @staticmethod
    def _validate_candidates(candidates: Sequence[SelectionCandidate]) -> tuple[SelectionCandidate, ...]:
        if not isinstance(candidates, Sequence) or isinstance(candidates, str | bytes):
            raise InvalidSelectionCandidateError("candidates must be a sequence of SelectionCandidate")
        dataset_id: str | None = None
        seen_ids: set[str] = set()
        validated: list[SelectionCandidate] = []
        for candidate in candidates:
            if not isinstance(candidate, SelectionCandidate):
                raise InvalidSelectionCandidateError("candidates must use SelectionCandidate")
            if not isinstance(candidate.frame, FrameRecord):
                raise InvalidSelectionCandidateError("candidate frame must use domain.models.FrameRecord")
            frame = candidate.frame
            if not frame.frame_id.strip() or not frame.dataset_id.strip():
                raise InvalidSelectionCandidateError("candidate dataset_id and frame_id must be non-empty")
            if frame.frame_id in seen_ids:
                raise InvalidSelectionCandidateError(f"duplicate frame_id '{frame.frame_id}'")
            if dataset_id is not None and dataset_id != frame.dataset_id:
                raise InvalidSelectionCandidateError("all selection candidates must belong to one dataset")
            dataset_id = frame.dataset_id
            seen_ids.add(frame.frame_id)
            validated.append(candidate)
        return tuple(validated)

    @staticmethod
    def _decision(
        candidate: SelectionCandidate, *, position: int, pool_size: int, selected: bool
    ) -> HybridDecision:
        return HybridDecision(
            frame_id=candidate.frame.frame_id,
            components=ComponentTrace(
                uncertainty=None, novelty=None, rarity=None, quality=None,
                uncertainty_contribution=None, novelty_contribution=None,
                rarity_contribution=None, quality_contribution=None,
            ),
            base_priority_score=0.0,
            diversity_score=None,
            considered=True,
            diagnostic_reason=None if selected else "random_not_drawn",
            selection=SelectionResult(
                status=SelectionStatus.SELECTED if selected else SelectionStatus.NOT_SELECTED,
                selected=selected,
                rank=position if selected else None,
                preselection_rank=position,
                preselection_pool_size=pool_size,
                final_score=None,
                diversity_score=None,
                rare_case_used=False,
                selection_route="RANDOM_UNIFORM",
                reason_codes=[SelectionReasonCode.RANDOM_BASELINE] if selected else [],
            ),
        )
