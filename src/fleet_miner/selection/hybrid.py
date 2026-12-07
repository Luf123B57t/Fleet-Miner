"""Deterministic candidate-first Hybrid Top-K selection."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Protocol, runtime_checkable

from fleet_miner.application.ports import (
    SelectionConfigCommand,
    SelectionConstraintsCommand,
    SelectionWeightsCommand,
    SoftQuotaConfigCommand,
    SoftQuotaContextCommand,
)
from fleet_miner.domain.enums import (
    SelectionStatus,
    SelectionStrategy,
    UncertaintyStatus,
)
from fleet_miner.domain.errors import ConfigurationError, FleetMinerError
from fleet_miner.domain.models import FrameRecord, ScoreComponent, SelectionResult, UncertaintyResult
from fleet_miner.inference.embedding import EmbeddingResult
from fleet_miner.selection.dedup import CosineDuplicateGuard, DedupDecision, DuplicateStatus
from fleet_miner.selection.diversity import (
    DiversityCandidate,
    ExactCosineCache,
    InvalidDiversityCandidateError,
    KCenterItem,
    deterministic_k_center,
    fill_fixed_k_from_cosine_suppressed,
    validate_diversity_candidates,
)
from fleet_miner.selection.progress import SelectionProgressCallback, SelectionProgressEvent
from fleet_miner.selection.reason_codes import selected_reason_codes
from fleet_miner.selection.soft_quota import (
    DeficitAwareClassClusterQuotaPolicy,
    SoftQuotaConfigurationError,
    SoftQuotaOutcome,
    SoftQuotaTrace,
)
from fleet_miner.selection.temporal import TemporalDecision, TemporalGuard, TemporalStatus

WEIGHT_SUM_TOLERANCE = 1e-6


class HybridSelectionError(FleetMinerError):
    """Base error for Hybrid Top-K selection."""


class HybridConfigurationError(ConfigurationError, HybridSelectionError):
    """Raised when hybrid selection cannot honor configuration exactly."""


class InvalidSelectionCandidateError(HybridSelectionError):
    """Raised when a candidate violates the canonical selection input contract."""


class MissingSelectionComponentError(InvalidSelectionCandidateError):
    """Raised when a positive-weight component has no canonical value."""


class UnsupportedSelectionComponentError(HybridConfigurationError):
    """Raised when configuration requests a component hybrid selection cannot source."""


@dataclass(frozen=True, slots=True)
class SelectionCandidate:
    """Pre-eligible canonical inputs; quality/privacy filtering belongs to the pipeline."""

    frame: FrameRecord
    embedding: EmbeddingResult | None = None
    uncertainty: UncertaintyResult | None = None
    novelty: ScoreComponent | None = None
    rarity: ScoreComponent | None = None


@runtime_checkable
class SoftQuotaPolicy(Protocol):
    """Reorder a hard-eligible diversity traversal without changing membership."""

    def prioritize(
        self,
        candidates: Sequence[SelectionCandidate],
        config: SoftQuotaConfigCommand,
        context: SoftQuotaContextCommand,
        target_k: int,
    ) -> SoftQuotaOutcome:
        """Return a hard-eligible permutation and auditable quota trace."""
        ...


@dataclass(frozen=True, slots=True)
class ComponentTrace:
    uncertainty: float | None
    novelty: float | None
    rarity: float | None
    quality: None
    uncertainty_contribution: float | None
    novelty_contribution: float | None
    rarity_contribution: float | None
    quality_contribution: None


@dataclass(frozen=True, slots=True)
class HybridDecision:
    frame_id: str
    components: ComponentTrace
    base_priority_score: float
    diversity_score: float | None
    considered: bool
    diagnostic_reason: str | None
    selection: SelectionResult


@dataclass(frozen=True, slots=True)
class HybridSelectionBatch:
    config_version: str
    seed: int
    requested_top_k: int
    decisions: tuple[HybridDecision, ...]
    warnings: tuple[str, ...] = ()
    soft_quota_trace: SoftQuotaTrace | None = None
    refinement_trace: RefinementTrace | None = None

    @property
    def selected_frame_ids(self) -> tuple[str, ...]:
        return tuple(
            decision.frame_id
            for decision in sorted(
                (item for item in self.decisions if item.selection.selected),
                key=lambda item: item.selection.rank or 0,
            )
        )


@dataclass(frozen=True, slots=True)
class _PreparedCandidate:
    candidate: SelectionCandidate
    components: ComponentTrace
    base_score: float


@dataclass(frozen=True, slots=True)
class _ConstraintOutcome:
    temporal: TemporalDecision
    dedup: DedupDecision | None


@dataclass(frozen=True, slots=True)
class RefinementTrace:
    """Audit counts for strict refinement and the Fixed-K cosine rescue."""

    candidate_count: int
    strict_dedup_unique_count: int
    cosine_suppressed_count: int
    strict_selected_count: int
    relaxed_dedup_fill_count: int
    final_selected_count: int
    remaining_shortfall: int
    cosine_duplicate_threshold: float
    deterministic_fallback: bool


class HybridSelectionEngine:
    """Run the v2 candidate-first selection flow over precomputed signals."""

    def __init__(self, soft_quota_policy: SoftQuotaPolicy | None = None) -> None:
        if soft_quota_policy is not None and not isinstance(soft_quota_policy, SoftQuotaPolicy):
            raise HybridConfigurationError("soft quota policy must implement SoftQuotaPolicy")
        self._soft_quota_policy: SoftQuotaPolicy = (
            soft_quota_policy or DeficitAwareClassClusterQuotaPolicy()
        )

    def select(
        self,
        candidates: Sequence[SelectionCandidate],
        config: SelectionConfigCommand,
        *,
        progress_callback: SelectionProgressCallback | None = None,
    ) -> HybridSelectionBatch:
        """Run canonical Hybrid ranking followed by shared refinement."""

        return self._select_with_ranking(
            candidates, config, ranked_frame_ids=None, allowed_lius_guide_rescue_frame_ids=frozenset(),
            progress_callback=progress_callback,
        )

    def refine_ranked(
        self,
        candidates: Sequence[SelectionCandidate],
        config: SelectionConfigCommand,
        ranked_frame_ids: Sequence[str],
        *,
        allowed_lius_guide_rescue_frame_ids: frozenset[str] = frozenset(),
        progress_callback: SelectionProgressCallback | None = None,
    ) -> HybridSelectionBatch:
        """Apply downstream refinement to an externally ranked pool.

        The caller supplies only the priority order. Candidate budgeting,
        temporal filtering, deduplication, diversity, soft quota and Fixed-K
        completion remain the canonical hybrid selection implementation.
        """

        return self._select_with_ranking(
            candidates,
            config,
            ranked_frame_ids=ranked_frame_ids,
            allowed_lius_guide_rescue_frame_ids=allowed_lius_guide_rescue_frame_ids,
            progress_callback=progress_callback,
        )

    def _select_with_ranking(
        self,
        candidates: Sequence[SelectionCandidate],
        config: SelectionConfigCommand,
        *,
        ranked_frame_ids: Sequence[str] | None,
        allowed_lius_guide_rescue_frame_ids: frozenset[str],
        progress_callback: SelectionProgressCallback | None,
    ) -> HybridSelectionBatch:
        self._validate_config(config)
        prepared = self._prepare_candidates(
            candidates, config.weights, allowed_lius_guide_rescue_frame_ids
        )
        if not prepared:
            if progress_callback is not None:
                progress_callback(SelectionProgressEvent("selection_ranking", 0, 0))
            return HybridSelectionBatch(
                config_version=config.config_version,
                seed=config.seed,
                requested_top_k=config.top_k,
                decisions=(),
                warnings=("empty_candidate_pool",),
            )

        by_id = {item.candidate.frame.frame_id: item for item in prepared}
        decisions: dict[str, HybridDecision] = {}
        embedding_candidates: list[DiversityCandidate] = []
        eligible_for_ranking: list[_PreparedCandidate] = []
        missing_embedding = False
        for item in prepared:
            frame = item.candidate.frame
            embedding = item.candidate.embedding
            if embedding is None:
                missing_embedding = True
                decisions[frame.frame_id] = HybridDecision(
                    frame_id=frame.frame_id,
                    components=item.components,
                    base_priority_score=item.base_score,
                    diversity_score=None,
                    considered=False,
                    diagnostic_reason="missing_embedding",
                    selection=SelectionResult(
                        status=SelectionStatus.REJECTED,
                        selected=False,
                        final_score=item.base_score,
                        rejection_reason="missing_embedding",
                    ),
                )
                continue
            self._validate_embedding_identity(frame, embedding)
            embedding_candidates.append(
                DiversityCandidate(frame_id=frame.frame_id, vector=embedding.vector)
            )
            eligible_for_ranking.append(item)

        try:
            validated_embeddings = validate_diversity_candidates(embedding_candidates)
        except InvalidDiversityCandidateError as exc:
            raise InvalidSelectionCandidateError(str(exc)) from exc
        self._validate_embedding_semantic_identity(eligible_for_ranking)
        diversity_by_id = {item.frame_id: item for item in validated_embeddings}
        if ranked_frame_ids is None:
            base_order = sorted(
                eligible_for_ranking,
                key=lambda item: (-item.base_score, item.candidate.frame.frame_id),
            )
        else:
            requested_order = tuple(ranked_frame_ids)
            eligible_by_id = {
                item.candidate.frame.frame_id: item for item in eligible_for_ranking
            }
            if len(requested_order) != len(set(requested_order)):
                raise InvalidSelectionCandidateError(
                    "ranked_frame_ids must not contain duplicates"
                )
            if set(requested_order) != set(eligible_by_id):
                raise InvalidSelectionCandidateError(
                    "ranked_frame_ids must cover exactly the embedding-eligible candidates"
                )
            base_order = tuple(eligible_by_id[frame_id] for frame_id in requested_order)

        if progress_callback is not None:
            progress_callback(SelectionProgressEvent(
                "selection_ranking", len(base_order), len(base_order), target_count=config.top_k,
            ))

        preselection_rank_by_id = {
            item.candidate.frame.frame_id: index + 1 for index, item in enumerate(base_order)
        }
        preselection_pool_size = len(base_order)

        shortlist_size = min(
            len(base_order),
            math.ceil(config.top_k * float(config.constraints.candidate_multiplier)),
        )
        temporal_guard = TemporalGuard(
            min_gap_seconds=config.constraints.min_temporal_gap_seconds,
            scene_cap=config.constraints.scene_cap,
        )
        cosine_cache = ExactCosineCache(values={}, frame_ids=tuple(item.frame_id for item in validated_embeddings))
        duplicate_guard = CosineDuplicateGuard(config.constraints.cosine_duplicate_threshold, cosine_cache=cosine_cache)
        accepted_ids: list[str] = []
        outcomes: dict[str, _ConstraintOutcome] = {}

        def report_constraints(completed: int, total: int, item: _PreparedCandidate | None = None) -> None:
            if progress_callback is not None:
                progress_callback(SelectionProgressEvent(
                    "selection_constraints", completed, total, len(accepted_ids), config.top_k,
                    None if item is None else item.candidate.frame.frame_id,
                ))

        def consume(item: _PreparedCandidate) -> None:
            frame = item.candidate.frame
            frame_id = frame.frame_id
            accepted_frames = tuple(by_id[accepted_id].candidate.frame for accepted_id in accepted_ids)
            temporal = temporal_guard.evaluate(frame, accepted_frames)
            if temporal.status is TemporalStatus.SUPPRESSED:
                outcomes[frame_id] = _ConstraintOutcome(temporal=temporal, dedup=None)
                return

            representatives = tuple(diversity_by_id[accepted_id] for accepted_id in accepted_ids)
            dedup = duplicate_guard.evaluate(diversity_by_id[frame_id], representatives)
            outcomes[frame_id] = _ConstraintOutcome(temporal=temporal, dedup=dedup)
            if dedup.status is DuplicateStatus.UNIQUE:
                accepted_ids.append(frame_id)

        report_constraints(0, shortlist_size)
        for completed, item in enumerate(base_order[:shortlist_size], start=1):
            consume(item)
            report_constraints(completed, shortlist_size, item)

        expanded = False
        if len(accepted_ids) < config.top_k and config.constraints.deterministic_fallback:
            report_constraints(shortlist_size, len(base_order))
            for offset, item in enumerate(base_order[shortlist_size:], start=1):
                expanded = True
                consume(item)
                report_constraints(shortlist_size + offset, len(base_order), item)
                if len(accepted_ids) >= config.top_k:
                    break

        if not accepted_ids and progress_callback is not None:
            progress_callback(SelectionProgressEvent("selection_diversity", 0, 0, 0, config.top_k))
        diversity_order = deterministic_k_center(
            tuple(diversity_by_id[frame_id] for frame_id in accepted_ids),
            initial_frame_id=accepted_ids[0] if accepted_ids else None,
            cosine_cache=cosine_cache,
            progress_callback=progress_callback,
        )
        diversity_by_selected_id = {item.frame_id: item for item in diversity_order}
        if progress_callback is not None:
            progress_callback(SelectionProgressEvent("selection_soft_quota", 0, 1, target_count=config.top_k))
        final_order_ids, soft_quota_trace = self._apply_soft_quota(
            diversity_order=diversity_order,
            by_id=by_id,
            quota_config=config.constraints.soft_quota,
            quota_context=config.constraints.soft_quota_context,
            top_k=config.top_k,
        )
        if progress_callback is not None:
            progress_callback(SelectionProgressEvent("selection_soft_quota", 1, 1, target_count=config.top_k))
        chosen_ids = final_order_ids[: config.top_k]
        strict_selected_count = len(chosen_ids)
        cosine_suppressed_ids = tuple(
            item.candidate.frame.frame_id
            for item in base_order
            if (outcome := outcomes.get(item.candidate.frame.frame_id)) is not None
            and outcome.dedup is not None
            and outcome.dedup.status is DuplicateStatus.SUPPRESSED
        )
        relaxed_fill = ()
        if (
            len(chosen_ids) < config.top_k
            and config.constraints.deterministic_fallback
            and cosine_suppressed_ids
        ):
            relaxed_fill = fill_fixed_k_from_cosine_suppressed(
                selected=tuple(diversity_by_id[frame_id] for frame_id in chosen_ids),
                suppressed=tuple(diversity_by_id[frame_id] for frame_id in cosine_suppressed_ids),
                top_k=config.top_k,
                upstream_rank_by_id=preselection_rank_by_id,
                cosine_cache=cosine_cache,
            ).rescued
            chosen_ids = (*chosen_ids, *(item.frame_id for item in relaxed_fill))
        selected_ids = set(chosen_ids)
        ranks = {frame_id: rank for rank, frame_id in enumerate(chosen_ids, start=1)}
        relaxed_ids = {item.frame_id for item in relaxed_fill}
        diversity_by_selected_id.update({item.frame_id: item for item in relaxed_fill})

        for completed, item in enumerate(prepared, start=1):
            frame_id = item.candidate.frame.frame_id
            if frame_id not in decisions:
                decisions[frame_id] = self._build_decision(
                    prepared=item,
                    outcome=outcomes.get(frame_id),
                    diversity=diversity_by_selected_id.get(frame_id),
                    selected=frame_id in selected_ids,
                    rank=ranks.get(frame_id),
                    temporal_enabled=temporal_guard.enabled,
                    selected_by_class_quota=(
                        soft_quota_trace is not None
                        and frame_id in soft_quota_trace.selected_by_class_quota
                    ),
                    selected_by_cluster_quota=(
                        soft_quota_trace is not None
                        and frame_id in soft_quota_trace.selected_by_cluster_quota
                    ),
                    preselection_rank=preselection_rank_by_id.get(frame_id),
                    preselection_pool_size=preselection_pool_size or None,
                    relaxed_cosine_rescue=frame_id in relaxed_ids,
                )
            if progress_callback is not None:
                progress_callback(SelectionProgressEvent(
                    "selection_finalize", completed, len(prepared), len(selected_ids), config.top_k, frame_id,
                ))

        warnings: list[str] = []
        if missing_embedding:
            warnings.append("missing_embeddings_excluded")
        if expanded:
            warnings.append("candidate_pool_expanded")
        if relaxed_fill:
            warnings.append("fixed_k_relaxed_cosine_dedup")
        if len(selected_ids) < config.top_k:
            warnings.append("eligible_pool_smaller_than_top_k")
        if base_order and not selected_ids:
            warnings.append("all_candidates_filtered")
        if not base_order:
            warnings.append("no_valid_embedding_candidates")

        return HybridSelectionBatch(
            config_version=config.config_version,
            seed=config.seed,
            requested_top_k=config.top_k,
            decisions=tuple(decisions[frame_id] for frame_id in sorted(decisions)),
            warnings=tuple(warnings),
            soft_quota_trace=soft_quota_trace,
            refinement_trace=RefinementTrace(
                candidate_count=len(base_order),
                strict_dedup_unique_count=len(accepted_ids),
                cosine_suppressed_count=len(cosine_suppressed_ids),
                strict_selected_count=strict_selected_count,
                relaxed_dedup_fill_count=len(relaxed_fill),
                final_selected_count=len(selected_ids),
                remaining_shortfall=max(0, config.top_k - len(selected_ids)),
                cosine_duplicate_threshold=duplicate_guard.threshold,
                deterministic_fallback=config.constraints.deterministic_fallback,
            ),
        )

    def _apply_soft_quota(
        self,
        *,
        diversity_order: Sequence[KCenterItem],
        by_id: Mapping[str, _PreparedCandidate],
        quota_config: SoftQuotaConfigCommand | None,
        quota_context: SoftQuotaContextCommand | None,
        top_k: int,
    ) -> tuple[tuple[str, ...], SoftQuotaTrace | None]:
        diversity_ids = tuple(item.frame_id for item in diversity_order)
        if quota_config is None:
            return diversity_ids, None
        if quota_context is None:
            raise HybridConfigurationError("soft quota configuration requires soft_quota_context")
        ordered_candidates = tuple(by_id[frame_id].candidate for frame_id in diversity_ids)
        try:
            result = self._soft_quota_policy.prioritize(
                ordered_candidates,
                quota_config,
                quota_context,
                top_k,
            )
        except SoftQuotaConfigurationError as exc:
            raise HybridConfigurationError(str(exc)) from exc
        if not isinstance(result, SoftQuotaOutcome):
            raise HybridConfigurationError("soft quota policy must return SoftQuotaOutcome")
        result_ids = tuple(result.ordered_frame_ids)
        if any(not isinstance(frame_id, str) for frame_id in result_ids):
            raise HybridConfigurationError("soft quota policy frame ids must be strings")
        if len(result_ids) != len(diversity_ids) or set(result_ids) != set(diversity_ids):
            raise HybridConfigurationError(
                "soft quota policy must return an exact duplicate-free permutation"
            )
        return result_ids, result.trace

    @staticmethod
    def _build_decision(
        *,
        prepared: _PreparedCandidate,
        outcome: _ConstraintOutcome | None,
        diversity: KCenterItem | None,
        selected: bool,
        rank: int | None,
        temporal_enabled: bool,
        selected_by_class_quota: bool,
        selected_by_cluster_quota: bool,
        preselection_rank: int | None,
        preselection_pool_size: int | None,
        relaxed_cosine_rescue: bool,
    ) -> HybridDecision:
        frame_id = prepared.candidate.frame.frame_id
        if outcome is None:
            return HybridDecision(
                frame_id=frame_id,
                components=prepared.components,
                base_priority_score=prepared.base_score,
                diversity_score=None,
                considered=False,
                diagnostic_reason="outside_candidate_budget",
                selection=SelectionResult(
                    status=SelectionStatus.NOT_SELECTED,
                    selected=False,
                    final_score=prepared.base_score,
                    preselection_rank=preselection_rank,
                    preselection_pool_size=preselection_pool_size,
                ),
            )
        if outcome.temporal.status is TemporalStatus.SUPPRESSED:
            return HybridDecision(
                frame_id=frame_id,
                components=prepared.components,
                base_priority_score=prepared.base_score,
                diversity_score=None,
                considered=True,
                diagnostic_reason=outcome.temporal.reason,
                selection=SelectionResult(
                    status=SelectionStatus.REJECTED,
                    selected=False,
                    final_score=prepared.base_score,
                    preselection_rank=preselection_rank,
                    preselection_pool_size=preselection_pool_size,
                    temporal_status=outcome.temporal.status.value,
                    representative_frame_id=outcome.temporal.representative_frame_id,
                    rejection_reason=outcome.temporal.reason,
                ),
            )
        if outcome.dedup is None:
            raise InvalidSelectionCandidateError("deduplication outcome is missing after temporal pass")
        if outcome.dedup.status is DuplicateStatus.SUPPRESSED and not relaxed_cosine_rescue:
            return HybridDecision(
                frame_id=frame_id,
                components=prepared.components,
                base_priority_score=prepared.base_score,
                diversity_score=None,
                considered=True,
                diagnostic_reason="cosine_duplicate",
                selection=SelectionResult(
                    status=SelectionStatus.REJECTED,
                    selected=False,
                    final_score=prepared.base_score,
                    preselection_rank=preselection_rank,
                    preselection_pool_size=preselection_pool_size,
                    duplicate_status=outcome.dedup.status.value,
                    duplicate_group=outcome.dedup.duplicate_group,
                    temporal_status=outcome.temporal.status.value,
                    representative_frame_id=outcome.dedup.representative_frame_id,
                    similarity_value=outcome.dedup.similarity,
                    rejection_reason="cosine_duplicate",
                ),
            )
        if diversity is None:
            raise InvalidSelectionCandidateError("diversity outcome is missing for an eligible candidate")
        if selected:
            reasons = selected_reason_codes(
                diversity_score=diversity.diversity_score,
                temporal_enabled=temporal_enabled,
                temporal_applicable=outcome.temporal.applicable,
                temporal_passed=outcome.temporal.status is TemporalStatus.PASSED,
                selected_by_class_quota=selected_by_class_quota,
                selected_by_cluster_quota=selected_by_cluster_quota,
            )
            return HybridDecision(
                frame_id=frame_id,
                components=prepared.components,
                base_priority_score=prepared.base_score,
                diversity_score=diversity.diversity_score,
                considered=True,
                diagnostic_reason=None,
                selection=SelectionResult(
                    status=SelectionStatus.SELECTED,
                    selected=True,
                    rank=rank,
                    preselection_rank=preselection_rank,
                    preselection_pool_size=preselection_pool_size,
                    final_score=prepared.base_score,
                    diversity_score=diversity.diversity_score,
                    reason_codes=list(reasons),
                    duplicate_status=outcome.dedup.status.value,
                    temporal_status=outcome.temporal.status.value,
                    duplicate_group=outcome.dedup.duplicate_group,
                    representative_frame_id=outcome.dedup.representative_frame_id,
                    similarity_value=outcome.dedup.similarity,
                    fallback_reason=(
                        "FIXED_K_RELAXED_COSINE_DEDUP" if relaxed_cosine_rescue else None
                    ),
                ),
            )
        return HybridDecision(
            frame_id=frame_id,
            components=prepared.components,
            base_priority_score=prepared.base_score,
            diversity_score=diversity.diversity_score,
            considered=True,
            diagnostic_reason="outside_top_k",
            selection=SelectionResult(
                status=SelectionStatus.NOT_SELECTED,
                selected=False,
                final_score=prepared.base_score,
                preselection_rank=preselection_rank,
                preselection_pool_size=preselection_pool_size,
                diversity_score=diversity.diversity_score,
                duplicate_status=outcome.dedup.status.value,
                temporal_status=outcome.temporal.status.value,
            ),
        )

    @classmethod
    def _prepare_candidates(
        cls,
        candidates: Sequence[SelectionCandidate],
        weights: SelectionWeightsCommand,
        allowed_lius_guide_rescue_frame_ids: frozenset[str] = frozenset(),
    ) -> tuple[_PreparedCandidate, ...]:
        prepared: list[_PreparedCandidate] = []
        seen_ids: set[str] = set()
        dataset_id: str | None = None
        for candidate in candidates:
            if not isinstance(candidate, SelectionCandidate):
                raise InvalidSelectionCandidateError("candidates must use SelectionCandidate")
            frame = candidate.frame
            if not isinstance(frame, FrameRecord):
                raise InvalidSelectionCandidateError("candidate frame must use domain.models.FrameRecord")
            if not frame.dataset_id.strip() or not frame.frame_id.strip():
                raise InvalidSelectionCandidateError("candidate dataset_id and frame_id must be non-empty")
            if dataset_id is None:
                dataset_id = frame.dataset_id
            elif frame.dataset_id != dataset_id:
                raise InvalidSelectionCandidateError("all selection candidates must belong to one dataset")
            if frame.frame_id in seen_ids:
                raise InvalidSelectionCandidateError(f"duplicate frame_id '{frame.frame_id}'")
            seen_ids.add(frame.frame_id)

            trace = cls._component_trace(
                candidate, weights, frame.frame_id in allowed_lius_guide_rescue_frame_ids
            )
            contributions = tuple(
                value
                for value in (
                    trace.uncertainty_contribution,
                    trace.novelty_contribution,
                    trace.rarity_contribution,
                )
                if value is not None
            )
            base_score = math.fsum(contributions)
            if not math.isfinite(base_score) or not 0 <= base_score <= 1:
                raise InvalidSelectionCandidateError(
                    "hybrid base score must be finite and between 0 and 1"
                )
            prepared.append(
                _PreparedCandidate(candidate=candidate, components=trace, base_score=base_score)
            )
        return tuple(prepared)

    @classmethod
    def _component_trace(
        cls,
        candidate: SelectionCandidate,
        weights: SelectionWeightsCommand,
        allow_missing_lius_guide_uncertainty: bool = False,
    ) -> ComponentTrace:
        frame_id = candidate.frame.frame_id
        uncertainty = cls._uncertainty_value(
            candidate.uncertainty,
            weights.uncertainty,
            frame_id,
            allow_missing_lius_guide_uncertainty,
        )
        novelty = cls._score_component_value("novelty", candidate.novelty, weights.novelty, frame_id)
        rarity = cls._score_component_value("rarity", candidate.rarity, weights.rarity, frame_id)
        return ComponentTrace(
            uncertainty=uncertainty,
            novelty=novelty,
            rarity=rarity,
            quality=None,
            uncertainty_contribution=_contribution(uncertainty, weights.uncertainty),
            novelty_contribution=_contribution(novelty, weights.novelty),
            rarity_contribution=_contribution(rarity, weights.rarity),
            quality_contribution=None,
        )

    @staticmethod
    def _uncertainty_value(
        result: UncertaintyResult | None,
        weight: float,
        frame_id: str,
        allow_missing_lius_guide_uncertainty: bool = False,
    ) -> float | None:
        if result is not None and not isinstance(result, UncertaintyResult):
            raise InvalidSelectionCandidateError(
                f"uncertainty for frame '{frame_id}' must use canonical UncertaintyResult"
            )
        available = (
            result is not None
            and result.status is UncertaintyStatus.OK
            and result.frame_score_normalized is not None
        )
        if result is not None and result.status is UncertaintyStatus.NO_DETECTION:
            if result.frame_score_raw is not None or result.frame_score_normalized is not None:
                raise MissingSelectionComponentError("NO_DETECTION uncertainty must not contain numeric scores")
            return None
        if weight > 0 and not available and not allow_missing_lius_guide_uncertainty:
            state = "absent" if result is None else result.status.value
            raise MissingSelectionComponentError(
                f"frame '{frame_id}' requires available uncertainty for positive uncertainty weight; "
                f"status={state}"
            )
        if not available:
            return None
        return _normalized_value("uncertainty", result.frame_score_normalized, frame_id)

    @staticmethod
    def _score_component_value(
        name: str,
        component: ScoreComponent | None,
        weight: float,
        frame_id: str,
    ) -> float | None:
        if component is not None and not isinstance(component, ScoreComponent):
            raise InvalidSelectionCandidateError(
                f"{name} for frame '{frame_id}' must use canonical ScoreComponent"
            )
        if component is None:
            if weight > 0:
                raise MissingSelectionComponentError(
                    f"frame '{frame_id}' requires available {name} for positive {name} weight"
                )
            return None
        return _normalized_value(name, component.normalized, frame_id)

    @staticmethod
    def _validate_embedding_identity(frame: FrameRecord, embedding: EmbeddingResult) -> None:
        if not isinstance(embedding, EmbeddingResult):
            raise InvalidSelectionCandidateError("embedding must use canonical EmbeddingResult")
        if embedding.dataset_id != frame.dataset_id or embedding.frame_id != frame.frame_id:
            raise InvalidSelectionCandidateError(
                f"embedding identity does not match frame '{frame.frame_id}'"
            )

    @staticmethod
    def _validate_embedding_semantic_identity(
        candidates: Sequence[_PreparedCandidate],
    ) -> None:
        identities = {
            (
                item.candidate.embedding.metadata.encoder_name,
                item.candidate.embedding.metadata.encoder_version,
                item.candidate.embedding.metadata.config_hash,
            )
            for item in candidates
            if item.candidate.embedding is not None
        }
        if len(identities) > 1:
            raise InvalidSelectionCandidateError(
                "all selection embeddings must share encoder name, version, and config hash"
            )

    def _validate_config(self, config: SelectionConfigCommand) -> None:
        validate_hybrid_selection_config(config)


def validate_hybrid_selection_config(config: SelectionConfigCommand, *, require_runtime_context: bool = True) -> None:
        if not isinstance(config, SelectionConfigCommand):
            raise HybridConfigurationError("config must use SelectionConfigCommand")
        if config.strategy is not SelectionStrategy.HYBRID:
            raise HybridConfigurationError("Hybrid selection only supports the HYBRID selection strategy")
        if isinstance(config.top_k, bool) or not isinstance(config.top_k, int) or config.top_k <= 0:
            raise HybridConfigurationError("top_k must be a positive integer")
        if isinstance(config.seed, bool) or not isinstance(config.seed, int) or config.seed < 0:
            raise HybridConfigurationError("seed must be a non-negative integer")
        if not isinstance(config.config_version, str) or not config.config_version.strip():
            raise HybridConfigurationError("config_version must be a non-empty string")
        if not isinstance(config.weights, SelectionWeightsCommand):
            raise HybridConfigurationError("weights must use SelectionWeightsCommand")
        if not isinstance(config.constraints, SelectionConstraintsCommand):
            raise HybridConfigurationError("constraints must use SelectionConstraintsCommand")

        weights = tuple(
            (name, getattr(config.weights, name))
            for name in ("uncertainty", "novelty", "rarity", "quality")
        )
        for name, value in weights:
            _validate_weight(name, value)
        if not math.isclose(
            math.fsum(value for _, value in weights),
            1.0,
            rel_tol=WEIGHT_SUM_TOLERANCE,
            abs_tol=WEIGHT_SUM_TOLERANCE,
        ):
            raise HybridConfigurationError("selection weights must sum to 1")
        if config.weights.quality > 0:
            raise UnsupportedSelectionComponentError(
                "quality_weight > 0 is unsupported because no canonical normalized quality scalar is available"
            )

        constraints = config.constraints
        _validate_finite_range(
            "candidate_multiplier",
            constraints.candidate_multiplier,
            minimum=1.0,
        )
        _validate_finite_range(
            "cosine_duplicate_threshold",
            constraints.cosine_duplicate_threshold,
            minimum=0.0,
            maximum=1.0,
        )
        if constraints.perceptual_hash_threshold is not None:
            raise HybridConfigurationError("perceptual hash deduplication is unsupported by the current hybrid selection engine")
        if constraints.soft_quota is not None and not isinstance(
            constraints.soft_quota, SoftQuotaConfigCommand
        ):
            raise HybridConfigurationError("soft_quota must use SoftQuotaConfigCommand")
        if constraints.soft_quota_context is not None and not isinstance(
            constraints.soft_quota_context, SoftQuotaContextCommand
        ):
            raise HybridConfigurationError("soft_quota_context must use SoftQuotaContextCommand")
        if require_runtime_context and constraints.soft_quota is not None and constraints.soft_quota_context is None:
            raise HybridConfigurationError("soft quota configuration requires soft_quota_context")
        if not isinstance(constraints.deterministic_fallback, bool):
            raise HybridConfigurationError("deterministic_fallback must be boolean")
        TemporalGuard(
            min_gap_seconds=constraints.min_temporal_gap_seconds,
            scene_cap=constraints.scene_cap,
        )


def validate_hybrid_selection_static_config(config: SelectionConfigCommand) -> None:
    validate_hybrid_selection_config(config, require_runtime_context=False)


def _contribution(value: float | None, weight: float) -> float | None:
    if value is None:
        return None
    return value * weight


def _normalized_value(name: str, value: object, frame_id: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InvalidSelectionCandidateError(f"{name} for frame '{frame_id}' must be numeric")
    normalized = float(value)
    if not math.isfinite(normalized) or not 0 <= normalized <= 1:
        raise InvalidSelectionCandidateError(
            f"{name} for frame '{frame_id}' must be finite and normalized to [0, 1]"
        )
    return normalized


def _validate_weight(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise HybridConfigurationError(f"{name} weight must be numeric")
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise HybridConfigurationError(f"{name} weight must be finite and between 0 and 1")


def _validate_finite_range(
    name: str,
    value: object,
    *,
    minimum: float,
    maximum: float | None = None,
) -> None:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise HybridConfigurationError(f"{name} must be numeric")
    number = float(value)
    if not math.isfinite(number) or number < minimum or (maximum is not None and number > maximum):
        limit = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise HybridConfigurationError(f"{name} must be finite and {limit}")
