"""Read-only comparisons of a persisted Random baseline against production policies."""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from fleet_miner.application.orchestrator import (
    OrchestrationStage,
    PipelineContext,
    RunCheckpointRepository,
)
from fleet_miner.application.ports import (
    SelectionConstraintsCommand,
    SelectionWeightsCommand,
    SoftQuotaConfigCommand,
)
from fleet_miner.application.production_services import (
    ProductionFrameScore,
    ProductionScoringResult,
    ProductionSelectionService,
)
from fleet_miner.domain.enums import RunStatus, SelectionStrategy, UncertaintyStatus
from fleet_miner.selection.hybrid import HybridSelectionBatch


class SelectionComparisonError(RuntimeError):
    """Base error for the ephemeral selection comparison."""


class SelectionComparisonUnavailableError(SelectionComparisonError):
    """The requested comparison cannot be performed fairly from persisted data."""


@dataclass(frozen=True, slots=True)
class StrategyMetricValue:
    baseline: float | None
    target: float | None
    delta: float | None
    baseline_available: int = 0
    target_available: int = 0


@dataclass(frozen=True, slots=True)
class SignalComparison:
    signal: str
    baseline_mean: float | None
    target_mean: float | None
    baseline_available: int
    target_available: int


@dataclass(frozen=True, slots=True)
class DistributionSummary:
    count: int
    minimum: float | None
    q1: float | None
    median: float | None
    q3: float | None
    maximum: float | None


@dataclass(frozen=True, slots=True)
class HighValueCapture:
    signal: str
    available: bool
    top_fraction: float
    high_value_count: int
    baseline_capture_count: int
    baseline_capture_rate: float | None
    target_capture_count: int
    target_capture_rate: float | None


@dataclass(frozen=True, slots=True)
class OverlapSummary:
    baseline_only_count: int
    shared_count: int
    target_only_count: int
    jaccard: float
    baseline_only_ids: tuple[str, ...]
    shared_ids: tuple[str, ...]
    target_only_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SelectionComparisonResult:
    run_id: str
    baseline_strategy: SelectionStrategy
    target_strategy: SelectionStrategy
    top_k: int
    candidate_pool_size: int
    signals: tuple[SignalComparison, ...]
    posthoc_batch_value: StrategyMetricValue
    value_distribution_baseline: DistributionSummary
    value_distribution_target: DistributionSummary
    high_value_capture: tuple[HighValueCapture, ...]
    diversity: StrategyMetricValue
    overlap: OverlapSummary
    model_risk_distribution_baseline: DistributionSummary | None
    model_risk_distribution_target: DistributionSummary | None
    posthoc_value_is_selection_objective_for_target: bool
    reused: Mapping[str, bool]
    rerun: tuple[str, ...]


class SelectionComparisonService:
    """Rerun only a target production selection policy over checkpoint scoring."""

    def __init__(
        self,
        checkpoints: RunCheckpointRepository,
        selection_service: ProductionSelectionService | None = None,
    ) -> None:
        self._checkpoints = checkpoints
        self._selection = selection_service or ProductionSelectionService()

    def compare(
        self, run_id: str, target_strategy: SelectionStrategy
    ) -> SelectionComparisonResult:
        if target_strategy not in {SelectionStrategy.HYBRID, SelectionStrategy.UNCERTAINTY}:
            raise SelectionComparisonError("Compare chỉ hỗ trợ target Hybrid hoặc Uncertainty.")
        checkpoint = self._checkpoints.get(run_id)
        if checkpoint.state is not RunStatus.COMPLETED:
            raise SelectionComparisonUnavailableError("Compare chỉ khả dụng khi lượt chạy Random đã hoàn tất.")
        if checkpoint.command.selection.strategy is not SelectionStrategy.RANDOM:
            raise SelectionComparisonUnavailableError(
                "Comparison hiện chỉ khả dụng cho lượt chạy Random baseline."
            )
        scoring = checkpoint.stage_data.get(OrchestrationStage.SCORING)
        if not isinstance(scoring, ProductionScoringResult):
            raise SelectionComparisonUnavailableError(
                "Không thể chạy Compare vì lượt chạy này không còn checkpoint scoring đầy đủ để tái sử dụng."
            )
        original = checkpoint.stage_data.get(OrchestrationStage.SELECTION)
        baseline_batch = original.get("selection") if isinstance(original, Mapping) else None
        if not isinstance(baseline_batch, HybridSelectionBatch):
            raise SelectionComparisonUnavailableError(
                "Không thể chạy Compare vì Random selection gốc không còn khả dụng."
            )

        by_id = self._candidate_index(scoring.frames)
        candidate_ids = frozenset(by_id)
        baseline_ids = self._selected_ids(baseline_batch, candidate_ids, "Random baseline")
        top_k = checkpoint.command.selection.top_k
        if len(baseline_ids) != top_k:
            raise SelectionComparisonUnavailableError(
                "Random baseline không có đủ cùng số lượng K để so sánh công bằng."
            )
        target_selection = self._target_selection(checkpoint.command.selection, target_strategy)
        comparison_command = replace(checkpoint.command, selection=target_selection)
        context = PipelineContext(
            run_id=run_id,
            command=comparison_command,
            perception=None,
            completed={OrchestrationStage.SCORING: scoring},
            progress=None,
        )
        target_result = self._selection(context, scoring)
        target_batch = target_result.get("selection") if isinstance(target_result, Mapping) else None
        if not isinstance(target_batch, HybridSelectionBatch):
            raise SelectionComparisonUnavailableError("Target strategy không trả về selection batch hợp lệ.")
        target_ids = self._selected_ids(target_batch, candidate_ids, target_strategy.value)
        if len(target_ids) != top_k:
            raise SelectionComparisonUnavailableError(
                "Strategy được chọn không tạo đủ cùng số lượng K, nên không thể so sánh công bằng với Random baseline."
            )

        signal_values = {
            signal: {frame_id: self._signal(score, signal) for frame_id, score in by_id.items()}
            for signal in ("U", "N", "R")
        }
        signals = tuple(
            self._signal_comparison(signal, values, baseline_ids, target_ids)
            for signal, values in signal_values.items()
        )
        posthoc_values = {
            frame_id: self._posthoc_value(score, checkpoint.command.selection.weights)
            for frame_id, score in by_id.items()
        }
        baseline_posthoc = self._selected_values(posthoc_values, baseline_ids)
        target_posthoc = self._selected_values(posthoc_values, target_ids)
        posthoc_metric = self._metric(baseline_posthoc, target_posthoc)
        baseline_u = self._selected_values(signal_values["U"], baseline_ids)
        target_u = self._selected_values(signal_values["U"], target_ids)
        return SelectionComparisonResult(
            run_id=run_id,
            baseline_strategy=SelectionStrategy.RANDOM,
            target_strategy=target_strategy,
            top_k=top_k,
            candidate_pool_size=len(by_id),
            signals=signals,
            posthoc_batch_value=posthoc_metric,
            value_distribution_baseline=self._distribution(baseline_posthoc),
            value_distribution_target=self._distribution(target_posthoc),
            high_value_capture=tuple(
                self._high_value_capture(signal, values, baseline_ids, target_ids)
                for signal, values in signal_values.items()
            ),
            diversity=self._metric(
                self._diversity(by_id, baseline_ids), self._diversity(by_id, target_ids)
            ),
            overlap=self._overlap(baseline_ids, target_ids),
            model_risk_distribution_baseline=(self._distribution(baseline_u) if target_strategy is SelectionStrategy.UNCERTAINTY else None),
            model_risk_distribution_target=(self._distribution(target_u) if target_strategy is SelectionStrategy.UNCERTAINTY else None),
            posthoc_value_is_selection_objective_for_target=target_strategy is SelectionStrategy.HYBRID,
            reused={"candidate_pool": True, "perception": True, "embedding": True, "scoring": True},
            rerun=("selection", "comparison_metrics"),
        )

    @staticmethod
    def _target_selection(selection, target: SelectionStrategy):
        if target is SelectionStrategy.HYBRID:
            return replace(
                selection,
                strategy=target,
                config_version="hybrid-v1",
                weights=SelectionWeightsCommand(
                    uncertainty=0.5, novelty=0.3, rarity=0.2, quality=0.0,
                ),
                constraints=SelectionConstraintsCommand(
                    candidate_multiplier=3.0,
                    cosine_duplicate_threshold=0.98,
                    deterministic_fallback=True,
                    soft_quota=SoftQuotaConfigCommand(),
                ),
            )
        return replace(
            selection,
            strategy=target,
            config_version="uncertainty-v1",
            weights=SelectionWeightsCommand(uncertainty=1.0, novelty=0.0, rarity=0.0, quality=0.0),
        )

    @staticmethod
    def _candidate_index(frames: Sequence[ProductionFrameScore]) -> dict[str, ProductionFrameScore]:
        indexed = {item.frame.frame_id: item for item in frames}
        if len(indexed) != len(frames) or not indexed:
            raise SelectionComparisonUnavailableError("Candidate pool trong checkpoint không hợp lệ hoặc có frame bị trùng.")
        return indexed

    @staticmethod
    def _selected_ids(
        batch: HybridSelectionBatch, candidate_ids: frozenset[str], label: str
    ) -> tuple[str, ...]:
        selected = batch.selected_frame_ids
        if len(selected) != len(set(selected)) or not set(selected).issubset(candidate_ids):
            raise SelectionComparisonUnavailableError(f"{label} chứa frame ngoài candidate pool.")
        return selected

    @staticmethod
    def _signal(score: ProductionFrameScore, signal: str) -> float | None:
        value = (
            score.uncertainty.frame_score_normalized
            if signal == "U" and score.uncertainty.status is UncertaintyStatus.OK
            else score.novelty.normalized if signal == "N" and score.novelty is not None
            else score.rarity.normalized if signal == "R" and score.rarity is not None
            else None
        )
        if value is None:
            return None
        numeric = float(value)
        if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
            raise SelectionComparisonUnavailableError(f"Tín hiệu {signal} trong checkpoint không hợp lệ.")
        return numeric

    @staticmethod
    def _selected_values(values: Mapping[str, float | None], selected_ids: Sequence[str]) -> tuple[float, ...]:
        return tuple(value for frame_id in selected_ids if (value := values[frame_id]) is not None)

    def _signal_comparison(self, signal: str, values, baseline_ids, target_ids) -> SignalComparison:
        baseline = self._selected_values(values, baseline_ids)
        target = self._selected_values(values, target_ids)
        return SignalComparison(
            signal=signal,
            baseline_mean=self._mean(baseline), target_mean=self._mean(target),
            baseline_available=len(baseline), target_available=len(target),
        )

    @staticmethod
    def _posthoc_value(score: ProductionFrameScore, weights) -> float | None:
        terms = (
            (weights.uncertainty, SelectionComparisonService._signal(score, "U")),
            (weights.novelty, SelectionComparisonService._signal(score, "N")),
            (weights.rarity, SelectionComparisonService._signal(score, "R")),
        )
        available = tuple((float(weight), value) for weight, value in terms if weight > 0 and value is not None)
        denominator = sum(weight for weight, _ in available)
        return None if denominator == 0 else sum(weight * value for weight, value in available) / denominator

    @staticmethod
    def _mean(values: Sequence[float]) -> float | None:
        return None if not values else sum(values) / len(values)

    def _metric(self, baseline: Sequence[float], target: Sequence[float]) -> StrategyMetricValue:
        baseline_mean, target_mean = self._mean(baseline), self._mean(target)
        return StrategyMetricValue(
            baseline=baseline_mean, target=target_mean,
            delta=None if baseline_mean is None or target_mean is None else target_mean - baseline_mean,
            baseline_available=len(baseline), target_available=len(target),
        )

    @staticmethod
    def _distribution(values: Sequence[float]) -> DistributionSummary:
        if not values:
            return DistributionSummary(0, None, None, None, None, None)
        ordered = tuple(sorted(values))
        midpoint = len(ordered) // 2
        lower = ordered[:midpoint]
        upper = ordered[midpoint + (len(ordered) % 2):]
        return DistributionSummary(
            count=len(ordered), minimum=ordered[0], q1=float(statistics.median(lower or ordered)),
            median=float(statistics.median(ordered)), q3=float(statistics.median(upper or ordered)), maximum=ordered[-1],
        )

    def _high_value_capture(self, signal: str, values, baseline_ids, target_ids) -> HighValueCapture:
        ranked = sorted(((value, frame_id) for frame_id, value in values.items() if value is not None), key=lambda item: (-item[0], item[1]))
        if not ranked:
            return HighValueCapture(signal, False, 0.2, 0, 0, None, 0, None)
        high_count = max(1, math.ceil(len(ranked) * 0.2))
        high_ids = frozenset(frame_id for _, frame_id in ranked[:high_count])
        baseline_count = len(set(baseline_ids).intersection(high_ids))
        target_count = len(set(target_ids).intersection(high_ids))
        return HighValueCapture(signal, True, 0.2, high_count, baseline_count, baseline_count / high_count, target_count, target_count / high_count)

    @staticmethod
    def _diversity(by_id: Mapping[str, ProductionFrameScore], selected_ids: Sequence[str]) -> tuple[float, ...]:
        if len(selected_ids) < 2:
            return ()
        vectors = [tuple(float(value) for value in by_id[frame_id].embedding.vector) for frame_id in selected_ids]
        if not vectors or any(len(vector) != len(vectors[0]) or not vector or not all(math.isfinite(value) for value in vector) for vector in vectors):
            raise SelectionComparisonUnavailableError("Embedding trong checkpoint không hợp lệ để tính diversity.")
        distances = []
        for index, vector in enumerate(vectors):
            nearest = min(
                1.0 - min(1.0, max(-1.0, sum(left * right for left, right in zip(vector, other))))
                for other_index, other in enumerate(vectors) if other_index != index
            )
            distances.append(nearest)
        return tuple(distances)

    @staticmethod
    def _overlap(baseline_ids: Sequence[str], target_ids: Sequence[str]) -> OverlapSummary:
        baseline, target = set(baseline_ids), set(target_ids)
        baseline_only, shared, target_only = baseline - target, baseline & target, target - baseline
        return OverlapSummary(
            baseline_only_count=len(baseline_only), shared_count=len(shared), target_only_count=len(target_only),
            jaccard=len(shared) / len(baseline | target),
            baseline_only_ids=tuple(sorted(baseline_only)), shared_ids=tuple(sorted(shared)), target_only_ids=tuple(sorted(target_only)),
        )
