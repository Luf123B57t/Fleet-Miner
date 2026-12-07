"""Evaluation-only five-strategy comparison over the hybrid selection seam."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from fleet_miner.application.ports import SelectionConfigCommand
from fleet_miner.domain.errors import FleetMinerError
from fleet_miner.domain.models import ScoreComponent, UncertaintyResult
from fleet_miner.selection.hybrid import HybridSelectionBatch, HybridSelectionEngine, SelectionCandidate


class EvaluationComparisonError(FleetMinerError):
    """Raised when a five-strategy comparison is not apples-to-apples."""


STRATEGY_NAMES = ("Random", "U-only", "N-only", "R-only", "Hybrid")


@dataclass(frozen=True, slots=True)
class EvaluationContext:
    """One immutable context shared by every strategy in a comparison."""

    candidates: tuple[SelectionCandidate, ...]
    selection_config: SelectionConfigCommand
    constraints_id: str
    seed: int
    task: str | None = None
    dataset_id: str | None = None
    calibration_split_id: str | None = None
    evaluation_split_id: str | None = None
    calibration_frame_ids: frozenset[str] = frozenset()
    evaluation_frame_ids: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.candidates:
            raise EvaluationComparisonError("candidates must not be empty")
        if self.selection_config.top_k <= 0:
            raise EvaluationComparisonError("top_k must be positive")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise EvaluationComparisonError("seed must be a non-negative integer")
        if not self.constraints_id.strip():
            raise EvaluationComparisonError("constraints_id must not be empty")
        ids = tuple(candidate.frame.frame_id for candidate in self.candidates)
        if len(ids) != len(set(ids)):
            raise EvaluationComparisonError("candidates must have unique frame ids")
        if any(candidate.embedding is None for candidate in self.candidates):
            raise EvaluationComparisonError(
                "five-strategy comparison requires one common embedding-eligible pool"
            )
        overlap = self.calibration_frame_ids & self.evaluation_frame_ids
        if overlap:
            raise EvaluationComparisonError(
                "calibration and evaluation splits overlap: " + ", ".join(sorted(overlap))
            )
        if (
            self.calibration_split_id is not None
            and self.evaluation_split_id is not None
            and self.calibration_split_id == self.evaluation_split_id
        ):
            raise EvaluationComparisonError("calibration and evaluation split identities must differ")

    @property
    def eligible_frame_ids(self) -> tuple[str, ...]:
        return tuple(candidate.frame.frame_id for candidate in self.candidates)

    @property
    def candidate_multiplier(self) -> float:
        return float(self.selection_config.constraints.candidate_multiplier)

    @property
    def candidate_budget(self) -> int:
        return min(
            len(self.candidates),
            math.ceil(self.selection_config.top_k * self.candidate_multiplier),
        )


@dataclass(frozen=True, slots=True)
class StrategyResult:
    strategy: str
    selection: HybridSelectionBatch
    selected_frame_ids: tuple[str, ...]
    requested_k: int
    produced_k: int
    seed: int | None
    candidate_multiplier: float
    candidate_budget: int
    constraints_id: str
    calibration_split_id: str | None
    evaluation_split_id: str | None


@dataclass(frozen=True, slots=True)
class BatchComparisonResult:
    context: EvaluationContext
    results: tuple[StrategyResult, ...]

    def __post_init__(self) -> None:
        names = tuple(result.strategy for result in self.results)
        if names != STRATEGY_NAMES:
            raise EvaluationComparisonError(
                f"comparison must contain strategies in order {STRATEGY_NAMES}"
            )


class StrategyComparisonRunner:
    """Run five ranking policies through the same hybrid refinement path."""

    def __init__(self, engine: HybridSelectionEngine | None = None) -> None:
        self._engine = engine or HybridSelectionEngine()

    def compare(self, context: EvaluationContext) -> BatchComparisonResult:
        config = context.selection_config
        hybrid = self._engine.select(context.candidates, config)
        results = [
            self._result("Random", self._refine(context, self._random_order(context)), context),
            self._result("U-only", self._refine(context, self._signal_order(context, "U")), context),
            self._result("N-only", self._refine(context, self._signal_order(context, "N")), context),
            self._result("R-only", self._refine(context, self._signal_order(context, "R")), context),
            self._result("Hybrid", hybrid, context),
        ]
        return BatchComparisonResult(context=context, results=tuple(results))

    def _refine(
        self,
        context: EvaluationContext,
        ranked_frame_ids: tuple[str, ...],
    ) -> HybridSelectionBatch:
        return self._engine.refine_ranked(
            context.candidates,
            context.selection_config,
            ranked_frame_ids,
        )

    @staticmethod
    def _random_order(context: EvaluationContext) -> tuple[str, ...]:
        ordered = sorted(context.eligible_frame_ids)
        random.Random(context.seed).shuffle(ordered)
        return tuple(ordered)

    @staticmethod
    def _signal_order(context: EvaluationContext, signal: str) -> tuple[str, ...]:
        scored = [(candidate.frame.frame_id, _signal_value(candidate, signal)) for candidate in context.candidates]
        return tuple(frame_id for frame_id, _ in sorted(scored, key=lambda item: (-item[1], item[0])))

    @staticmethod
    def _result(
        strategy: str,
        selection: HybridSelectionBatch,
        context: EvaluationContext,
    ) -> StrategyResult:
        selected = selection.selected_frame_ids
        return StrategyResult(
            strategy=strategy,
            selection=selection,
            selected_frame_ids=selected,
            requested_k=context.selection_config.top_k,
            produced_k=len(selected),
            seed=context.seed,
            candidate_multiplier=context.candidate_multiplier,
            candidate_budget=context.candidate_budget,
            constraints_id=context.constraints_id,
            calibration_split_id=context.calibration_split_id,
            evaluation_split_id=context.evaluation_split_id,
        )


def _signal_value(candidate: SelectionCandidate, signal: str) -> float:
    if signal == "U":
        uncertainty = candidate.uncertainty
        if not isinstance(uncertainty, UncertaintyResult):
            raise EvaluationComparisonError("U-only requires canonical uncertainty results")
        value = uncertainty.frame_score_normalized
    else:
        component: ScoreComponent | None = {
            "N": candidate.novelty,
            "R": candidate.rarity,
        }.get(signal)
        value = component.normalized if component is not None else None
    if value is None or not math.isfinite(float(value)):
        raise EvaluationComparisonError(f"{signal}-only requires a finite normalized score")
    return float(value)
