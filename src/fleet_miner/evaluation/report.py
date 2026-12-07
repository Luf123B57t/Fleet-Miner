"""Evaluation report construction.

Responsibility: format a report from already computed evaluation results.

Inputs / outputs: evaluation result/metadata in; report content or existing
EvaluationReportSnapshot-compatible output out. It must not rerun models.

Allowed dependencies: evaluation/domain/application contracts and formatting.
Forbidden dependencies: detector, encoder, selection execution, UI transports,
direct SQLite, and production run-state mutation.

Retain artifact-friendly report seams for future delivery adapters.

This module only assembles an :class:`EvaluationReportSnapshot` out of
:class:`~fleet_miner.application.ports.StrategyMetricSnapshot` rows that
``evaluation.metrics.compare_metric`` already produced. It performs no
scoring itself.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from fleet_miner.application.ports import (
    ComparisonSnapshot,
    EvaluationReportSnapshot,
    GoNoGoDecision,
    StrategyMetricSnapshot,
)
from fleet_miner.domain.errors import FleetMinerError
from fleet_miner.evaluation.metrics import METRIC_DEFINITION_VERSION

# Chosen as the "north star" row when present; falls back to the first metric
# with a computed relative_improvement otherwise. PoC constant — revisit once
# a single MVP north-star metric is agreed with the team.
DEFAULT_NORTH_STAR_METRIC = "error_yield_at_k"


class ReportError(FleetMinerError):
    """Base error for evaluation report construction failures."""


class InvalidReportInputError(ReportError):
    """Raised when report inputs are missing or inconsistent."""


def build_evaluation_report(
    *,
    report_id: str,
    run_id: str,
    batch_id: str,
    comparison: ComparisonSnapshot,
    metrics: Sequence[StrategyMetricSnapshot],
    runtime_seconds: float,
    created_at: datetime,
    north_star_metric: str = DEFAULT_NORTH_STAR_METRIC,
    metric_definition_version: str = METRIC_DEFINITION_VERSION,
) -> EvaluationReportSnapshot:
    """Assemble the Hybrid-vs-Random evaluation report.

    ``comparison`` must already state whether Hybrid and every random draw
    shared the same quality-filtered pool, Top-K, and constraints (that is
    the "no silent apples-to-oranges comparison" guardrail from the dossier);
    this function does not re-derive it.
    """
    _validate_inputs(
        report_id=report_id,
        run_id=run_id,
        batch_id=batch_id,
        metrics=metrics,
        runtime_seconds=runtime_seconds,
    )

    decision, decision_reasons = _decide(comparison=comparison, metrics=metrics)
    north_star_value = _north_star_value(metrics, north_star_metric)

    return EvaluationReportSnapshot(
        report_id=report_id,
        run_id=run_id,
        batch_id=batch_id,
        comparison=comparison,
        metrics=tuple(metrics),
        north_star_value=north_star_value,
        decision=decision,
        runtime_seconds=runtime_seconds,
        created_at=created_at,
        decision_reasons=decision_reasons,
        metric_definition_version=metric_definition_version,
    )


def _validate_inputs(
    *,
    report_id: str,
    run_id: str,
    batch_id: str,
    metrics: Sequence[StrategyMetricSnapshot],
    runtime_seconds: float,
) -> None:
    for name, value in (("report_id", report_id), ("run_id", run_id), ("batch_id", batch_id)):
        if not isinstance(value, str) or not value.strip():
            raise InvalidReportInputError(f"{name} must be a non-empty string")
    if not metrics:
        raise InvalidReportInputError("metrics must not be empty")
    if runtime_seconds < 0:
        raise InvalidReportInputError("runtime_seconds must be non-negative")


def _decide(
    *,
    comparison: ComparisonSnapshot,
    metrics: Sequence[StrategyMetricSnapshot],
) -> tuple[GoNoGoDecision, tuple[str, ...]]:
    """Deterministic PoC decision rule; must be revisited before production use.

    - Comparison is not apples-to-apples (pool/Top-K/constraints differ) ->
      PIVOT: the numbers below cannot be trusted either way.
    - No metric has a computed ``threshold_met`` -> PIVOT: not enough signal.
    - Every evaluated metric met its threshold -> GO.
    - At least one, but not all, evaluated metrics met their threshold ->
      GO_CONDITIONAL.
    - No evaluated metric met its threshold -> NO_GO.
    """
    if not (
        comparison.same_quality_filtered_pool
        and comparison.same_top_k
        and comparison.same_constraints
    ):
        return "PIVOT", ("comparison_not_apples_to_apples",)

    evaluated = [m for m in metrics if m.threshold_met is not None]
    if not evaluated:
        return "PIVOT", ("no_metric_threshold_evaluated",)

    met = [m for m in evaluated if m.threshold_met]
    if len(met) == len(evaluated):
        return "GO", tuple(f"{m.metric}_threshold_met" for m in evaluated)
    if met:
        unmet = [m for m in evaluated if not m.threshold_met]
        return "GO_CONDITIONAL", tuple(f"{m.metric}_threshold_unmet" for m in unmet)
    return "NO_GO", tuple(f"{m.metric}_threshold_unmet" for m in evaluated)


def _north_star_value(
    metrics: Sequence[StrategyMetricSnapshot],
    north_star_metric: str,
) -> float | None:
    for row in metrics:
        if row.metric == north_star_metric:
            return row.hybrid_value
    for row in metrics:
        if row.relative_improvement is not None:
            return row.hybrid_value
    return None

