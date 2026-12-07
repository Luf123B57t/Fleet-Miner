"""Evaluation report construction tests.

Validates GO/GO_CONDITIONAL/NO_GO/PIVOT decisions and report assembly from
already-computed StrategyMetricSnapshot rows; no model, network, or run-state
mutation involved.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from fleet_miner.application.ports import ComparisonSnapshot, StrategyMetricSnapshot
from fleet_miner.evaluation.report import InvalidReportInputError, build_evaluation_report

NOW = datetime(2026, 8, 11, 12, 0, tzinfo=timezone.utc)


def _comparable(**overrides: bool) -> ComparisonSnapshot:
    fields = {
        "same_quality_filtered_pool": True,
        "same_top_k": True,
        "same_constraints": True,
        "random_seeds": (11, 23, 37),
    }
    fields.update(overrides)
    return ComparisonSnapshot(**fields)


def _metric(name: str, *, threshold_met: bool | None) -> StrategyMetricSnapshot:
    return StrategyMetricSnapshot(
        metric=name,
        hybrid_value=0.6,
        random_mean=0.3,
        random_sd=0.05,
        relative_improvement=1.0,
        threshold_met=threshold_met,
    )


def test_go_when_every_evaluated_metric_meets_threshold() -> None:
    report = build_evaluation_report(
        report_id="r1",
        run_id="run-1",
        batch_id="batch-1",
        comparison=_comparable(),
        metrics=[_metric("error_yield_at_k", threshold_met=True), _metric("scene_coverage", threshold_met=True)],
        runtime_seconds=12.5,
        created_at=NOW,
    )
    assert report.decision == "GO"


def test_go_conditional_when_some_metrics_miss_threshold() -> None:
    report = build_evaluation_report(
        report_id="r1",
        run_id="run-1",
        batch_id="batch-1",
        comparison=_comparable(),
        metrics=[_metric("error_yield_at_k", threshold_met=True), _metric("scene_coverage", threshold_met=False)],
        runtime_seconds=12.5,
        created_at=NOW,
    )
    assert report.decision == "GO_CONDITIONAL"
    assert "scene_coverage_threshold_unmet" in report.decision_reasons


def test_no_go_when_no_evaluated_metric_meets_threshold() -> None:
    report = build_evaluation_report(
        report_id="r1",
        run_id="run-1",
        batch_id="batch-1",
        comparison=_comparable(),
        metrics=[_metric("error_yield_at_k", threshold_met=False)],
        runtime_seconds=12.5,
        created_at=NOW,
    )
    assert report.decision == "NO_GO"


def test_pivot_when_pool_or_constraints_are_not_comparable() -> None:
    report = build_evaluation_report(
        report_id="r1",
        run_id="run-1",
        batch_id="batch-1",
        comparison=_comparable(same_top_k=False),
        metrics=[_metric("error_yield_at_k", threshold_met=True)],
        runtime_seconds=12.5,
        created_at=NOW,
    )
    assert report.decision == "PIVOT"
    assert report.decision_reasons == ("comparison_not_apples_to_apples",)


def test_pivot_when_no_metric_has_a_threshold() -> None:
    report = build_evaluation_report(
        report_id="r1",
        run_id="run-1",
        batch_id="batch-1",
        comparison=_comparable(),
        metrics=[_metric("error_yield_at_k", threshold_met=None)],
        runtime_seconds=12.5,
        created_at=NOW,
    )
    assert report.decision == "PIVOT"


def test_north_star_value_defaults_to_error_yield_at_k() -> None:
    report = build_evaluation_report(
        report_id="r1",
        run_id="run-1",
        batch_id="batch-1",
        comparison=_comparable(),
        metrics=[_metric("error_yield_at_k", threshold_met=True), _metric("scene_coverage", threshold_met=True)],
        runtime_seconds=12.5,
        created_at=NOW,
    )
    assert report.north_star_value == 0.6


def test_rejects_empty_metrics() -> None:
    with pytest.raises(InvalidReportInputError):
        build_evaluation_report(
            report_id="r1",
            run_id="run-1",
            batch_id="batch-1",
            comparison=_comparable(),
            metrics=[],
            runtime_seconds=1.0,
            created_at=NOW,
        )


def test_rejects_negative_runtime() -> None:
    with pytest.raises(InvalidReportInputError):
        build_evaluation_report(
            report_id="r1",
            run_id="run-1",
            batch_id="batch-1",
            comparison=_comparable(),
            metrics=[_metric("error_yield_at_k", threshold_met=True)],
            runtime_seconds=-1.0,
            created_at=NOW,
        )
