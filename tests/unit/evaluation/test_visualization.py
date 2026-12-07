"""Evaluation chart rendering tests.

These tests only assert that each function returns a valid, non-empty
``matplotlib.figure.Figure`` (and that a saved PNG is a real, non-trivial
file) for representative inputs, and that malformed input raises
``InvalidChartInputError``. They deliberately do not pixel-compare images:
that would be brittle and add no protective value the shape/error-path
assertions do not already give.
"""

from __future__ import annotations

import os

import pytest
from matplotlib.figure import Figure

from fleet_miner.application.ports import StrategyMetricSnapshot
from fleet_miner.evaluation.visualization import (
    InvalidChartInputError,
    plot_hybrid_vs_random,
    plot_multi_strategy_comparison,
    plot_reliability_diagram,
    plot_risk_coverage_curve,
    plot_runtime_per_1k_frames,
    plot_sparsification_curve,
    plot_stage_runtime_breakdown,
    save_figure,
)

METRICS = (
    StrategyMetricSnapshot(
        metric="error_yield_at_k",
        hybrid_value=0.6,
        random_mean=0.3,
        random_sd=0.05,
        relative_improvement=1.0,
        threshold_met=True,
    ),
    StrategyMetricSnapshot(
        metric="duplicate_rate",
        hybrid_value=0.1,
        random_mean=0.25,
        random_sd=0.02,
        relative_improvement=-0.6,
        threshold_met=True,
    ),
)


# ---------------------------------------------------------------------------
# plot_hybrid_vs_random
# ---------------------------------------------------------------------------


def test_plot_hybrid_vs_random_returns_a_figure() -> None:
    fig = plot_hybrid_vs_random(METRICS)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1


def test_plot_hybrid_vs_random_rejects_empty_metrics() -> None:
    with pytest.raises(InvalidChartInputError):
        plot_hybrid_vs_random(())


def test_plot_hybrid_vs_random_handles_missing_hybrid_or_random_values() -> None:
    sparse = (
        StrategyMetricSnapshot(metric="median_uncertainty", hybrid_value=None, random_mean=0.4, random_sd=None),
    )
    fig = plot_hybrid_vs_random(sparse)
    assert isinstance(fig, Figure)


# ---------------------------------------------------------------------------
# plot_multi_strategy_comparison
# ---------------------------------------------------------------------------


def test_plot_multi_strategy_comparison_returns_a_figure() -> None:
    fig = plot_multi_strategy_comparison(
        metric_name="error_yield_at_k",
        strategy_values={"Random": 0.3, "U": 0.5, "N": 0.4, "R": 0.35, "Hybrid": 0.6},
    )
    assert isinstance(fig, Figure)


def test_plot_multi_strategy_comparison_rejects_empty_values() -> None:
    with pytest.raises(InvalidChartInputError):
        plot_multi_strategy_comparison(metric_name="error_yield_at_k", strategy_values={})


def test_plot_multi_strategy_comparison_tolerates_unknown_strategy_names() -> None:
    fig = plot_multi_strategy_comparison(metric_name="x", strategy_values={"Custom": 0.5})
    assert isinstance(fig, Figure)


# ---------------------------------------------------------------------------
# plot_risk_coverage_curve
# ---------------------------------------------------------------------------


def test_plot_risk_coverage_curve_returns_a_figure() -> None:
    curves = {
        "LIUS": ((0.25, 0.0), (0.5, 0.0), (0.75, 0.33), (1.0, 0.5)),
        "Random": ((0.25, 0.4), (0.5, 0.45), (0.75, 0.48), (1.0, 0.5)),
    }
    fig = plot_risk_coverage_curve(curves)
    assert isinstance(fig, Figure)


def test_plot_risk_coverage_curve_rejects_empty_curves_mapping() -> None:
    with pytest.raises(InvalidChartInputError):
        plot_risk_coverage_curve({})


def test_plot_risk_coverage_curve_rejects_an_empty_individual_curve() -> None:
    with pytest.raises(InvalidChartInputError):
        plot_risk_coverage_curve({"LIUS": ()})


# ---------------------------------------------------------------------------
# plot_sparsification_curve
# ---------------------------------------------------------------------------


def test_plot_sparsification_curve_returns_a_figure() -> None:
    model_curve = ((0.0, 0.5), (0.5, 0.3), (1.0, 0.0))
    oracle_curve = ((0.0, 0.5), (0.5, 0.2), (1.0, 0.0))
    fig = plot_sparsification_curve(model_curve, oracle_curve)
    assert isinstance(fig, Figure)


def test_plot_sparsification_curve_rejects_mismatched_lengths() -> None:
    with pytest.raises(InvalidChartInputError):
        plot_sparsification_curve(((0.0, 0.5),), ((0.0, 0.5), (1.0, 0.0)))


def test_plot_sparsification_curve_rejects_empty_curves() -> None:
    with pytest.raises(InvalidChartInputError):
        plot_sparsification_curve((), ())


# ---------------------------------------------------------------------------
# plot_reliability_diagram
# ---------------------------------------------------------------------------


def test_plot_reliability_diagram_returns_a_figure() -> None:
    confidence = [0.9, 0.85, 0.2, 0.1, 0.55]
    is_correct = [True, True, False, False, True]
    fig = plot_reliability_diagram(confidence, is_correct, n_bins=5)
    assert isinstance(fig, Figure)


def test_plot_reliability_diagram_rejects_out_of_range_confidence() -> None:
    with pytest.raises(InvalidChartInputError):
        plot_reliability_diagram([1.5], [True])


def test_plot_reliability_diagram_rejects_mismatched_lengths() -> None:
    with pytest.raises(InvalidChartInputError):
        plot_reliability_diagram([0.5, 0.6], [True])


# ---------------------------------------------------------------------------
# plot_runtime_per_1k_frames / plot_stage_runtime_breakdown
# ---------------------------------------------------------------------------


def test_plot_runtime_per_1k_frames_returns_a_figure() -> None:
    reports = {
        "detection": {"runtime_per_1k_frames_seconds": 12.3},
        "segmentation": {"runtime_per_1k_frames_seconds": 45.6},
        "depth": {"runtime_per_1k_frames_seconds": 30.1},
    }
    fig = plot_runtime_per_1k_frames(reports)
    assert isinstance(fig, Figure)


def test_plot_runtime_per_1k_frames_rejects_missing_required_field() -> None:
    with pytest.raises(InvalidChartInputError):
        plot_runtime_per_1k_frames({"detection": {"other_field": 1.0}})


def test_plot_runtime_per_1k_frames_rejects_empty_reports() -> None:
    with pytest.raises(InvalidChartInputError):
        plot_runtime_per_1k_frames({})


def test_plot_stage_runtime_breakdown_returns_a_figure() -> None:
    fig = plot_stage_runtime_breakdown({"INGESTION": 0.01, "PERCEPTION": 0.2, "SCORING": 0.05})
    assert isinstance(fig, Figure)


def test_plot_stage_runtime_breakdown_rejects_empty_input() -> None:
    with pytest.raises(InvalidChartInputError):
        plot_stage_runtime_breakdown({})


# ---------------------------------------------------------------------------
# save_figure
# ---------------------------------------------------------------------------


def test_save_figure_writes_a_non_trivial_png(tmp_path) -> None:
    fig = plot_multi_strategy_comparison(metric_name="x", strategy_values={"Hybrid": 0.6, "Random": 0.3})
    out_path = tmp_path / "chart.png"
    returned_path = save_figure(fig, str(out_path))
    assert returned_path == str(out_path)
    assert out_path.exists()
    assert os.path.getsize(out_path) > 1000  # a real PNG, not an empty/near-empty file
