"""Evaluation and benchmark chart rendering.

Responsibility: turn already-computed evaluation output — the
:class:`~fleet_miner.application.ports.StrategyMetricSnapshot` rows from
``evaluation.metrics``/``evaluation.report``, the curves from
``evaluation.metrics`` (risk-coverage, sparsification), single-signal
baselines from ``evaluation.baselines``, and JSON benchmark reports
writes to ``reports/`` — into ``matplotlib`` figures a human can read at a
glance.

Inputs / outputs: plain numbers/snapshots already computed elsewhere in;
``matplotlib.figure.Figure`` objects out (the caller decides whether to
``savefig`` for a CLI/report artifact or pass the figure into a Streamlit
page). This module never recomputes a metric and never calls a model.

Allowed dependencies: matplotlib and the evaluation/application snapshot
types. Forbidden dependencies: Streamlit (chart *rendering* stays reusable
from both a plain script and a future UI page — only the page itself may
import Streamlit), detector/encoder/selection execution, direct SQLite, and
production run-state mutation.

Kept intentionally free of any Streamlit import so the exact same functions
back a CLI report (``fig.savefig(...)``) and a future review-UI page
(``st.pyplot(fig)``); see ``src/fleet_miner/ui/pages`` for where the
Streamlit-specific wiring belongs instead.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")  # headless: safe in scripts, CI, and tests with no display
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from fleet_miner.application.ports import StrategyMetricSnapshot
from fleet_miner.domain.errors import FleetMinerError

_STRATEGY_COLORS: Mapping[str, str] = {
    "Random": "#9aa0a6",
    "U": "#4285f4",
    "N": "#34a853",
    "R": "#fbbc04",
    "Hybrid": "#ea4335",
}


class VisualizationError(FleetMinerError):
    """Base error for chart-rendering input problems."""


class InvalidChartInputError(VisualizationError):
    """Raised when a plotting function receives empty or malformed input."""


# ---------------------------------------------------------------------------
# Hybrid vs. Random / Hybrid vs. every strategy
# ---------------------------------------------------------------------------


def plot_hybrid_vs_random(metrics: Sequence[StrategyMetricSnapshot]) -> Figure:
    """Grouped bar chart: Hybrid value vs. Random mean (+- sd) per metric.

    One bar pair per :class:`StrategyMetricSnapshot` row, e.g. the rows
    ``evaluation.report.build_evaluation_report`` already assembled for the
    Hybrid-vs-Random comparison.
    """
    if not metrics:
        raise InvalidChartInputError("metrics must not be empty")

    names = [m.metric for m in metrics]
    hybrid = [m.hybrid_value if m.hybrid_value is not None else 0.0 for m in metrics]
    random_mean = [m.random_mean if m.random_mean is not None else 0.0 for m in metrics]
    random_sd = [m.random_sd if m.random_sd is not None else 0.0 for m in metrics]

    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(names)), 4.5))
    positions = range(len(names))
    ax.bar(
        [p - 0.2 for p in positions], hybrid, width=0.4,
        label="Hybrid", color=_STRATEGY_COLORS["Hybrid"],
    )
    ax.bar(
        [p + 0.2 for p in positions], random_mean, width=0.4, yerr=random_sd, capsize=4,
        label="Random (mean +/- sd)", color=_STRATEGY_COLORS["Random"],
    )
    ax.set_xticks(list(positions))
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("metric value")
    ax.set_title("Hybrid vs. Random")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_multi_strategy_comparison(*, metric_name: str, strategy_values: Mapping[str, float]) -> Figure:
    """Bar chart of one metric across every selection strategy.

    ``strategy_values`` typically has the keys ``"Random"``, ``"U"``,
    ``"N"``, ``"R"``, ``"Hybrid"`` — one value per row built from
    :func:`evaluation.baselines.rank_signals` /
    :func:`evaluation.baselines.rank_random_many` and the Hybrid batch,
    all measured with the same :mod:`evaluation.metrics` function on the same
    pool/Top-K/constraints. Unknown strategy names still render, just without
    the house color.
    """
    if not strategy_values:
        raise InvalidChartInputError("strategy_values must not be empty")

    names = list(strategy_values)
    values = [strategy_values[name] for name in names]
    colors = [_STRATEGY_COLORS.get(name, "#5f6368") for name in names]

    fig, ax = plt.subplots(figsize=(max(4, 1.2 * len(names)), 4))
    ax.bar(names, values, color=colors)
    ax.set_ylabel(metric_name)
    ax.set_title(f"{metric_name} — Random vs. U/N/R-only vs. Hybrid")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Pure Model Risk (UQ) quality curves
# ---------------------------------------------------------------------------


def plot_risk_coverage_curve(
    curves: Mapping[str, Sequence[tuple[float, float]]],
) -> Figure:
    """Risk-vs-coverage curve(s) from :func:`evaluation.metrics.risk_coverage_curve`.

    ``curves`` maps a label (e.g. a method name like ``"LIUS"``/``"TTA-DETR"``
    or a strategy name) to the ``(coverage, risk)`` point sequence that
    function returns, so several methods/strategies can be overlaid on one
    axis for a direct visual comparison — lower and further right is better.
    """
    if not curves:
        raise InvalidChartInputError("curves must not be empty")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for label, points in curves.items():
        if not points:
            raise InvalidChartInputError(f"curve for {label!r} must not be empty")
        coverage = [p[0] for p in points]
        risk = [p[1] for p in points]
        ax.plot(coverage, risk, marker="o", markersize=3, label=label)
    ax.set_xlabel("coverage (fraction accepted, most-confident-first)")
    ax.set_ylabel("risk (error rate within accepted set)")
    ax.set_title("Risk–Coverage curve")
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_sparsification_curve(
    model_curve: Sequence[tuple[float, float]],
    oracle_curve: Sequence[tuple[float, float]],
    *,
    label: str = "model",
) -> Figure:
    """Sparsification-error curve from :func:`evaluation.metrics.sparsification_curve`.

    Plots the model's ``uncertainty``-driven curve against the oracle
    (true-error-driven) curve on the same axis; the shaded gap between them
    is the AUSE that :func:`evaluation.metrics.area_under_sparsification_error`
    reports as a scalar.
    """
    if not model_curve or not oracle_curve:
        raise InvalidChartInputError("model_curve and oracle_curve must not be empty")
    if len(model_curve) != len(oracle_curve):
        raise InvalidChartInputError("model_curve and oracle_curve must have equal length")

    fractions = [p[0] for p in model_curve]
    model_values = [p[1] for p in model_curve]
    oracle_values = [p[1] for p in oracle_curve]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(fractions, model_values, label=f"{label} (uncertainty-driven)", color="#ea4335")
    ax.plot(fractions, oracle_values, label="oracle (true-error-driven)", color="#34a853", linestyle="--")
    ax.fill_between(fractions, model_values, oracle_values, color="#ea4335", alpha=0.15, label="AUSE gap")
    ax.set_xlabel("fraction removed (highest-uncertainty first)")
    ax.set_ylabel("mean remaining error")
    ax.set_title("Sparsification curve")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_reliability_diagram(
    confidence: Sequence[float],
    is_correct: Sequence[bool],
    *,
    n_bins: int = 10,
) -> Figure:
    """Reliability diagram (predicted confidence vs. observed accuracy per bin).

    Renders the same equal-width bins
    :func:`evaluation.metrics.expected_calibration_error` computes ECE over,
    so the bar heights and the ECE number always describe the same binning.
    A perfectly calibrated model has every bar on the diagonal.
    """
    if len(confidence) != len(is_correct):
        raise InvalidChartInputError("confidence and is_correct must have equal length")
    if not confidence:
        raise InvalidChartInputError("confidence must not be empty")
    if n_bins <= 0:
        raise InvalidChartInputError("n_bins must be positive")

    bins: list[list[bool]] = [[] for _ in range(n_bins)]
    bin_confidence_sums = [0.0] * n_bins
    for conf, correct in zip(confidence, is_correct, strict=True):
        if not 0.0 <= conf <= 1.0:
            raise InvalidChartInputError("confidence values must be in [0, 1]")
        bin_index = min(int(conf * n_bins), n_bins - 1)
        bins[bin_index].append(correct)
        bin_confidence_sums[bin_index] += conf

    edges = [i / n_bins for i in range(n_bins + 1)]
    centers = [(edges[i] + edges[i + 1]) / 2 for i in range(n_bins)]
    accuracies = [sum(items) / len(items) if items else 0.0 for items in bins]
    counts = [len(items) for items in bins]

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#9aa0a6", label="perfect calibration")
    bar_width = 1.0 / n_bins * 0.9
    ax.bar(
        centers, accuracies, width=bar_width, color="#4285f4", alpha=0.8,
        label="observed accuracy",
    )
    for center, count in zip(centers, counts, strict=True):
        if count:
            ax.annotate(str(count), (center, 0.02), ha="center", fontsize=7, color="#202124")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("confidence bin")
    ax.set_ylabel("accuracy")
    ax.set_title("Reliability diagram (bar labels = sample count per bin)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Benchmark report charts
# ---------------------------------------------------------------------------


def plot_runtime_per_1k_frames(benchmark_reports: Mapping[str, Mapping[str, object]]) -> Figure:
    """Compare runtime/1000 frames across perception tasks from benchmark reports.

    ``benchmark_reports`` maps a task label (e.g. ``"detection"``,
    ``"segmentation"``, ``"depth"``) to the parsed JSON report
    ``scripts/benchmark_pipeline.py`` writes under ``reports/``; each report
    must carry a ``runtime_per_1k_frames_seconds`` field.
    """
    if not benchmark_reports:
        raise InvalidChartInputError("benchmark_reports must not be empty")

    tasks = list(benchmark_reports)
    values: list[float] = []
    for task in tasks:
        report = benchmark_reports[task]
        if "runtime_per_1k_frames_seconds" not in report:
            raise InvalidChartInputError(f"report for {task!r} is missing runtime_per_1k_frames_seconds")
        values.append(float(report["runtime_per_1k_frames_seconds"]))  # type: ignore[arg-type]

    fig, ax = plt.subplots(figsize=(max(4, 1.4 * len(tasks)), 4))
    ax.bar(tasks, values, color="#4285f4")
    for i, value in enumerate(values):
        ax.annotate(f"{value:.1f}s", (i, value), ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("seconds / 1000 frames")
    ax.set_title("Benchmark runtime by task")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_stage_runtime_breakdown(stage_seconds: Mapping[str, float]) -> Figure:
    """Horizontal bar chart of mean per-stage runtime for one benchmark run.

    ``stage_seconds`` maps an ``OrchestrationStage`` name (or any stage
    label) to its mean elapsed seconds, e.g. read from a single
    benchmark report's per-stage timing block.
    """
    if not stage_seconds:
        raise InvalidChartInputError("stage_seconds must not be empty")

    stages = list(stage_seconds)
    values = [stage_seconds[stage] for stage in stages]

    fig, ax = plt.subplots(figsize=(6, max(3, 0.5 * len(stages))))
    ax.barh(stages, values, color="#34a853")
    ax.set_xlabel("mean seconds / frame")
    ax.set_title("Per-stage runtime breakdown")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def save_figure(fig: Figure, path: str) -> str:
    """Save ``fig`` to ``path`` and close it, returning ``path`` for convenience.

    Thin wrapper so callers writing several charts into ``reports/`` do not
    each need to remember to close the figure (matplotlib otherwise keeps
    every open figure in memory for the life of the process).
    """
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
