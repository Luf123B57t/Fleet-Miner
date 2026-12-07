"""Offline reproducibility benchmark.

Responsibility: later invoke the application pipeline benchmark and record
dataset_id, Top-K, seed, detector/model version, encoder version, config hash,
per-stage runtime, and runtime per 1000 frames.

Inputs / outputs: existing application command/configuration in; benchmark
metadata/report artifact out. Large caches and artifacts must remain untracked.

Allowed dependencies: application service boundary and report/artifact ports.
Forbidden dependencies: direct SQLite, UI, hard-coded personal paths, model
downloads, network services, and benchmark-specific business logic.

Keep the benchmark deterministic and CLI-oriented.

Implementation note
--------------------
This harness measures the *real* application service boundary —
``fleet_miner.application.run_service.RunService`` backed by the *real*
``fleet_miner.application.orchestrator.PipelineOrchestrator`` — by wrapping
whatever ``PipelineStages`` implementation is injected with a timing proxy
(``TimingStages``). It never implements index/signals/scoring/selection/
persist itself, so no detector/encoder/selection formula lives in this file.

Two ``PipelineStages`` implementations are supported today:

* ``FixtureStages`` — a deterministic, offline stand-in that reads the
  existing canonical-output fixtures under ``tests/fixtures`` and performs a
  fixed amount of pure CPU work per stage. It downloads nothing and calls no
  model, so it is safe for the reproducibility test and for a same-day smoke
  benchmark while the real perception/scoring/selection stage adapters are
  still being wired into ``PipelineStages`` by the team.
* A real ``PipelineStages`` implementation backed by the actual
  inference/scoring/selection services — inject it via ``--stages-factory``
  (see ``_load_stages_factory``) once it exists; this script does not need to
  change.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from fleet_miner.application.model_factory import resolve_runtime_device  # noqa: E402
from fleet_miner.application.orchestrator import (  # noqa: E402
    OrchestrationStage,
    PipelineContext,
    PipelineOrchestrator,
    RunCheckpoint,
)
from fleet_miner.application.ports import (  # noqa: E402
    CreateRunCommand,
    EncoderConfigCommand,
    ModelConfigCommand,
    PrivacyConfigCommand,
    QualityConfigCommand,
    SelectionConfigCommand,
    SelectionConstraintsCommand,
    SelectionWeightsCommand,
)
from fleet_miner.application.production_profiles import validate_production_profile  # noqa: E402
from fleet_miner.application.run_service import RunService  # noqa: E402
from fleet_miner.config import Settings  # noqa: E402
from fleet_miner.domain.enums import PerceptionTask, RunStatus, SelectionStrategy, UncertaintyMethod  # noqa: E402
from fleet_miner.evaluation.reproducibility import canonical_sha256, evaluation_config_hash  # noqa: E402
from fleet_miner.inference.perception import PerceptionAdapterRegistry  # noqa: E402
from fleet_miner.storage.checkpoints import SQLiteRunCheckpointRepository  # noqa: E402
from fleet_miner.storage.database import close_database, connect_database_readonly  # noqa: E402
from fleet_miner.storage.repositories import AIOutputRepository, RunRepository  # noqa: E402

try:  # pragma: no cover - optional dependency
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


# ---------------------------------------------------------------------------
# In-process run boundary (no SQLite, no network — matches forbidden deps)
# ---------------------------------------------------------------------------


class InMemoryRunRepository:
    """Minimal in-process ``RunCheckpointRepository``.

    The benchmark only needs run state to live for one process invocation;
    production persistence is out of scope for this harness.
    """

    def __init__(self) -> None:
        self._items: dict[str, RunCheckpoint] = {}

    def get(self, run_id: str) -> RunCheckpoint:
        return self._items[run_id]

    def save(self, checkpoint: RunCheckpoint) -> None:
        self._items[checkpoint.run_id] = checkpoint


class StaticDetectorRegistry:
    """Resolves a run-scoped model config to one injected fixture adapter."""

    def __init__(self, detector: object | None = None) -> None:
        self._detector = detector if detector is not None else object()
        self.requests: list[str] = []

    def resolve(self, model: object) -> object:
        self.requests.append(str(getattr(model, "model_id", model)))
        return self._detector


@dataclass
class TimingStages:
    """Wraps any real ``PipelineStages`` implementation with per-stage timing.

    Delegates every call to ``inner`` unchanged and only measures wall-clock
    time — no benchmark-specific business logic touches the pipeline stages.
    """

    inner: object
    durations: dict[str, float] = field(default_factory=dict)

    def _timed(self, stage: OrchestrationStage, method: str, context: PipelineContext) -> object:
        start = time.perf_counter()
        result = getattr(self.inner, method)(context)
        self.durations[stage.value] = time.perf_counter() - start
        return result

    def index(self, context: PipelineContext) -> object:
        return self._timed(OrchestrationStage.INGESTION, "index", context)

    def quality(self, context: PipelineContext) -> object:
        return self._timed(OrchestrationStage.QUALITY, "quality", context)

    def perception(self, context: PipelineContext) -> object:
        return self._timed(OrchestrationStage.PERCEPTION, "perception", context)

    def embedding(self, context: PipelineContext) -> object:
        return self._timed(OrchestrationStage.EMBEDDING, "embedding", context)

    def scoring(self, context: PipelineContext) -> object:
        return self._timed(OrchestrationStage.SCORING, "scoring", context)

    def selection(self, context: PipelineContext) -> object:
        return self._timed(OrchestrationStage.SELECTION, "selection", context)

    def persist(self, context: PipelineContext) -> object:
        return self._timed(OrchestrationStage.PERSISTENCE, "persist", context)


# ---------------------------------------------------------------------------
# Deterministic offline fixture-backed stages (no model, no network)
# ---------------------------------------------------------------------------


class FixtureStages:
    """Deterministic offline stand-in for the real perception/scoring/selection stages.

    Reads records from a local canonical-output fixture file (JSON or JSONL
    under ``tests/fixtures``) and performs a fixed amount of pure CPU work per
    frame so elapsed time is measurable and reproducible on any machine
    without downloading a model or dataset. Swap this out for the real
    ``PipelineStages`` implementation once it exists — ``run_benchmark`` does
    not need to change.
    """

    def __init__(self, fixture_path: Path, *, frame_count: int, work_per_frame: int = 20_000) -> None:
        if not fixture_path.exists():
            raise FileNotFoundError(f"fixture file not found: {fixture_path}")
        if frame_count <= 0:
            raise ValueError("frame_count must be positive")
        self._records = _load_fixture_records(fixture_path)
        if not self._records:
            raise ValueError(f"fixture file has no records: {fixture_path}")
        self._frame_count = frame_count
        self._work_per_frame = work_per_frame

    def _touch_frames(self) -> int:
        total = 0
        for i in range(self._frame_count):
            record = self._records[i % len(self._records)]
            total += len(json.dumps(record, sort_keys=True))
            busy = 0
            for j in range(self._work_per_frame):
                busy += j * j
            total += busy % 7
        return self._frame_count

    def index(self, context: PipelineContext) -> object:
        return {"frames_indexed": self._touch_frames()}

    def quality(self, context: PipelineContext) -> object:
        return {"frames_scored": self._touch_frames()}

    def perception(self, context: PipelineContext) -> object:
        return {"frames_scored": self._touch_frames()}

    def embedding(self, context: PipelineContext) -> object:
        return {"frames_scored": self._touch_frames()}

    def scoring(self, context: PipelineContext) -> object:
        return {"frames_scored": self._touch_frames()}

    def selection(self, context: PipelineContext) -> object:
        return {"frames_selected": min(context.command.selection.top_k, self._frame_count)}

    def persist(self, context: PipelineContext) -> object:
        return {"frames_persisted": self._frame_count}


def _load_fixture_records(fixture_path: Path) -> list[dict]:
    text = fixture_path.read_text(encoding="utf-8")
    if fixture_path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    payload = json.loads(text)
    return payload if isinstance(payload, list) else [payload]


# ---------------------------------------------------------------------------
# Resource sampling (best-effort; every field may be None)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ResourceSample:
    ram_mb: float | None
    peak_ram_mb: float | None
    vram_mb: float | None
    gpu_util_percent: float | None


def sample_resources(*, allow_gpu: bool = False) -> ResourceSample:
    ram_mb = None
    peak_ram_mb = None
    if psutil is not None:  # pragma: no branch
        info = psutil.Process(os.getpid()).memory_info()
        ram_mb = info.rss / (1024 * 1024)
        peak = getattr(info, "peak_wset", None)
        if peak is not None:
            peak_ram_mb = float(peak) / (1024 * 1024)
    vram_mb = None
    gpu_util_percent = None
    if allow_gpu:
        try:
            import torch  # noqa: PLC0415 - optional, only imported for GPU mode

            if torch.cuda.is_available():
                vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        except ImportError:
            pass
    return ResourceSample(
        ram_mb=ram_mb,
        peak_ram_mb=peak_ram_mb,
        vram_mb=vram_mb,
        gpu_util_percent=gpu_util_percent,
    )


# ---------------------------------------------------------------------------
# Benchmark execution
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BenchmarkMetadata:
    """Descriptive report fields that ``RunConfig`` itself does not carry."""

    task: str  # "detection" | "segmentation" | "depth"
    dataset_id: str
    model_id: str
    model_family: str
    encoder_name: str
    encoder_version: str
    config_hash: str | None = None
    split_identity: str | None = None
    calibration_split_id: str | None = None
    evaluation_split_id: str | None = None
    valuable_definition_id: str | None = None
    valuable_definition_version: str | None = None
    benchmark_mode: str = "fixture"
    fixture_id: str | None = None
    dataset_loaded: bool = False
    model_inference_executed: bool = False
    declared_method: str | None = None
    executed_method: str | None = None
    uncertainty_executed: bool = False


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Benchmark input translated to the current run command at the boundary."""

    detector_id: str
    model_version: str
    top_k: int
    seed: int
    strategy: SelectionStrategy
    uncertainty_method: UncertaintyMethod
    checkpoint_ref: str | None = None
    model_config: dict[str, object] | None = None
    config_version: str = "fleet-miner-run/1.0"
    candidate_multiplier: float = 3.0

    def __post_init__(self) -> None:
        if not self.detector_id.strip() or not self.model_version.strip() or not self.config_version.strip():
            raise ValueError("detector_id, model_version and config_version must be non-empty")
        if self.top_k <= 0 or self.seed < 0 or self.candidate_multiplier < 1:
            raise ValueError("top_k must be positive and seed must be non-negative")
        if self.checkpoint_ref is None and self.model_config is None:
            raise ValueError("checkpoint_ref or model_config is required")


def build_create_run_command(metadata: BenchmarkMetadata, config: RunConfig) -> CreateRunCommand:
    """Map benchmark-only config into the canonical application command."""

    config_hash = metadata.config_hash or evaluation_config_hash(
        task=metadata.task,
        dataset_id=metadata.dataset_id,
        split_identity=metadata.split_identity,
        top_k=config.top_k,
        seed=config.seed,
        candidate_multiplier=config.candidate_multiplier,
        strategy=config.strategy.value,
        model_id=metadata.model_id,
        model_family=metadata.model_family,
        model_version=config.model_version,
        checkpoint_ref=config.checkpoint_ref,
        model_config=config.model_config,
        uncertainty_method=config.uncertainty_method.value,
        uncertainty_config=config.model_config,
        uncertainty_config_version=config.config_version,
        encoder_name=metadata.encoder_name,
        encoder_version=metadata.encoder_version,
        constraints=SelectionConstraintsCommand(candidate_multiplier=config.candidate_multiplier),
    )
    return CreateRunCommand(
        name=f"benchmark-{metadata.task}",
        dataset_id=metadata.dataset_id,
        model=ModelConfigCommand(
            model_version=config.model_version,
            device="CPU",
            batch_size=1,
            perception_task=PerceptionTask(metadata.task),
            model_id=config.detector_id,
            model_family=metadata.model_family,
            checkpoint_ref=config.checkpoint_ref,
            config_hash=config_hash,
            uncertainty_method=config.uncertainty_method.value,
        ),
        encoder=EncoderConfigCommand(metadata.encoder_name, metadata.encoder_version, 1, True),
        quality=QualityConfigCommand(),
        privacy=PrivacyConfigCommand(mode="PUBLIC_DATA", fail_closed=True),
        selection=SelectionConfigCommand(
            strategy=config.strategy,
            top_k=config.top_k,
            seed=config.seed,
            config_version=config.config_version,
            weights=SelectionWeightsCommand(uncertainty=1, novelty=0, rarity=0, quality=0),
            constraints=SelectionConstraintsCommand(candidate_multiplier=config.candidate_multiplier),
        ),
    )


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    metadata: BenchmarkMetadata
    config: RunConfig
    frame_count: int
    repeats: int
    total_runtime_seconds: tuple[float, ...]
    stage_runtime_seconds: dict[str, tuple[float, ...]]
    resources: tuple[ResourceSample, ...]
    created_at: datetime
    run_ids: tuple[str, ...] = ()
    warmup_run_ids: tuple[str, ...] = ()


def run_benchmark(
    *,
    stages: object,
    metadata: BenchmarkMetadata,
    config: RunConfig,
    frame_count: int,
    repeats: int = 5,
    warmup: int = 1,
    run_id_prefix: str = "bench",
) -> BenchmarkResult:
    """Run the real ``RunService``/``PipelineOrchestrator`` ``repeats`` times.

    Each repetition uses a fresh in-memory repository/registry so runs never
    interfere with each other; ``stages`` (real or fixture-backed) is reused
    and only wrapped in a new :class:`TimingStages` proxy per repetition.
    """
    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    if warmup < 0:
        raise ValueError("warmup must be non-negative")

    def one_pass(run_id: str) -> tuple[float, dict[str, float]]:
        timing_stages = TimingStages(inner=stages)
        repository = InMemoryRunRepository()
        registry = StaticDetectorRegistry()
        orchestrator = PipelineOrchestrator(
            repository,
            PerceptionAdapterRegistry(),
            timing_stages,
            perception_provider=registry,
        )
        service = RunService(repository, orchestrator)
        command = build_create_run_command(metadata, config)
        service.create_run(command, "benchmark", run_id=run_id)
        start = time.perf_counter()
        service.start_run(run_id, "benchmark", f"{run_id}:start")
        service.execute_run(run_id)
        elapsed = time.perf_counter() - start
        return elapsed, dict(timing_stages.durations)

    warmup_run_ids = [f"{run_id_prefix}-warmup-{i}" for i in range(warmup)]
    for run_id in warmup_run_ids:
        one_pass(run_id)

    total_runtimes: list[float] = []
    stage_runtimes: dict[str, list[float]] = {stage.value: [] for stage in OrchestrationStage}
    resources: list[ResourceSample] = []
    run_ids: list[str] = []
    for i in range(repeats):
        run_id = f"{run_id_prefix}-{i}"
        elapsed, stage_durations = one_pass(run_id)
        if set(stage_durations) != {stage.value for stage in OrchestrationStage}:
            raise RuntimeError("benchmark repeat did not execute exactly seven stages")
        run_ids.append(run_id)
        total_runtimes.append(elapsed)
        for stage_name, duration in stage_durations.items():
            stage_runtimes[stage_name].append(duration)
        resources.append(sample_resources(allow_gpu=False))

    return BenchmarkResult(
        metadata=metadata,
        config=config,
        frame_count=frame_count,
        repeats=repeats,
        total_runtime_seconds=tuple(total_runtimes),
        stage_runtime_seconds={k: tuple(v) for k, v in stage_runtimes.items()},
        resources=tuple(resources),
        created_at=datetime.now(timezone.utc),  # noqa: UP017 (Python 3.11 compatibility)
        run_ids=tuple(run_ids),
        warmup_run_ids=tuple(warmup_run_ids),
    )


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * q
    lower = math.floor(k)
    upper = math.ceil(k)
    if lower == upper:
        return ordered[int(k)]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (k - lower)


def build_report_row(result: BenchmarkResult) -> dict:
    mean_s = statistics.fmean(result.total_runtime_seconds)
    median_s = statistics.median(result.total_runtime_seconds)
    p95_s = _percentile(result.total_runtime_seconds, 0.95)
    fps = result.frame_count / mean_s if mean_s > 0 else None
    runtime_per_1k = (mean_s / result.frame_count) * 1000.0 if result.frame_count else None
    ram_values = [r.ram_mb for r in result.resources if r.ram_mb is not None]
    peak_ram_values = [r.peak_ram_mb for r in result.resources if r.peak_ram_mb is not None]
    vram_values = [r.vram_mb for r in result.resources if r.vram_mb is not None]
    gpu_values = [r.gpu_util_percent for r in result.resources if r.gpu_util_percent is not None]
    canonical_command = build_create_run_command(result.metadata, result.config)
    config_hash = canonical_command.model.config_hash
    uncertainty_config_hash = canonical_sha256(
        {
            "method": result.config.uncertainty_method.value,
            "config_version": result.config.config_version,
            "config": result.config.model_config,
        }
    )
    return {
        "task": result.metadata.task,
        "dataset_id": result.metadata.dataset_id,
        "split_identity": result.metadata.split_identity,
        "top_k": result.config.top_k,
        "seed": result.config.seed,
        "candidate_multiplier": result.config.candidate_multiplier,
        "strategy": result.config.strategy.value,
        "model_id": result.metadata.model_id,
        "model_family": result.metadata.model_family,
        "model_version": result.config.model_version,
        "checkpoint_ref": result.config.checkpoint_ref,
        "uncertainty_method": result.config.uncertainty_method.value,
        "declared_method": result.metadata.declared_method or result.config.uncertainty_method.value,
        "executed_method": result.metadata.executed_method,
        "uncertainty_executed": result.metadata.uncertainty_executed,
        "benchmark_mode": result.metadata.benchmark_mode,
        "evidence_level": "REAL" if result.metadata.benchmark_mode == "production_pipeline" else "SYNTHETIC",
        "fixture_id": result.metadata.fixture_id,
        "dataset_loaded": result.metadata.dataset_loaded,
        "model_inference_executed": result.metadata.model_inference_executed,
        "calibration_split_id": result.metadata.calibration_split_id,
        "evaluation_split_id": result.metadata.evaluation_split_id,
        "valuable_definition_id": result.metadata.valuable_definition_id,
        "valuable_definition_version": result.metadata.valuable_definition_version,
        "valuable_metric_status": (
            "NOT_EVALUATED"
            if result.metadata.valuable_definition_id and result.metadata.valuable_definition_version
            else "DEFINITION_REQUIRED"
        ),
        "config_version": result.config.config_version,
        "config_hash": config_hash,
        "uncertainty_config_hash": uncertainty_config_hash,
        "encoder_name": result.metadata.encoder_name,
        "encoder_version": result.metadata.encoder_version,
        "repeats": result.repeats,
        "run_ids": list(result.run_ids),
        "warmup_run_ids": list(result.warmup_run_ids),
        "frame_count": result.frame_count,
        "mean_runtime_seconds": mean_s,
        "median_runtime_seconds": median_s,
        "p95_runtime_seconds": p95_s,
        "fps": fps,
        "runtime_per_1000_frames_seconds": runtime_per_1k,
        "stage_mean_runtime_seconds": {
            stage: (statistics.fmean(durations) if durations else None)
            for stage, durations in result.stage_runtime_seconds.items()
        },
        "ram_mb": statistics.fmean(ram_values) if ram_values else None,
        "peak_ram_mb": max(peak_ram_values) if peak_ram_values else None,
        "vram_mb": statistics.fmean(vram_values) if vram_values else None,
        "gpu_util_percent": statistics.fmean(gpu_values) if gpu_values else None,
        "ram_measurement_status": "MEASURED" if ram_values else "NOT_MEASURED",
        "peak_ram_measurement_status": "MEASURED" if peak_ram_values else "NOT_MEASURED",
        "vram_measurement_status": "MEASURED" if vram_values else "NOT_MEASURED",
        "gpu_util_measurement_status": "MEASURED" if gpu_values else "NOT_MEASURED",
        "created_at": result.created_at.isoformat(),
    }


def write_benchmark_report(rows: Sequence[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": "s3-benchmark-report/1.0", "rows": list(rows)}
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_stages_factory(dotted_path: str):
    """Import ``module:function`` and return the callable (real stages later)."""
    module_name, _, attr = dotted_path.partition(":")
    if not module_name or not attr:
        raise ValueError("--stages-factory must be 'module.path:callable_name'")
    module = import_module(module_name)
    factory = getattr(module, attr)
    if not callable(factory):
        raise ValueError(f"{dotted_path} is not callable")
    return factory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fleet Miner pipeline benchmark")
    parser.add_argument("--task", choices=["detection", "segmentation", "depth"])
    parser.add_argument("--dataset-id")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--frame-count", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--model-id")
    parser.add_argument("--model-family")
    parser.add_argument("--model-version")
    parser.add_argument("--checkpoint-ref", default=None)
    parser.add_argument(
        "--uncertainty-method",
        default="LIUS",
        choices=[m.name for m in UncertaintyMethod],
        help="Task-specific production route; MC_DROPOUT is retained only for legacy fixtures. "
        "(currently MC_DROPOUT on main; ENTROPY is only available once Khánh's branch is merged).",
    )
    parser.add_argument("--strategy", default="HYBRID", choices=[s.name for s in SelectionStrategy])
    parser.add_argument("--mode", choices=["fixture", "production"], default="fixture")
    parser.add_argument("--run-config", type=Path, help="CreateRunRequest JSON for production mode")
    parser.add_argument("--encoder-name", default="CLIP ViT-B/32")
    parser.add_argument("--encoder-version", default="1.0")
    parser.add_argument("--config-hash", default=None)
    parser.add_argument(
        "--fixture",
        type=Path,
        default=None,
        help="Local canonical-output fixture file for the offline FixtureStages stand-in "
        "(e.g. tests/fixtures/ai_output_valid.json). Required unless --stages-factory is given.",
    )
    parser.add_argument(
        "--stages-factory",
        default=None,
        help="'module.path:callable_name' returning a real PipelineStages implementation. "
        "Overrides --fixture once the real inference/scoring/selection adapters exist.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Where to write the benchmark report JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.mode == "production" and not args.run_config:
        print("error: --mode production requires --run-config", file=sys.stderr)
        return 2
    if args.mode == "production":
        return _run_production_mode(args)

    for name in ("task", "dataset_id", "model_id", "model_family", "model_version"):
        if getattr(args, name) is None:
            print(f"error: --{name.replace('_', '-')} is required in fixture mode", file=sys.stderr)
            return 2

    if args.stages_factory:
        stages = _load_stages_factory(args.stages_factory)()
    elif args.fixture:
        stages = FixtureStages(args.fixture, frame_count=args.frame_count)
    else:
        print("error: one of --fixture or --stages-factory is required", file=sys.stderr)
        return 2

    config = RunConfig(
        detector_id=args.model_id,
        model_version=args.model_version,
        top_k=args.top_k,
        seed=args.seed,
        strategy=SelectionStrategy[args.strategy],
        uncertainty_method=UncertaintyMethod[args.uncertainty_method],
        checkpoint_ref=args.checkpoint_ref,
        model_config=None if args.checkpoint_ref else {"source": "fixture"},
    )
    metadata = BenchmarkMetadata(
        task=args.task,
        dataset_id=args.dataset_id,
        model_id=args.model_id,
        model_family=args.model_family,
        encoder_name=args.encoder_name,
        encoder_version=args.encoder_version,
        config_hash=args.config_hash,
        benchmark_mode="production_pipeline" if args.mode == "production" else "fixture",
        fixture_id=str(args.fixture) if args.fixture else None,
        dataset_loaded=bool(args.stages_factory),
        model_inference_executed=bool(args.stages_factory),
        declared_method=args.uncertainty_method,
        executed_method=None if args.fixture else args.uncertainty_method,
        uncertainty_executed=bool(args.stages_factory),
    )

    result = run_benchmark(
        stages=stages,
        metadata=metadata,
        config=config,
        frame_count=args.frame_count,
        repeats=args.repeats,
        warmup=args.warmup,
    )
    row = build_report_row(result)
    write_benchmark_report([row], args.output)
    print(f"wrote benchmark report to {args.output}")
    print(json.dumps(row, indent=2))
    return 0


def _run_production_mode(args: argparse.Namespace) -> int:
    """Execute repeats through the real in-process application boundary."""
    from fleet_miner.api.schemas import CreateRunRequest
    from fleet_miner.application.bootstrap import build_application_services
    from fleet_miner.domain.enums import RunStatus

    class Observer:
        def __init__(self) -> None:
            self.values: dict[str, list[float]] = {}

        def on_stage_completed(self, _run_id, stage, elapsed_seconds) -> None:
            self.values.setdefault(stage.value, []).append(float(elapsed_seconds))

    configured = Settings()
    database_path = Path(configured.database_url.removeprefix("sqlite:///"))
    request = CreateRunRequest.model_validate(json.loads(args.run_config.read_text(encoding="utf-8")))
    stage_samples: dict[str, list[float]] = {}
    total_samples: list[float] = []
    run_ids: list[str] = []
    warmup_run_ids: list[str] = []
    resources: list[ResourceSample] = []
    frame_counts: list[int] = []
    total_runs = args.warmup + args.repeats
    for sequence in range(total_runs):
        is_warmup = sequence < args.warmup
        observer = Observer()
        services = build_application_services(configured, stage_overrides={"stage_observer": observer})
        run_id = f"benchmark-{request.dataset_id}-{int(time.time_ns())}-{sequence}"
        command = request.to_command()
        try:
            resolved_device = resolve_runtime_device(command.model.device, configured.device)
            if not is_warmup and resolved_device == "cuda":
                import torch

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
            services.run_service.create_run(command, "benchmark", run_id=run_id)
            services.run_service.start_run(run_id, "benchmark", f"{run_id}:start")
            deadline = time.monotonic() + 86_400
            while True:
                snapshot = services.run_service.get_run_status(run_id, "benchmark")
                if snapshot.state in {RunStatus.COMPLETED, RunStatus.FAILED}:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"production benchmark timed out for {run_id}")
                time.sleep(0.1)
            if snapshot.state is not RunStatus.COMPLETED:
                raise RuntimeError(f"production benchmark run failed: {snapshot.last_error}")
            if set(observer.values) != {stage.value for stage in OrchestrationStage} or any(len(values) != 1 for values in observer.values.values()):
                raise RuntimeError("production benchmark did not record exactly seven stages")
            if is_warmup:
                warmup_run_ids.append(run_id)
            else:
                profile = validate_production_profile(
                    task=command.model.perception_task, model_family=command.model.model_family,
                    model_id=command.model.model_id, declared_uncertainty_method=command.model.uncertainty_method,
                )
                verified_frames = _verify_completed_production_run(
                    run_id=run_id, command=command, database_path=database_path,
                    expected_uncertainty_method=profile.uncertainty_method,
                )
                run_ids.append(run_id)
                for stage, values in observer.values.items():
                    stage_samples.setdefault(stage, []).append(values[0])
                total_samples.append(sum(values[0] for values in observer.values.values()))
                resources.append(sample_resources(allow_gpu=resolved_device == "cuda"))
                frame_counts.append(verified_frames)
        finally:
            services.dispatcher.shutdown()
    if len(set(frame_counts)) != 1 or not frame_counts or frame_counts[0] <= 0:
        raise RuntimeError(f"measured benchmark repeats disagree on frame_count: {frame_counts}")
    profile = validate_production_profile(
        task=command.model.perception_task,
        model_family=command.model.model_family,
        model_id=command.model.model_id,
        declared_uncertainty_method=command.model.uncertainty_method,
    )
    config_hash = evaluation_config_hash(
        task=command.model.perception_task.value, dataset_id=command.dataset_id,
        split_identity=None, top_k=command.selection.top_k, seed=command.selection.seed,
        candidate_multiplier=command.selection.constraints.candidate_multiplier,
        strategy=command.selection.strategy.value, model_id=command.model.model_id,
        model_family=command.model.model_family, model_version=command.model.model_version,
        checkpoint_ref=command.model.checkpoint_ref, model_config=command.model.config_hash,
        uncertainty_method=profile.uncertainty_method, uncertainty_config=None,
        uncertainty_config_version=None, encoder_name=command.encoder.encoder_name,
        encoder_version=command.encoder.encoder_version, constraints=command.selection.constraints,
    )
    uncertainty_config_hash = canonical_sha256({
        "task": command.model.perception_task.value, "model_id": command.model.model_id,
        "model_family": command.model.model_family, "uncertainty_method": profile.uncertainty_method,
        "model_config_hash": command.model.config_hash,
    })
    def percentile(values: list[float]) -> float:
        ordered = sorted(values)
        return ordered[min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))]
    row = {
        "report_schema_version": "sprint3-production-benchmark/1.0",
        "benchmark_mode": "production_pipeline",
        "evidence_level": "REAL",
        "task": command.model.perception_task.value,
        "dataset_id": command.dataset_id,
        "model_id": command.model.model_id,
        "model_family": command.model.model_family,
        "model_version": command.model.model_version,
        "checkpoint_ref": command.model.checkpoint_ref,
        "uncertainty_method": profile.uncertainty_method,
        "config_hash": config_hash,
        "uncertainty_config_hash": uncertainty_config_hash,
        "dataset_loaded": True,
        "model_inference_executed": True,
        "uncertainty_executed": True,
        "top_k": command.selection.top_k,
        "seed": command.selection.seed,
        "candidate_multiplier": command.selection.constraints.candidate_multiplier,
        "strategy": command.selection.strategy.value,
        "encoder_name": command.encoder.encoder_name,
        "encoder_version": command.encoder.encoder_version,
        "config_version": command.schema_version,
        "reference_set_hash": command.reference_set_hash,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "run_ids": run_ids,
        "warmup_run_ids": warmup_run_ids,
        "frame_count": frame_counts[0],
        "fps": (frame_counts[0] / statistics.fmean(total_samples)) if frame_counts and total_samples else None,
        "stage_timing": {
            stage: {"mean": statistics.fmean(values), "median": statistics.median(values), "p95": percentile(values), "sample_count": len(values)}
            for stage, values in sorted(stage_samples.items())
        },
        "total_timing": {"mean": statistics.fmean(total_samples), "median": statistics.median(total_samples), "p95": percentile(total_samples)},
        "runtime_per_1000_frames_seconds": statistics.fmean(total_samples) / frame_counts[0] * 1000.0,
        "resources": {
            "ram_mb": _resource_value([x.ram_mb for x in resources if x.ram_mb is not None]),
            "peak_ram_mb": _resource_value([x.peak_ram_mb for x in resources if x.peak_ram_mb is not None], peak=True),
            "peak_vram_mb": _resource_value([x.vram_mb for x in resources if x.vram_mb is not None]),
            "gpu_util_percent": {"value": None, "measurement_status": "NOT_MEASURED"},
        },
    }
    write_benchmark_report([row], args.output)
    print(f"wrote benchmark report to {args.output}")
    return 0


def _verify_completed_production_run(*, run_id: str, command: CreateRunCommand, database_path: Path, expected_uncertainty_method: str) -> int:
    connection = connect_database_readonly(database_path)
    try:
        run = RunRepository(connection).get_run(run_id)
        selected = AIOutputRepository(connection).list_selected_outputs(run_id)
    finally:
        close_database(connection)
    checkpoint = SQLiteRunCheckpointRepository(database_path, read_only=True).get(run_id)
    if run is None or str(run["status"]) != RunStatus.COMPLETED.value.upper() or checkpoint.state is not RunStatus.COMPLETED:
        raise RuntimeError("production benchmark run did not complete durably")
    if checkpoint.command != command or len(selected) != command.selection.top_k:
        raise RuntimeError("production benchmark persisted run identity or Fixed-K mismatch")
    for record in selected:
        if (record.perception_output.task_type is not command.model.perception_task or record.provenance.model_id != command.model.model_id or record.provenance.model_family != command.model.model_family or record.provenance.model_version != command.model.model_version or record.provenance.checkpoint_ref != command.model.checkpoint_ref or record.provenance.config_hash != command.model.config_hash or record.uncertainty_result is None or record.uncertainty_result.method != expected_uncertainty_method):
            raise RuntimeError("production benchmark persisted uncertainty identity mismatch")
    return checkpoint.total_frames


def _resource_value(values: list[float], *, peak: bool = False) -> dict[str, float | str | None]:
    if not values:
        return {"value": None, "measurement_status": "NOT_MEASURED"}
    return {"value": max(values) if peak else statistics.fmean(values), "measurement_status": "MEASURED"}


if __name__ == "__main__":
    raise SystemExit(main())
