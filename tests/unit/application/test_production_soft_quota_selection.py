from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fleet_miner.application.orchestrator import PipelineContext
from fleet_miner.application.ports import (
    CreateRunCommand, EncoderConfigCommand, ModelConfigCommand, PrivacyConfigCommand,
    QualityConfigCommand, SelectionConfigCommand, SelectionConstraintsCommand,
    SelectionWeightsCommand, SoftQuotaConfigCommand,
)
from fleet_miner.application.production_services import (
    ProductionFrameScore, ProductionScoringResult, ProductionSelectionService,
)
from fleet_miner.application.soft_quota_context import ProductionSoftQuotaContextBuilder
from fleet_miner.data.models import FrameRecord
from fleet_miner.domain.enums import BBoxFormat, BBoxUnit, PerceptionTask, SelectionReasonCode, SelectionStrategy, UncertaintyStatus
from fleet_miner.domain.models import ArtifactReference, DetectionOutput, PredictionRecord, UncertaintyResult
from fleet_miner.inference.embedding import EmbeddingResult, EncoderMetadata
from fleet_miner.scoring.guide_like import GuideLikeScore
from fleet_miner.selection.hybrid import HybridSelectionEngine


class _Datasets:
    def __init__(self, records) -> None:
        self.records = records

    def list_frame_records(self, _dataset_id: str):
        return self.records


class _Partitions:
    def __init__(self, partition) -> None:
        self.partition = partition

    def get(self, _partition_id: str):
        return self.partition


class _RecordingHybrid(HybridSelectionEngine):
    def __init__(self) -> None:
        super().__init__()
        self.configs = []

    def select(self, candidates, config, **kwargs):
        self.configs.append(config)
        return super().select(candidates, config, **kwargs)

    def refine_ranked(self, candidates, config, ranked_frame_ids, **kwargs):
        self.configs.append(config)
        return super().refine_ranked(candidates, config, ranked_frame_ids, **kwargs)


class _FailingBuilder:
    def build(self, **_kwargs):
        raise AssertionError("Random must not build SoftQuota runtime context")


def _frame(frame_id: str, *, refs=None) -> FrameRecord:
    return FrameRecord(dataset_id="dataset", frame_id=frame_id, native_id=frame_id, image_uri=f"memory://{frame_id}", ground_truth_refs=refs or {})


def _prediction(class_id: int) -> DetectionOutput:
    return DetectionOutput(
        task_type=PerceptionTask.DETECTION,
        instances=[PredictionRecord(
            class_id=class_id, class_name=str(class_id), confidence=.9,
            bbox=(0., 0., 1., 1.), bbox_format=BBoxFormat.XYXY, bbox_unit=BBoxUnit.PIXEL,
        )],
    )


def _score(frame: FrameRecord, *, class_id: int, value: float, vector: tuple[float, float], rescue: bool = False) -> ProductionFrameScore:
    uncertainty = UncertaintyResult(
        task_type=PerceptionTask.DETECTION,
        method="lius" if rescue else "fixture",
        status=UncertaintyStatus.UNCALIBRATED if rescue else UncertaintyStatus.OK,
        frame_score_raw=None if rescue else value,
        frame_score_normalized=None if rescue else value,
        components={"diagnostic_code": "lius_class_calibration_unavailable"} if rescue else {},
    )
    return ProductionFrameScore(
        frame=frame, prediction=_prediction(class_id),
        embedding=EmbeddingResult("dataset", frame.frame_id, vector, EncoderMetadata("encoder", "v1", "hash", 2)),
        uncertainty=uncertainty, novelty=None, rarity=None, quality=None,
        guide_like=GuideLikeScore(frame.frame_id, 1., 1., 1., (class_id,), "guide-v1") if rescue else None,
    )


def _command(strategy: SelectionStrategy = SelectionStrategy.HYBRID) -> CreateRunCommand:
    return CreateRunCommand(
        name="soft-quota", dataset_id="dataset", partition_id="partition",
        model=ModelConfigCommand("v1", "CPU", 1, PerceptionTask.DETECTION, "model", "fixture"),
        encoder=EncoderConfigCommand("encoder", "v1", 2, True),
        quality=QualityConfigCommand(), privacy=PrivacyConfigCommand("PUBLIC_DATA", True),
        selection=SelectionConfigCommand(
            strategy, 2, 7, f"{strategy.value}-v1",
            SelectionWeightsCommand(1., 0., 0., 0.),
            SelectionConstraintsCommand(
                cosine_duplicate_threshold=.999, soft_quota=SoftQuotaConfigCommand(
                    class_max_fraction=.5, cluster_enabled=False,
                ),
            ),
        ),
    )


def _builder(tmp_path: Path, frames: tuple[FrameRecord, ...]) -> ProductionSoftQuotaContextBuilder:
    labeled = tmp_path / "labeled.txt"
    labeled.write_text("1 .5 .5 .1 .1\n", encoding="utf-8")
    l_frame = _frame("L1", refs={PerceptionTask.DETECTION: (ArtifactReference(uri=str(labeled), artifact_type="detection_ground_truth", format="txt"),)})
    partition = SimpleNamespace(
        perception_task=PerceptionTask.DETECTION, labeled_source_dataset_id=None,
        current_dataset_id="dataset", labeled_frame_ids=("L1",),
        unlabeled_frame_ids=tuple(frame.frame_id for frame in frames),
    )
    return ProductionSoftQuotaContextBuilder(datasets=_Datasets((l_frame, *frames)), partitions=_Partitions(partition))


def test_production_hybrid_executes_class_quota_with_immutable_runtime_context(tmp_path: Path) -> None:
    frames = (_frame("U1"), _frame("U2"), _frame("U3"))
    scoring = ProductionScoringResult((
        _score(frames[0], class_id=1, value=.9, vector=(1., 0.)),
        _score(frames[1], class_id=2, value=.8, vector=(0., 1.)),
        _score(frames[2], class_id=2, value=.7, vector=(-1., 0.)),
    ))
    command, engine = _command(), _RecordingHybrid()
    service = ProductionSelectionService(engine=engine, soft_quota_context_builder=_builder(tmp_path, frames))

    result = service(PipelineContext("soft-quota", command, None, {}), scoring)["selection"]

    assert command.selection.constraints.soft_quota_context is None
    assert engine.configs[-1].constraints.soft_quota_context is not None
    assert result.selected_frame_ids == ("U3", "U1")
    assert len(result.selected_frame_ids) == 2
    assert result.soft_quota_trace is not None
    assert result.soft_quota_trace.selected_by_class_quota == ("U3",)
    decision = next(item for item in result.decisions if item.frame_id == "U3")
    assert SelectionReasonCode.SOFT_QUOTA_CLASS in decision.selection.reason_codes


def test_lius_rescue_refines_with_injected_soft_quota_context(tmp_path: Path) -> None:
    frames = (_frame("U1"), _frame("U2"), _frame("U3"))
    scoring = ProductionScoringResult((
        _score(frames[0], class_id=1, value=.9, vector=(1., 0.)),
        _score(frames[1], class_id=2, value=0., vector=(0., 1.), rescue=True),
        _score(frames[2], class_id=2, value=.7, vector=(-1., 0.)),
    ))
    command, engine = _command(), _RecordingHybrid()
    service = ProductionSelectionService(engine=engine, soft_quota_context_builder=_builder(tmp_path, frames))

    first = service(PipelineContext("lius-rescue", command, None, {}), scoring)["selection"]
    second = service(PipelineContext("lius-rescue", command, None, {}), scoring)["selection"]

    assert engine.configs[-1].constraints.soft_quota_context is not None
    assert first.selected_frame_ids == second.selected_frame_ids
    assert len(first.selected_frame_ids) == 2
    assert command.selection.constraints.soft_quota_context is None


def test_random_selection_does_not_build_soft_quota_context_and_is_seeded() -> None:
    frames = (_frame("U1"), _frame("U2"), _frame("U3"))
    scoring = ProductionScoringResult(tuple(
        _score(frame, class_id=index + 1, value=.9 - index / 10, vector=vector)
        for index, (frame, vector) in enumerate(zip(frames, ((1., 0.), (0., 1.), (-1., 0.)), strict=True))
    ))
    command = _command(SelectionStrategy.RANDOM)
    service = ProductionSelectionService(soft_quota_context_builder=_FailingBuilder())

    first = service(PipelineContext("random", command, None, {}), scoring)["selection"]
    second = service(PipelineContext("random", command, None, {}), scoring)["selection"]

    assert first.selected_frame_ids == second.selected_frame_ids
    assert len(first.selected_frame_ids) == 2
