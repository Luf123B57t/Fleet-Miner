from dataclasses import replace
from types import SimpleNamespace

import pytest

from fleet_miner.application.ports import (
    CreateRunCommand,
    EncoderConfigCommand,
    ModelConfigCommand,
    PrivacyConfigCommand,
    QualityConfigCommand,
    SelectionConfigCommand,
    SelectionConstraintsCommand,
    SelectionWeightsCommand,
)
from fleet_miner.application.selection_normalization_lifecycle import SelectionNormalizationLifecycleService
from fleet_miner.domain.enums import DatasetOrganization, PerceptionTask, SelectionStrategy
from fleet_miner.domain.models import AnnotationProvenance, DatasetPartition, FrameRecord
from fleet_miner.inference.embedding import EmbeddingResult, EncoderMetadata


class _Datasets:
    def __init__(self, frames):
        self.frames = frames

    def list_frame_records(self, _):
        return self.frames

    def get_dataset(self, _):
        return {"source_uri": "."}


class _Extractor:
    def __init__(self, embeddings):
        self.embeddings = embeddings

    def encode_batch(self, frames):
        return tuple(self.embeddings[frame.frame_id] for frame in frames)


def _command() -> CreateRunCommand:
    return CreateRunCommand(
        name="normalizer", dataset_id="dataset",
        model=ModelConfigCommand(model_version="v11", device="CPU", batch_size=1, perception_task=PerceptionTask.DETECTION, model_id="yolo11s", model_family="YOLO"),
        encoder=EncoderConfigCommand("OpenCLIP-ViT-B-32", "v1", 3, True), quality=QualityConfigCommand(),
        privacy=PrivacyConfigCommand("PUBLIC_DATA", True),
        selection=SelectionConfigCommand(SelectionStrategy.HYBRID, 1, 1, "test", SelectionWeightsCommand(.5, 0, .5, 0), SelectionConstraintsCommand()),
        partition_id="partition-test",
    )


def _service(tmp_path):
    frames = tuple(FrameRecord(dataset_id="dataset", frame_id=f"l-{index}", native_id=f"l-{index}", image_uri=str(tmp_path / f"l-{index}.jpg")) for index in range(3))
    partition = DatasetPartition(
        perception_task=PerceptionTask.DETECTION, organization=DatasetOrganization.MIXED,
        current_dataset_id="dataset", labeled_frame_ids=tuple(frame.frame_id for frame in frames), unlabeled_frame_ids=("u-1",),
        annotation_provenance=AnnotationProvenance(source_kind="test"),
    )
    command = replace(_command(), partition_id=partition.partition_id)
    metadata = EncoderMetadata("OpenCLIP-ViT-B-32", "v1", "encoder-hash", expected_dimension=3)
    embeddings = {
        "l-0": EmbeddingResult("dataset", "l-0", (1.0, 0.0, 0.0), metadata),
        "l-1": EmbeddingResult("dataset", "l-1", (0.0, 1.0, 0.0), metadata),
        "l-2": EmbeddingResult("dataset", "l-2", (0.8, 0.6, 0.0), metadata),
    }
    return command, SelectionNormalizationLifecycleService(
        datasets=_Datasets(frames), partitions=SimpleNamespace(get=lambda _: partition),
        repository=tmp_path / "selection-normalizers", embedding_extractor=_Extractor(embeddings), encoder_config_hash="encoder-hash",
    )


def test_rarity_is_pending_then_built_from_l_and_reused(tmp_path):
    command, service = _service(tmp_path)
    pending = service.inspect(command)
    assert pending.novelty.status == "not_required"
    assert pending.rarity.status == "pending_build"

    bound = service.bind_for_run(command=command)
    assert bound.rarity.status == "ready"
    assert bound.rarity.normalizer is not None
    assert bound.rarity.normalizer.reference_type == "current_pool"
    assert bound.rarity.normalizer.config_version == "clip-knn-k20-frozen-percentile-lcal-v2"
    artifact = next((tmp_path / "selection-normalizers").glob("*.json"))
    assert '"fit_source":"labeled_calibration_pool"' in artifact.read_text(encoding="utf-8")
    assert service.inspect(command).rarity.status == "ready"


def test_pending_build_reports_friendly_scale_preparation_once(tmp_path):
    command, service = _service(tmp_path)
    events = []

    service.bind_for_run(command=command, progress_callback=lambda **detail: events.append(detail))

    assert events == [{"substage": "scoring_prepare_rarity_scale"}]
    service.bind_for_run(command=command, progress_callback=lambda **detail: events.append(detail))
    assert events == [{"substage": "scoring_prepare_rarity_scale"}]


def test_rarity_uses_no_runtime_u_identity_material(tmp_path):
    command, service = _service(tmp_path)
    first = service.bind_for_run(command=command).rarity.normalizer
    changed_u = replace(command, selection=replace(command.selection, top_k=1))
    second = service.bind_for_run(command=changed_u).rarity.normalizer
    assert second is not None and first is not None
    assert second.calibration_id == first.calibration_id
    assert second.q_low_value == pytest.approx(first.q_low_value)
    assert second.q_high_value == pytest.approx(first.q_high_value)


def test_novelty_blocks_known_memory_overlap_with_l(tmp_path):
    command, service = _service(tmp_path)
    novelty_command = replace(
        command,
        selection=replace(command.selection, weights=SelectionWeightsCommand(.5, .3, .2, 0)),
    )
    overlapping_memory = SimpleNamespace(
        manifest_hash="known-memory-hash",
        entries=(
            EmbeddingResult(
                "known", "l-0", (1.0, 0.0, 0.0),
                EncoderMetadata("OpenCLIP-ViT-B-32", "v1", "encoder-hash", expected_dimension=3),
            ),
        ),
    )

    inspection = service.inspect(novelty_command, known_memory=overlapping_memory)
    assert inspection.novelty.status == "blocked"
    assert inspection.novelty.blocker_reason.startswith("KNOWN_MEMORY_LABELED_OVERLAP")
