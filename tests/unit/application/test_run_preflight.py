import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import fleet_miner.application.model_factory as model_factory
from fleet_miner.application.model_verification import ModelVerificationError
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
from fleet_miner.application.preflight import ProductionRunPreflightValidator, RunPreflightService
from fleet_miner.application.production_services import load_frozen_normalizer
from fleet_miner.application.run_service import RunService
from fleet_miner.application.selection_normalization_lifecycle import (
    SelectionNormalizationInspection,
    SelectionNormalizerResolution,
)
from fleet_miner.domain.enums import DatasetOrganization, PerceptionTask, SelectionStrategy
from fleet_miner.domain.models import AnnotationProvenance, DatasetPartition
from fleet_miner.inference.embedding import OpenCLIPRuntimeUnavailableError


class _Datasets:
    def get_dataset(self, _: str):
        return object()

    def list_frame_records(self, _: str):
        return [
            SimpleNamespace(frame_id="frame-0", task_capabilities=None, ground_truth_refs={PerceptionTask.DETECTION: ()}),
            SimpleNamespace(frame_id="frame-1", task_capabilities=None, ground_truth_refs=None),
            SimpleNamespace(frame_id="frame-2", task_capabilities=None, ground_truth_refs=None),
        ]


class _Partitions:
    _partition = DatasetPartition(
        perception_task=PerceptionTask.DETECTION,
        organization=DatasetOrganization.MIXED,
        current_dataset_id="dataset",
        labeled_frame_ids=("frame-0",),
        unlabeled_frame_ids=("frame-1", "frame-2"),
        annotation_provenance=AnnotationProvenance(source_kind="test"),
    )

    def get(self, _: str):
        return self._partition

    def get_metadata(self, _: str):
        return {"production_eligible": True}


class _Calibration:
    def __init__(self, available: bool) -> None:
        self.available = available

    def resolve(self, **_):
        if not self.available:
            return None, None
        return object(), SimpleNamespace(artifact=SimpleNamespace(kind="lius"))


def _command(tmp_path: Path, *, family="DETR", version="detr", model_id="detr-resnet-50", checkpoint=True, reference=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    checkpoint_ref = tmp_path / "model"
    if checkpoint:
        if family == "YOLO":
            checkpoint_ref = tmp_path / "model.pt"
            checkpoint_ref.write_bytes(b"checkpoint")
        else:
            checkpoint_ref.mkdir(exist_ok=True)
            for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
                (checkpoint_ref / name).write_text("{}", encoding="utf-8")
    embedding = tmp_path / "embedding.pt"
    embedding.write_bytes(b"embedding")
    return CreateRunCommand(
        name="preflight",
        dataset_id="dataset",
        model=ModelConfigCommand(
            model_version=version,
            device="CPU",
            batch_size=1,
            perception_task=PerceptionTask.DETECTION,
            model_id=model_id,
            model_family=family,
            checkpoint_ref=str(checkpoint_ref),
        ),
        encoder=EncoderConfigCommand("OpenCLIP-ViT-B-32", "v1", 512, True),
        quality=QualityConfigCommand(),
        privacy=PrivacyConfigCommand("PUBLIC_DATA", True),
        selection=SelectionConfigCommand(
            SelectionStrategy.HYBRID,
            2,
            42,
            "hybrid-v1",
            SelectionWeightsCommand(0.5, 0.3, 0.2, 0.0),
            SelectionConstraintsCommand(),
        ),
        reference_set_ref=reference,
        partition_id="partition-test",
    ), SimpleNamespace(device="cpu", calibration_dir=str(tmp_path), embedding_checkpoint_ref=str(embedding))


def _service(tmp_path: Path, *, calibration=None):
    command, settings = _command(tmp_path)
    validator = ProductionRunPreflightValidator(
        datasets=_Datasets(),
        settings=settings,
        partitions=_Partitions(), calibration_resolver=calibration,
        normalizer_loader=lambda *_args, **_kwargs: SimpleNamespace(
            encoder_name="OpenCLIP-ViT-B-32", encoder_version="v1", encoder_config_hash=None
        ),
    )
    return RunPreflightService(validator)


def _known_memory(path: Path) -> None:
    vector = [0.0] * 512
    vector[0] = 1.0
    payload = {
        "schema_version": "known-memory/1",
        "reference_set_id": "known",
        "reference_set_version": "v1",
        "encoder_name": "OpenCLIP-ViT-B-32",
        "encoder_version": "v1",
        "encoder_config_hash": "known-encoder-config",
        "embedding_dimension": 512,
        "dtype": "float32",
        "normalization": "l2",
        "entries": [{"dataset_id": "known", "frame_id": "known", "vector": vector}],
    }
    payload["manifest_hash"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_detr_without_reference_is_ready_and_renormalizes_weights(tmp_path: Path) -> None:
    command, _ = _command(tmp_path)
    readiness = _service(tmp_path).preflight(command)

    assert readiness.ready is True
    assert readiness.novelty_status == "disabled"
    assert readiness.requested_weights.novelty == 0.3
    assert readiness.effective_weights.uncertainty == pytest.approx(5 / 7)
    assert readiness.effective_weights.rarity == pytest.approx(2 / 7)
    assert any(check.code == "CALIBRATION" and check.status == "not_required" for check in readiness.checks)


def test_random_selection_is_ready_without_known_reference(tmp_path: Path) -> None:
    command, _ = _command(tmp_path)
    command = replace(command, selection=replace(
        command.selection, strategy=SelectionStrategy.RANDOM, config_version="random-v1",
    ))
    readiness = _service(tmp_path).preflight(command)

    assert readiness.ready is True
    assert any(check.code == "SELECTION" and check.status == "ready" for check in readiness.checks)


def test_no_reference_rarity_normalizer_is_nonblocking_pending_build(tmp_path: Path) -> None:
    command, settings = _command(tmp_path)

    class Lifecycle:
        def inspect(self, _command, *, known_memory=None):
            assert known_memory is None
            return SelectionNormalizationInspection(
                novelty=SelectionNormalizerResolution("novelty", "not_required"),
                rarity=SelectionNormalizerResolution("rarity", "pending_build"),
            )

    readiness = RunPreflightService(
        ProductionRunPreflightValidator(
            datasets=_Datasets(), settings=settings, partitions=_Partitions(),
            selection_normalization_lifecycle_service=Lifecycle(),
        )
    ).preflight(command)

    checks = {check.code: check for check in readiness.checks}
    assert readiness.ready is True
    assert checks["ENCODER"].status == "ready"
    assert checks["KNOWN_REFERENCE"].status == "disabled"
    assert checks["NOVELTY_NORMALIZATION"].status == "not_required"
    assert checks["RARITY_NORMALIZATION"].status == "pending_build"
    assert checks["RARITY_NORMALIZATION"].blocking is False


@pytest.mark.parametrize("available", [False, True])
def test_yolo_calibration_is_reported_as_g3_work_not_a_g2_blocker(tmp_path: Path, available: bool) -> None:
    command, settings = _command(tmp_path, family="YOLO", version="v11", model_id="yolo11s")
    validator = ProductionRunPreflightValidator(
            datasets=_Datasets(), settings=settings, partitions=_Partitions(), calibration_resolver=_Calibration(available),
        normalizer_loader=lambda *_args, **_kwargs: SimpleNamespace(encoder_name="OpenCLIP-ViT-B-32", encoder_version="v1", encoder_config_hash=None),
    )
    readiness = RunPreflightService(validator).preflight(command)

    calibration = next(check for check in readiness.checks if check.code == "CALIBRATION")
    assert calibration.status == "pending_build"
    assert calibration.blocking is False
    assert readiness.ready is True


def test_yolo_preflight_rejects_physical_batch_size_two(tmp_path: Path) -> None:
    command, settings = _command(tmp_path, family="YOLO", version="v11", model_id="yolo11s")
    command = replace(command, model=replace(command.model, batch_size=2))
    readiness = RunPreflightService(
        ProductionRunPreflightValidator(datasets=_Datasets(), settings=settings, partitions=_Partitions())
    ).preflight(command)

    assert readiness.ready is False
    assert "UNSUPPORTED_BATCH_SIZE" in readiness.blocking_reasons


def test_invalid_known_reference_blocks_without_changing_requested_weights(tmp_path: Path) -> None:
    command, settings = _command(tmp_path, reference=str(tmp_path / "missing-memory.json"))
    validator = ProductionRunPreflightValidator(
        datasets=_Datasets(), settings=settings, partitions=_Partitions(),
        normalizer_loader=lambda *_args, **_kwargs: SimpleNamespace(encoder_name="OpenCLIP-ViT-B-32", encoder_version="v1", encoder_config_hash=None),
    )
    readiness = RunPreflightService(validator).preflight(command)

    assert readiness.ready is False
    assert "KNOWN_MEMORY_INVALID" in readiness.blocking_reasons
    assert readiness.requested_weights.novelty == 0.3


def test_valid_known_reference_enables_novelty(tmp_path: Path) -> None:
    reference = tmp_path / "known-memory.json"
    _known_memory(reference)
    command, settings = _command(tmp_path, reference=str(reference))
    validator = ProductionRunPreflightValidator(
        datasets=_Datasets(), settings=settings, partitions=_Partitions(),
        normalizer_loader=lambda *_args, **_kwargs: SimpleNamespace(encoder_name="OpenCLIP-ViT-B-32", encoder_version="v1", encoder_config_hash=None),
    )
    readiness = RunPreflightService(validator).preflight(command)

    assert readiness.ready is True
    assert readiness.novelty_status == "enabled"
    assert readiness.effective_weights.novelty == 0.3


@pytest.mark.parametrize(("family", "version"), [("YOLO", "v13"), ("DETR", "rt-detr")])
def test_unavailable_versions_skip_checkpoint_validation(tmp_path: Path, family: str, version: str) -> None:
    command, settings = _command(tmp_path, family=family, version=version, model_id="wrong", checkpoint=False)
    validator = ProductionRunPreflightValidator(datasets=_Datasets(), settings=settings, partitions=_Partitions())
    called = False

    def checkpoint(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("checkpoint validation must not run")

    validator.validate_checkpoint_and_device = checkpoint  # type: ignore[method-assign]
    readiness = RunPreflightService(validator).preflight(command)

    assert readiness.ready is False
    assert readiness.blocking_reasons[0] == "UNSUPPORTED_MODEL_VERSION"
    assert called is False


@pytest.mark.parametrize(
    ("task", "family", "version", "model_id"),
    (
        (PerceptionTask.SEGMENTATION, "Mask2Former", "swin-s-ade20k", "mask2former-swin-s-ade20k"),
        (PerceptionTask.DEPTH, "Depth Anything", "v2-metric-small-indoor", "depth-anything-v2-metric-small-indoor"),
    ),
)
def test_unavailable_new_model_families_cannot_pass_backend_preflight(
    tmp_path: Path, task: PerceptionTask, family: str, version: str, model_id: str
) -> None:
    command, settings = _command(tmp_path, checkpoint=False)
    command = replace(command, model=replace(
        command.model, perception_task=task, model_family=family, model_version=version, model_id=model_id,
    ))
    partitions = SimpleNamespace(
        get=lambda _: _Partitions._partition.model_copy(update={"perception_task": task}),
        get_metadata=lambda _: {"production_eligible": True},
    )
    readiness = RunPreflightService(
        ProductionRunPreflightValidator(datasets=_Datasets(), settings=settings, partitions=partitions)
    ).preflight(command)

    assert readiness.ready is False
    assert "UNSUPPORTED_MODEL_VERSION" in readiness.blocking_reasons


@pytest.mark.parametrize(
    ("task", "family", "version", "model_id"),
    (
        (PerceptionTask.SEGMENTATION, "Mask2Former", "swin-s-ade20k", "mask2former-swin-s-ade20k"),
        (PerceptionTask.DEPTH, "Depth Anything", "v2-metric-small-indoor", "depth-anything-v2-metric-small-indoor"),
    ),
)
def test_unavailable_new_model_families_cannot_create_a_run(
    tmp_path: Path, task: PerceptionTask, family: str, version: str, model_id: str
) -> None:
    command, settings = _command(tmp_path, checkpoint=False)
    command = replace(command, model=replace(
        command.model, perception_task=task, model_family=family, model_version=version, model_id=model_id,
    ))

    class Repository:
        def get(self, _):
            raise KeyError

        def save(self, _):
            pytest.fail("unavailable model must not create a run")

    validator = ProductionRunPreflightValidator(datasets=_Datasets(), settings=settings, partitions=_Partitions())
    with pytest.raises(Exception, match="UNSUPPORTED_MODEL_PROFILE"):
        RunService(Repository(), SimpleNamespace(), preflight_validator=validator.validate_model_profile).create_run(command, "tester")


def test_model_id_mismatch_and_missing_checkpoint_are_structured(tmp_path: Path) -> None:
    mismatch, _ = _command(tmp_path, model_id="yolo11s")
    mismatch_readiness = _service(tmp_path).preflight(mismatch)
    assert "MODEL_ID_MISMATCH" in mismatch_readiness.blocking_reasons

    missing, settings = _command(tmp_path / "missing", checkpoint=False)
    validator = ProductionRunPreflightValidator(datasets=_Datasets(), settings=settings, partitions=_Partitions())
    missing_readiness = RunPreflightService(validator).preflight(missing)
    assert "MODEL_CHECKPOINT_UNAVAILABLE" in missing_readiness.blocking_reasons


def test_preflight_blocks_explicit_cuda_when_runtime_is_unavailable(tmp_path: Path, monkeypatch) -> None:
    command, _ = _command(tmp_path)
    command = replace(command, model=replace(command.model, device="CUDA"))
    monkeypatch.setattr(model_factory, "cuda_is_available", lambda: False)

    readiness = _service(tmp_path).preflight(command)

    assert "DEVICE_UNAVAILABLE" in readiness.blocking_reasons


def test_preflight_reports_shared_model_verification_blocker(tmp_path: Path) -> None:
    command, settings = _command(tmp_path)

    class Verifier:
        def require_verified_model_config(self, _):
            raise ModelVerificationError("MODEL_CAPABILITY_MISMATCH", "fixture capability mismatch")

    validator = ProductionRunPreflightValidator(
        datasets=_Datasets(), settings=settings, partitions=_Partitions(), model_verification_service=Verifier(),
        normalizer_loader=lambda *_args, **_kwargs: SimpleNamespace(encoder_name="OpenCLIP-ViT-B-32", encoder_version="v1", encoder_config_hash=None),
    )
    readiness = RunPreflightService(validator).preflight(command)

    assert "MODEL_CAPABILITY_MISMATCH" in readiness.blocking_reasons


def test_preflight_never_resolves_a_production_model_factory(tmp_path: Path, monkeypatch) -> None:
    from fleet_miner.application.dispatcher import LocalRunDispatcher
    from fleet_miner.application.model_factory import ProductionModelFactoryRegistry
    from fleet_miner.application.run_service import RunService
    from fleet_miner.storage.artifacts import PipelineArtifactWriter

    command, _ = _command(tmp_path)
    monkeypatch.setattr(
        ProductionModelFactoryRegistry,
        "resolve",
        lambda *_args, **_kwargs: pytest.fail("preflight must not resolve a model"),
    )
    monkeypatch.setattr(RunService, "create_run", lambda *_args, **_kwargs: pytest.fail("preflight must not create a run"))
    monkeypatch.setattr(LocalRunDispatcher, "submit", lambda *_args, **_kwargs: pytest.fail("preflight must not dispatch"))
    monkeypatch.setattr(PipelineArtifactWriter, "write", lambda *_args, **_kwargs: pytest.fail("preflight must not write artifacts"))

    readiness = _service(tmp_path).preflight(command)

    assert readiness.ready is True


def test_normalizer_identity_accepts_renamed_same_bytes_and_rejects_different_weights(tmp_path: Path) -> None:
    from fleet_miner.inference.embedding import PRODUCTION_ENCODER_NAME, resolve_production_image_encoder

    calibrated = tmp_path / "calibrated" / "ViT-B-32-openclip-state-dict.pth"
    runtime = tmp_path / "runtime" / "open_clip_pytorch_model.bin"
    calibrated.parent.mkdir()
    runtime.parent.mkdir()
    calibrated.write_bytes(b"same weights")
    runtime.write_bytes(b"same weights")
    calibrated_hash = resolve_production_image_encoder(
        encoder_name=PRODUCTION_ENCODER_NAME,
        pretrained_tag="local-checkpoint",
        encoder_version="v1",
        checkpoint_ref=str(calibrated),
    ).metadata.config_hash
    profile = {
        "calibration_id": "test-rarity",
        "config_version": "knn-k20-percentile-v1",
        "reference_type": "current_pool",
        "encoder_name": PRODUCTION_ENCODER_NAME,
        "encoder_version": "v1",
        "encoder_config_hash": calibrated_hash,
        "q_low_value": 0.1,
        "q_high_value": 0.2,
    }
    (tmp_path / "rarity.json").write_text(json.dumps(profile), encoding="utf-8")
    command, settings = _command(tmp_path)
    settings.embedding_checkpoint_ref = str(runtime)
    runtime_hash = resolve_production_image_encoder(
        encoder_name=PRODUCTION_ENCODER_NAME,
        pretrained_tag="local-checkpoint",
        encoder_version="v1",
        checkpoint_ref=str(runtime),
    ).metadata.config_hash
    validator = ProductionRunPreflightValidator(
        datasets=_Datasets(), settings=settings, partitions=_Partitions(),
        normalizer_loader=load_frozen_normalizer, encoder_config_hash=runtime_hash,
    )

    assert RunPreflightService(validator).preflight(command).ready is True

    runtime.write_bytes(b"different weights")
    changed_hash = resolve_production_image_encoder(
        encoder_name=PRODUCTION_ENCODER_NAME,
        pretrained_tag="local-checkpoint",
        encoder_version="v1",
        checkpoint_ref=str(runtime),
    ).metadata.config_hash
    changed = ProductionRunPreflightValidator(
        datasets=_Datasets(), settings=settings, partitions=_Partitions(),
        normalizer_loader=load_frozen_normalizer, encoder_config_hash=changed_hash,
    )
    readiness = RunPreflightService(changed).preflight(command)

    # Legacy global profiles are intentionally ignored: a new identity-addressed
    # L-calibrated profile will be built at run start for the changed encoder.
    assert readiness.ready is True


def test_preflight_blocks_when_openclip_runtime_probe_fails(tmp_path: Path) -> None:
    command, settings = _command(tmp_path)

    def missing_runtime() -> None:
        raise OpenCLIPRuntimeUnavailableError("OpenCLIP runtime dependency is unavailable: open_clip")

    validator = ProductionRunPreflightValidator(
        datasets=_Datasets(), settings=settings, partitions=_Partitions(),
        normalizer_loader=lambda *_args, **_kwargs: SimpleNamespace(
            encoder_name="OpenCLIP-ViT-B-32", encoder_version="v1", encoder_config_hash=None
        ),
        openclip_runtime_probe=missing_runtime,
    )
    readiness = RunPreflightService(validator).preflight(command)

    blocker = next(check for check in readiness.checks if check.code == "OPENCLIP_RUNTIME_UNAVAILABLE")
    assert blocker.status == "blocked"
    assert blocker.blocking is True
    assert readiness.ready is False
