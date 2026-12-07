from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import fleet_miner.application.model_factory as model_factory
import fleet_miner.application.model_verification as model_verification
from fleet_miner.application.calibration_lifecycle import ProductionCalibrationLifecycleService
from fleet_miner.application.model_verification import ModelVerificationService
from fleet_miner.application.model_factory import ProductionModelFactoryRegistry
from fleet_miner.application.ports import ModelConfigCommand, VerifyModelCommand
from fleet_miner.application.production_profiles import (
    get_production_profile_by_model_id,
    model_families_for_task,
)
from fleet_miner.application.production_services import ProductionUncertaintyResolver
from fleet_miner.domain.enums import DatasetOrganization, PerceptionTask
from fleet_miner.domain.models import AnnotationProvenance, DatasetPartition, FrameRecord
from fleet_miner.inference.models import DetectionCapabilities, DetectionSuppressionMode
from fleet_miner.scoring.model_risk.calibration import LocalCalibrationRepository


def _transformer_checkpoint(root: Path, model_id: str) -> Path:
    root.mkdir()
    config = {
        "detr-resnet-50": {"model_type": "detr", "backbone": "resnet50"},
        "segformer-b0-ade512": {"model_type": "segformer", "hidden_sizes": [32, 64, 160, 256]},
        "segformer-b1-ade512": {"model_type": "segformer", "architectures": ["SegformerForSemanticSegmentation"], "num_labels": 150, "hidden_sizes": [64, 128, 320, 512], "depths": [2, 2, 2, 2], "decoder_hidden_size": 256, "num_attention_heads": [1, 2, 5, 8]},
        "segformer-b2-ade512": {"model_type": "segformer", "architectures": ["SegformerForSemanticSegmentation"], "num_labels": 150, "hidden_sizes": [64, 128, 320, 512], "depths": [3, 4, 6, 3], "decoder_hidden_size": 768, "num_attention_heads": [1, 2, 5, 8]},
        "segformer-b3-ade512": {"model_type": "segformer", "architectures": ["SegformerForSemanticSegmentation"], "num_labels": 150, "hidden_sizes": [64, 128, 320, 512], "depths": [3, 4, 18, 3], "decoder_hidden_size": 768, "num_attention_heads": [1, 2, 5, 8]},
        "segformer-b4-ade512": {"model_type": "segformer", "architectures": ["SegformerForSemanticSegmentation"], "num_labels": 150, "hidden_sizes": [64, 128, 320, 512], "depths": [3, 8, 27, 3], "decoder_hidden_size": 768, "num_attention_heads": [1, 2, 5, 8]},
        "depth-anything-v2-small": {"model_type": "depth_anything"},
        "depth-anything-v2-base": {"model_type": "depth_anything", "backbone_config": {"hidden_size": 768}, "neck_hidden_sizes": [96, 192, 384, 768], "reassemble_hidden_size": 768},
        "depth-anything-v2-large": {"model_type": "depth_anything", "backbone_config": {"hidden_size": 1024}, "neck_hidden_sizes": [256, 512, 1024, 1024], "reassemble_hidden_size": 1024},
    }[model_id]
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    processor = {"size": {"height": 512, "width": 512}} if model_id.startswith("segformer-b") and model_id != "segformer-b0-ade512" else {}
    (root / "preprocessor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"weights")
    return root


def _deeplab_checkpoint(path: Path, model_id: str) -> Path:
    stages = {
        "deeplabv3-resnet50": (3, 4, 6, 3),
        "deeplabv3-resnet101": (3, 4, 23, 3),
    }
    state = {
        "classifier.4.weight": torch.zeros((3, 256, 1, 1)),
        "classifier.4.bias": torch.zeros(3),
        "classifier.0.project.0.weight": torch.zeros((256, 256, 1, 1)),
        "classifier.1.weight": torch.zeros((256, 256, 3, 3)),
    }
    if model_id in stages:
        state["backbone.conv1.weight"] = torch.zeros((64, 3, 7, 7))
        for stage, count in enumerate(stages[model_id], start=1):
            for index in range(count):
                state[f"backbone.layer{stage}.{index}.conv1.weight"] = torch.zeros(1)
    else:
        state["backbone.0.0.weight"] = torch.zeros(1)
        state["backbone.1.block.0.0.weight"] = torch.zeros(1)
    torch.save({"state_dict": state}, path)
    return path


@pytest.fixture(autouse=True)
def _mock_new_transformer_weight_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    def load(root: Path, profile):
        payload = json.loads((root / "config.json").read_text(encoding="utf-8"))
        return SimpleNamespace(depth_estimation_type=payload.get("depth_estimation_type", "relative"))

    monkeypatch.setattr(model_factory, "_load_new_transformers_model", load)
    monkeypatch.setattr(model_factory, "_load_torchvision_deeplab_weights", lambda *_: object())


def _yolo_checkpoint(
    tmp_path: Path,
    monkeypatch,
    *,
    task: str = "detect",
    scale: str = "s",
    yaml_file: str | None = "yolo11.yaml",
) -> Path:
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"metadata-is-mocked")
    yaml = {"scale": scale}
    if yaml_file is not None:
        yaml["yaml_file"] = yaml_file
    payload = {"task": task, "model": SimpleNamespace(task=task, yaml=yaml)}
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: payload)
    return checkpoint


def _yolo_metadata_payload(
    *,
    payload_task: object = None,
    model_task: object = None,
    train_args: object = None,
    model_args: object = None,
    scale: str = "s",
    yaml_file: str = "yolo11.yaml",
) -> dict[str, object]:
    model = SimpleNamespace(task=model_task, yaml={"scale": scale, "yaml_file": yaml_file})
    if model_args is not None:
        model.args = model_args
    payload: dict[str, object] = {"model": model}
    if payload_task is not None:
        payload["task"] = payload_task
    if train_args is not None:
        payload["train_args"] = train_args
    return payload


def _yolo_checkpoint_with_payload(tmp_path: Path, monkeypatch, payload: object, *, name: str = "checkpoint.pt") -> Path:
    checkpoint = tmp_path / name
    checkpoint.write_bytes(b"metadata-is-mocked")
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: payload)
    return checkpoint


@pytest.mark.parametrize(
    ("model_id", "task"),
    (
        ("detr-resnet-50", PerceptionTask.DETECTION),
        ("segformer-b0-ade512", PerceptionTask.SEGMENTATION),
        ("segformer-b1-ade512", PerceptionTask.SEGMENTATION),
        ("segformer-b2-ade512", PerceptionTask.SEGMENTATION),
        ("segformer-b3-ade512", PerceptionTask.SEGMENTATION),
        ("segformer-b4-ade512", PerceptionTask.SEGMENTATION),
        ("depth-anything-v2-small", PerceptionTask.DEPTH),
        ("depth-anything-v2-base", PerceptionTask.DEPTH),
        ("depth-anything-v2-large", PerceptionTask.DEPTH),
    ),
)
def test_other_supported_profiles_verify_without_inference(tmp_path: Path, model_id: str, task: PerceptionTask) -> None:
    checkpoint = _transformer_checkpoint(tmp_path / model_id, model_id)

    result = ModelVerificationService().verify(
        VerifyModelCommand(model_id=model_id, checkpoint_ref=str(checkpoint), device="CPU", perception_task=task)
    )

    assert result.verified is True
    assert result.task is task
    assert result.verified_capabilities is not None
    assert result.verification_fingerprint


def test_server_verification_evidence_reuses_one_heavy_check_for_verify_preflight_and_create(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = _transformer_checkpoint(tmp_path / "segformer-b1", "segformer-b1-ade512")
    command = VerifyModelCommand("segformer-b1-ade512", str(checkpoint), "CPU", PerceptionTask.SEGMENTATION)
    calls = 0
    original = model_verification.validate_model_checkpoint_semantics

    def heavy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(model_verification, "validate_model_checkpoint_semantics", heavy)
    service = ModelVerificationService()
    assert service.verify(command).verified
    model = ModelConfigCommand("b1-ade512", "CPU", 1, PerceptionTask.SEGMENTATION, "segformer-b1-ade512", "SegFormer", str(checkpoint), uncertainty_method="pixel_entropy_gmm_all")
    assert service.require_verified_model_config(model).verified
    assert service.require_verified_model_config(model).verified
    assert calls == 1


def test_verification_evidence_is_single_flight_for_concurrent_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = _transformer_checkpoint(tmp_path / "segformer-b1", "segformer-b1-ade512")
    command = VerifyModelCommand("segformer-b1-ade512", str(checkpoint), "CPU", PerceptionTask.SEGMENTATION)
    calls = 0
    original = model_verification.validate_model_checkpoint_semantics

    def heavy(*args, **kwargs):
        nonlocal calls
        calls += 1
        time.sleep(0.05)
        return original(*args, **kwargs)

    monkeypatch.setattr(model_verification, "validate_model_checkpoint_semantics", heavy)
    service = ModelVerificationService()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(service.verify, (command, command)))
    assert all(result.verified for result in results)
    assert calls == 1


def test_verification_evidence_cache_misses_when_checkpoint_source_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = _transformer_checkpoint(tmp_path / "segformer-b1", "segformer-b1-ade512")
    command = VerifyModelCommand("segformer-b1-ade512", str(checkpoint), "CPU", PerceptionTask.SEGMENTATION)
    calls = 0
    original = model_verification.validate_model_checkpoint_semantics

    def heavy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(model_verification, "validate_model_checkpoint_semantics", heavy)
    service = ModelVerificationService()
    assert service.verify(command).verified
    config = checkpoint / "config.json"
    config.write_text(config.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert service.verify(command).verified
    assert calls == 2


@pytest.mark.parametrize(
    ("checkpoint_model_id", "requested_model_id", "task"),
    (
        ("segformer-b1-ade512", "segformer-b2-ade512", PerceptionTask.SEGMENTATION),
        ("segformer-b2-ade512", "segformer-b3-ade512", PerceptionTask.SEGMENTATION),
        ("segformer-b3-ade512", "segformer-b4-ade512", PerceptionTask.SEGMENTATION),
        ("depth-anything-v2-small", "depth-anything-v2-base", PerceptionTask.DEPTH),
        ("depth-anything-v2-base", "depth-anything-v2-large", PerceptionTask.DEPTH),
    ),
)
def test_exact_transformer_profiles_reject_sibling_config(
    tmp_path: Path, checkpoint_model_id: str, requested_model_id: str, task: PerceptionTask
) -> None:
    checkpoint = _transformer_checkpoint(tmp_path / checkpoint_model_id, checkpoint_model_id)

    result = ModelVerificationService().verify(
        VerifyModelCommand(model_id=requested_model_id, checkpoint_ref=str(checkpoint), device="CPU", perception_task=task)
    )

    assert result.verified is False
    assert result.blocker_code == "MODEL_ARCHITECTURE_MISMATCH"


@pytest.mark.parametrize(
    ("model_id", "version"),
    (
        ("deeplabv3-resnet50", "v3-resnet50"),
        ("deeplabv3-resnet101", "v3-resnet101"),
        ("deeplabv3-mobilenet-v3-large", "v3-mobilenet-v3-large"),
    ),
)
def test_torchvision_deeplabv3_profiles_verify_exact_local_state_dict(tmp_path: Path, model_id: str, version: str) -> None:
    checkpoint = _deeplab_checkpoint(tmp_path / f"{model_id}.pth", model_id)
    result = ModelVerificationService().verify(
        VerifyModelCommand(model_id, str(checkpoint), "CPU", PerceptionTask.SEGMENTATION)
    )
    assert result.verified is True
    assert result.checkpoint_layout == "torchvision_state_dict_pth"


@pytest.mark.parametrize(
    ("checkpoint_id", "requested_id"),
    (
        ("deeplabv3-resnet50", "deeplabv3-resnet101"),
        ("deeplabv3-resnet101", "deeplabv3-resnet50"),
        ("deeplabv3-mobilenet-v3-large", "deeplabv3-resnet50"),
    ),
)
def test_torchvision_deeplabv3_verifier_rejects_sibling_topology(
    tmp_path: Path, checkpoint_id: str, requested_id: str
) -> None:
    checkpoint = _deeplab_checkpoint(tmp_path / "checkpoint.pth", checkpoint_id)
    result = ModelVerificationService().verify(
        VerifyModelCommand(requested_id, str(checkpoint), "CPU", PerceptionTask.SEGMENTATION)
    )
    assert result.blocker_code == "MODEL_ARCHITECTURE_MISMATCH"


@pytest.mark.parametrize(
    ("model_id", "version"),
    (
        ("deeplabv3-resnet50", "v3-resnet50"),
        ("deeplabv3-resnet101", "v3-resnet101"),
        ("deeplabv3-mobilenet-v3-large", "v3-mobilenet-v3-large"),
    ),
)
def test_deeplabv3_contract_reaches_exact_factory_risk_and_calibration_identity(
    tmp_path: Path, model_id: str, version: str
) -> None:
    checkpoint = _deeplab_checkpoint(tmp_path / f"{model_id}.pth", model_id)
    profile = get_production_profile_by_model_id(model_id)
    model = ModelConfigCommand(
        version, "CPU", 1, PerceptionTask.SEGMENTATION, model_id, "DeepLab", str(checkpoint),
        uncertainty_method="pixel_entropy_gmm_all",
    )
    verification = ModelVerificationService().verify_model_config(model)
    assert verification.verified is True
    adapter = ProductionModelFactoryRegistry().resolve(model)
    assert (adapter.model_id, adapter.model_family) == (model_id, "DeepLab")
    assert ProductionUncertaintyResolver().resolve(
        model=model, capabilities=adapter.capabilities, perception_adapter=adapter,
    ).method == "pixel_entropy_gmm_all"
    frame = FrameRecord(dataset_id="labeled", frame_id="frame", native_id="frame", image_uri="image.png", ground_truth_refs={PerceptionTask.SEGMENTATION: ()})
    partition = DatasetPartition(perception_task=PerceptionTask.SEGMENTATION, organization=DatasetOrganization.MIXED, current_dataset_id="labeled", labeled_frame_ids=("frame",), unlabeled_frame_ids=("unlabeled",), annotation_provenance=AnnotationProvenance(source_kind="test"))
    lifecycle = ProductionCalibrationLifecycleService(datasets=SimpleNamespace(list_frame_records=lambda _: (frame,)), partitions=SimpleNamespace(get=lambda _: partition), runs=None, repository=LocalCalibrationRepository(tmp_path / "calibration"))
    assert lifecycle._expected_identity(SimpleNamespace(partition_id=partition.partition_id, model=model), verification).model.model_id == model_id


def test_deeplabv3_siblings_have_distinct_calibration_identities(tmp_path: Path) -> None:
    fingerprints = []
    for model_id, version in (("deeplabv3-resnet50", "v3-resnet50"), ("deeplabv3-resnet101", "v3-resnet101")):
        checkpoint = _deeplab_checkpoint(tmp_path / f"{model_id}.pth", model_id)
        model = ModelConfigCommand(version, "CPU", 1, PerceptionTask.SEGMENTATION, model_id, "DeepLab", str(checkpoint), uncertainty_method="pixel_entropy_gmm_all")
        result = ModelVerificationService().verify_model_config(model)
        fingerprints.append(result.verification_fingerprint)
    assert fingerprints[0] != fingerprints[1]


def test_mask2former_profiles_remain_explicitly_fail_closed() -> None:
    for model_id in ("mask2former-swin-s-ade20k", "mask2former-swin-b-ade20k", "mask2former-swin-l-ade20k", "mask2former-swin-t-cityscapes"):
        result = ModelVerificationService().verify(VerifyModelCommand(model_id, "C:/local/checkpoint", "CPU", PerceptionTask.SEGMENTATION))
        assert result.blocker_code == "UNSUPPORTED_MODEL_ID"


@pytest.mark.parametrize("model_id", ("segformer-b1-ade512", "segformer-b2-ade512", "segformer-b3-ade512", "segformer-b4-ade512"))
def test_new_segformer_profiles_reject_non_ade20k_or_non_512_metadata(tmp_path: Path, model_id: str) -> None:
    checkpoint = _transformer_checkpoint(tmp_path / model_id, model_id)

    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    config["num_labels"] = 19
    (checkpoint / "config.json").write_text(json.dumps(config), encoding="utf-8")
    non_ade = ModelVerificationService().verify(VerifyModelCommand(model_id, str(checkpoint), "CPU", PerceptionTask.SEGMENTATION))
    assert non_ade.blocker_code == "MODEL_ARCHITECTURE_MISMATCH"

    config["num_labels"] = 150
    (checkpoint / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (checkpoint / "preprocessor_config.json").write_text('{"size": 384}', encoding="utf-8")
    non_512 = ModelVerificationService().verify(VerifyModelCommand(model_id, str(checkpoint), "CPU", PerceptionTask.SEGMENTATION))
    assert non_512.blocker_code == "MODEL_ARCHITECTURE_MISMATCH"


@pytest.mark.parametrize("model_id", ("depth-anything-v2-base", "depth-anything-v2-large"))
def test_new_depth_profiles_reject_resolved_metric_semantics(tmp_path: Path, model_id: str) -> None:
    checkpoint = _transformer_checkpoint(tmp_path / model_id, model_id)
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    config["depth_estimation_type"] = "metric"
    (checkpoint / "config.json").write_text(json.dumps(config), encoding="utf-8")

    result = ModelVerificationService().verify(VerifyModelCommand(model_id, str(checkpoint), "CPU", PerceptionTask.DEPTH))

    assert result.verified is False
    assert result.blocker_code == "MODEL_CHECKPOINT_INVALID"


@pytest.mark.parametrize(
    ("model_id", "task"),
    (("segformer-b1-ade512", PerceptionTask.SEGMENTATION), ("depth-anything-v2-base", PerceptionTask.DEPTH)),
)
def test_new_transformer_profiles_fail_when_local_weights_are_incompatible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_id: str, task: PerceptionTask
) -> None:
    checkpoint = _transformer_checkpoint(tmp_path / model_id, model_id)
    monkeypatch.setattr(model_factory, "_load_new_transformers_model", lambda *_: (_ for _ in ()).throw(ValueError("corrupt weights")))

    result = ModelVerificationService().verify(VerifyModelCommand(model_id, str(checkpoint), "CPU", task))

    assert result.verified is False
    assert result.blocker_code == "MODEL_CHECKPOINT_INVALID"


def test_new_transformer_profile_rejects_corrupt_index_or_missing_shard(tmp_path: Path) -> None:
    checkpoint = _transformer_checkpoint(tmp_path / "segformer-b1-ade512", "segformer-b1-ade512")
    (checkpoint / "model.safetensors").unlink()
    (checkpoint / "model.safetensors.index.json").write_text("not-json", encoding="utf-8")

    corrupt = ModelVerificationService().verify(
        VerifyModelCommand("segformer-b1-ade512", str(checkpoint), "CPU", PerceptionTask.SEGMENTATION)
    )
    assert corrupt.blocker_code == "MODEL_CHECKPOINT_LAYOUT_INVALID"

    (checkpoint / "model.safetensors.index.json").write_text(
        '{"weight_map":{"decoder.weight":"missing.safetensors"}}', encoding="utf-8"
    )
    missing = ModelVerificationService().verify(
        VerifyModelCommand("segformer-b1-ade512", str(checkpoint), "CPU", PerceptionTask.SEGMENTATION)
    )
    assert missing.blocker_code == "MODEL_CHECKPOINT_LAYOUT_INVALID"


def test_legacy_depth_small_metadata_remains_accepted_after_integration(tmp_path: Path) -> None:
    checkpoint = _transformer_checkpoint(tmp_path / "depth-small", "depth-anything-v2-small")

    result = ModelVerificationService().verify(
        VerifyModelCommand("depth-anything-v2-small", str(checkpoint), "CPU", PerceptionTask.DEPTH)
    )

    assert result.verified is True


@pytest.mark.parametrize(
    ("model_id", "task"),
    (
        ("segformer-b1-ade512", PerceptionTask.SEGMENTATION),
        ("segformer-b2-ade512", PerceptionTask.SEGMENTATION),
        ("segformer-b3-ade512", PerceptionTask.SEGMENTATION),
        ("segformer-b4-ade512", PerceptionTask.SEGMENTATION),
        ("depth-anything-v2-base", PerceptionTask.DEPTH),
        ("depth-anything-v2-large", PerceptionTask.DEPTH),
    ),
)
def test_new_available_model_contract_reaches_exact_factory_risk_and_calibration_identity(
    tmp_path: Path, model_id: str, task: PerceptionTask
) -> None:
    checkpoint = _transformer_checkpoint(tmp_path / model_id, model_id)
    profile = get_production_profile_by_model_id(model_id)
    model = ModelConfigCommand(
        model_version=profile.version, device="CPU", batch_size=1, perception_task=task,
        model_id=model_id, model_family=profile.model_family, checkpoint_ref=str(checkpoint),
        uncertainty_method=profile.uncertainty_method,
    )
    verification = ModelVerificationService().verify_model_config(model)
    assert verification.verified is True
    adapter = ProductionModelFactoryRegistry().resolve(model)
    assert (adapter.model_id, adapter.model_version, adapter.capabilities.task_type) == (model_id, profile.version, task)
    risk = ProductionUncertaintyResolver().resolve(model=model, capabilities=adapter.capabilities, perception_adapter=adapter)
    assert risk.method == profile.uncertainty_method

    frame = FrameRecord(dataset_id="labeled", frame_id="frame-1", native_id="frame-1", image_uri="image.png", ground_truth_refs={task: ()})
    partition = DatasetPartition(
        perception_task=task, organization=DatasetOrganization.MIXED, current_dataset_id="labeled",
        labeled_frame_ids=("frame-1",), unlabeled_frame_ids=("frame-2",),
        annotation_provenance=AnnotationProvenance(source_kind="test"),
    )
    lifecycle = ProductionCalibrationLifecycleService(
        datasets=SimpleNamespace(list_frame_records=lambda _: (frame,)),
        partitions=SimpleNamespace(get=lambda _: partition), runs=None,
        repository=LocalCalibrationRepository(tmp_path / "calibration"),
    )
    identity = lifecycle._expected_identity(SimpleNamespace(partition_id=partition.partition_id, model=model), verification)
    assert identity.model.model_id == model_id


def test_new_sibling_models_have_distinct_calibration_identities(tmp_path: Path) -> None:
    identities = []
    for index, model_id in enumerate(("segformer-b1-ade512", "segformer-b2-ade512")):
        checkpoint = _transformer_checkpoint(tmp_path / model_id, model_id)
        profile = get_production_profile_by_model_id(model_id)
        model = ModelConfigCommand(profile.version, "CPU", 1, PerceptionTask.SEGMENTATION, model_id, profile.model_family, str(checkpoint), uncertainty_method=profile.uncertainty_method)
        verification = ModelVerificationService().verify_model_config(model)
        frame = FrameRecord(dataset_id="labeled", frame_id=f"frame-{index}", native_id=str(index), image_uri="image.png", ground_truth_refs={PerceptionTask.SEGMENTATION: ()})
        partition = DatasetPartition(perception_task=PerceptionTask.SEGMENTATION, organization=DatasetOrganization.MIXED, current_dataset_id="labeled", labeled_frame_ids=(frame.frame_id,), unlabeled_frame_ids=("unlabeled",), annotation_provenance=AnnotationProvenance(source_kind="test"))
        lifecycle = ProductionCalibrationLifecycleService(datasets=SimpleNamespace(list_frame_records=lambda _: (frame,)), partitions=SimpleNamespace(get=lambda _: partition), runs=None, repository=LocalCalibrationRepository(tmp_path / f"calibration-{index}"))
        identities.append(lifecycle._expected_identity(SimpleNamespace(partition_id=partition.partition_id, model=model), verification).artifact_id)
    assert identities[0] != identities[1]


@pytest.mark.parametrize(
    ("model_id", "task"),
    (
        ("mask2former-swin-s-ade20k", PerceptionTask.SEGMENTATION),
        ("depth-anything-v2-metric-small-indoor", PerceptionTask.DEPTH),
    ),
)
def test_unapproved_models_cannot_be_verified_for_production(model_id: str, task: PerceptionTask) -> None:
    result = ModelVerificationService().verify(VerifyModelCommand(model_id, "C:/local/checkpoint", "CPU", task))

    assert result.verified is False
    assert result.blocker_code == "UNSUPPORTED_MODEL_ID"


@pytest.mark.parametrize(("cuda_available", "expected"), ((True, "cuda"), (False, "cpu")))
def test_verify_auto_reports_the_same_runtime_device_as_the_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cuda_available: bool, expected: str
) -> None:
    checkpoint = _transformer_checkpoint(tmp_path / "detr", "detr-resnet-50")
    monkeypatch.setattr(model_factory, "cuda_is_available", lambda: cuda_available)

    result = ModelVerificationService(default_device="cpu").verify(
        VerifyModelCommand("detr-resnet-50", str(checkpoint), "AUTO", PerceptionTask.DETECTION)
    )

    assert result.verified is True
    assert result.requested_device == "AUTO"
    assert result.resolved_device == expected


def test_exact_yolo11s_metadata_verifies_and_reaches_capability_verification(tmp_path: Path, monkeypatch) -> None:
    checkpoint = _yolo_checkpoint(tmp_path, monkeypatch, yaml_file="C:/ultralytics/cfg/models/11/yolo11.yaml")

    result = ModelVerificationService().verify(
        VerifyModelCommand("yolo11s", str(checkpoint), "CPU", PerceptionTask.DETECTION)
    )

    assert result.verified is True
    assert result.verified_capabilities is not None


def test_yolo_checkpoint_identity_is_profile_driven_for_exact_variants(tmp_path: Path, monkeypatch) -> None:
    checkpoint = _yolo_checkpoint(tmp_path, monkeypatch, scale="n", yaml_file="yolo11.yaml")

    result = ModelVerificationService().verify(
        VerifyModelCommand("yolo11n", str(checkpoint), "CPU", PerceptionTask.DETECTION)
    )

    assert result.verified is True
    assert result.variant == "n"

    mismatch = ModelVerificationService().verify(
        VerifyModelCommand("yolo11s", str(checkpoint), "CPU", PerceptionTask.DETECTION)
    )
    assert mismatch.blocker_code == "MODEL_ARCHITECTURE_MISMATCH"


@pytest.mark.parametrize(
    ("payload_task", "model_task", "train_args", "model_args", "expected"),
    (
        ("detect", None, None, None, "detect"),
        (None, "detect", None, None, "detect"),
        (None, None, {"task": "detect"}, None, "detect"),
        (None, None, None, {"task": "detect"}, "detect"),
        (" DETECT ", None, None, None, "detect"),
        ("segment", "detect", {"task": "detect"}, {"task": "detect"}, "segment"),
        (None, None, None, None, None),
        ("", "", {"task": " "}, {"task": ""}, None),
        (None, None, "not-a-mapping", [], None),
    ),
)
def test_yolo_task_metadata_resolver_uses_strict_precedence(
    payload_task: object,
    model_task: object,
    train_args: object,
    model_args: object,
    expected: str | None,
) -> None:
    payload = _yolo_metadata_payload(
        payload_task=payload_task,
        model_task=model_task,
        train_args=train_args,
        model_args=model_args,
    )

    assert model_factory._resolve_yolo_task(payload, payload["model"]) == expected


def test_yolo_task_metadata_resolver_handles_non_mapping_payload() -> None:
    model = SimpleNamespace(task=None, args={"task": "detect"})

    assert model_factory._resolve_yolo_task("not-a-mapping", model) == "detect"
    assert model_factory._resolve_yolo_task(None, None) is None


@pytest.mark.parametrize(
    ("payload_task", "model_task", "train_args", "model_args"),
    (
        ("detect", None, None, None),
        (None, "detect", None, None),
        (None, None, {"task": "detect"}, None),
        (None, None, None, {"task": "detect"}),
        (" DETECT ", None, None, None),
    ),
)
def test_yolo11s_accepts_each_declared_detection_task_source(
    tmp_path: Path, monkeypatch, payload_task: object, model_task: object, train_args: object, model_args: object,
) -> None:
    payload = _yolo_metadata_payload(
        payload_task=payload_task,
        model_task=model_task,
        train_args=train_args,
        model_args=model_args,
    )
    checkpoint = _yolo_checkpoint_with_payload(tmp_path, monkeypatch, payload)

    result = ModelVerificationService().verify(VerifyModelCommand("yolo11s", str(checkpoint), "CPU"))

    assert result.verified is True


@pytest.mark.parametrize(
    ("train_args", "model_args"),
    (({"task": "detect"}, None), (None, {"task": "detect"})),
)
def test_yolo11n_accepts_train_args_and_model_args_without_relaxing_variant_identity(
    tmp_path: Path, monkeypatch, train_args: object, model_args: object,
) -> None:
    payload = _yolo_metadata_payload(
        train_args=train_args,
        model_args=model_args,
        scale="n",
        yaml_file="yolo11n.yaml",
    )
    checkpoint = _yolo_checkpoint_with_payload(tmp_path, monkeypatch, payload)

    result = ModelVerificationService().verify(VerifyModelCommand("yolo11n", str(checkpoint), "CPU"))

    assert result.verified is True


@pytest.mark.parametrize(
    ("payload_task", "model_task", "train_args", "model_args"),
    (
        (None, None, None, None),
        ("", "", {"task": " "}, {"task": ""}),
        ("segment", "detect", {"task": "detect"}, {"task": "detect"}),
    ),
)
def test_yolo11s_rejects_missing_or_conflicting_task_metadata(
    tmp_path: Path, monkeypatch, payload_task: object, model_task: object, train_args: object, model_args: object,
) -> None:
    payload = _yolo_metadata_payload(
        payload_task=payload_task,
        model_task=model_task,
        train_args=train_args,
        model_args=model_args,
    )
    checkpoint = _yolo_checkpoint_with_payload(tmp_path, monkeypatch, payload)

    result = ModelVerificationService().verify(VerifyModelCommand("yolo11s", str(checkpoint), "CPU"))

    assert result.verified is False
    assert result.blocker_code == "MODEL_ARCHITECTURE_MISMATCH"


def test_supported_yolo_profiles_prove_each_existing_variant_from_metadata(tmp_path: Path, monkeypatch) -> None:
    profiles = (
        profile
        for profile in model_families_for_task(PerceptionTask.DETECTION)[0].versions
        if profile.available and profile.runtime_backend == "ultralytics_yolo"
    )

    for profile in profiles:
        checkpoint = tmp_path / f"renamed-{profile.model_id}.pt"
        checkpoint.write_bytes(b"metadata-is-mocked")
        payload = _yolo_metadata_payload(
            payload_task="detect",
            scale=profile.expected_scale or "",
            yaml_file=f"{profile.expected_architecture_tokens[0]}.yaml",
        )
        monkeypatch.setattr(torch, "load", lambda *_args, _payload=payload, **_kwargs: _payload)

        model_factory._validate_yolo_checkpoint_metadata(checkpoint, profile)


def test_renamed_yolo11s_metadata_cannot_bypass_yolo11n_variant_check(tmp_path: Path, monkeypatch) -> None:
    payload = _yolo_metadata_payload(payload_task="detect", scale="s", yaml_file="yolo11s.yaml")
    checkpoint = _yolo_checkpoint_with_payload(tmp_path, monkeypatch, payload, name="arbitrary-name.pt")

    result = ModelVerificationService().verify(VerifyModelCommand("yolo11n", str(checkpoint), "CPU"))

    assert result.verified is False
    assert result.blocker_code == "MODEL_ARCHITECTURE_MISMATCH"


@pytest.mark.parametrize(
    ("model_id", "scale", "yaml_file"),
    (
        ("yolov5n", "n", "yolov5.yaml"),
        ("yolov9c", "c", "yolov9.yaml"),
        ("yolov10b", "b", "yolov10.yaml"),
        ("yolo26x", "x", "yolo26.yaml"),
    ),
)
def test_new_yolo_profiles_verify_exact_local_metadata(tmp_path: Path, monkeypatch, model_id: str, scale: str, yaml_file: str) -> None:
    checkpoint = _yolo_checkpoint(tmp_path, monkeypatch, scale=scale, yaml_file=yaml_file)

    result = ModelVerificationService().verify(VerifyModelCommand(model_id, str(checkpoint), "CPU"))

    assert result.verified is True


def test_yolo26_detection_rejects_segment_checkpoint_metadata(tmp_path: Path, monkeypatch) -> None:
    checkpoint = _yolo_checkpoint(tmp_path, monkeypatch, task="segment", scale="n", yaml_file="yolo26-seg.yaml")

    result = ModelVerificationService().verify(VerifyModelCommand("yolo26n", str(checkpoint), "CPU"))

    assert result.blocker_code == "MODEL_ARCHITECTURE_MISMATCH"


@pytest.mark.parametrize(
    ("scale", "yaml_file", "blocker_code"),
    (
        ("m", "yolo11.yaml", "MODEL_ARCHITECTURE_MISMATCH"),
        ("s", "yolov8.yaml", "MODEL_ARCHITECTURE_MISMATCH"),
        ("s", None, "UNPROVEN_MODEL_IDENTITY"),
    ),
)
def test_yolo11s_rejects_wrong_or_unproven_checkpoint_identity(
    tmp_path: Path, monkeypatch, scale: str, yaml_file: str | None, blocker_code: str
) -> None:
    checkpoint = _yolo_checkpoint(tmp_path, monkeypatch, scale=scale, yaml_file=yaml_file)

    result = ModelVerificationService().verify(VerifyModelCommand("yolo11s", str(checkpoint), "CPU"))

    assert result.verified is False
    assert result.blocker_code == blocker_code


@pytest.mark.parametrize("task", ("segment", "classify"))
def test_yolo11s_rejects_non_detection_checkpoint_metadata(tmp_path: Path, monkeypatch, task: str) -> None:
    checkpoint = _yolo_checkpoint(tmp_path, monkeypatch, task=task)

    result = ModelVerificationService().verify(VerifyModelCommand("yolo11s", str(checkpoint), "CPU"))

    assert result.verified is False
    assert result.blocker_code == "MODEL_ARCHITECTURE_MISMATCH"


def test_exact_yolo11s_reaches_existing_capability_failure(tmp_path: Path, monkeypatch) -> None:
    checkpoint = _yolo_checkpoint(tmp_path, monkeypatch)

    class Adapter:
        capabilities = DetectionCapabilities(
            suppression_mode=DetectionSuppressionMode.NMS_FREE,
            pre_nms_output_available=False,
            class_probabilities_available=True,
            tta_compatible=True,
        )

    class Factory:
        def resolve(self, _):
            return Adapter()

    result = ModelVerificationService(factory_registry=Factory()).verify(
        VerifyModelCommand("yolo11s", str(checkpoint), "CPU")
    )

    assert result.verified is False
    assert result.blocker_code == "MODEL_CAPABILITY_MISMATCH"


def test_verify_blocks_wrong_task_and_unsupported_exact_id(tmp_path: Path) -> None:
    checkpoint = _transformer_checkpoint(tmp_path / "detr", "detr-resnet-50")
    service = ModelVerificationService()

    wrong_task = service.verify(
        VerifyModelCommand("detr-resnet-50", str(checkpoint), "CPU", PerceptionTask.SEGMENTATION)
    )
    unsupported = service.verify(VerifyModelCommand("unsupported-model", str(checkpoint), "CPU"))

    assert wrong_task.blocker_code == "MODEL_TASK_MISMATCH"
    assert unsupported.blocker_code == "UNSUPPORTED_MODEL_ID"


def test_verify_blocks_yolo_non_pt_and_transformer_architecture_mismatch(tmp_path: Path) -> None:
    non_pt = tmp_path / "yolo.weights"
    non_pt.write_bytes(b"weights")
    wrong = _transformer_checkpoint(tmp_path / "wrong", "detr-resnet-50")
    (wrong / "config.json").write_text('{"model_type":"detr","backbone":"resnet101"}', encoding="utf-8")
    service = ModelVerificationService()

    assert service.verify(VerifyModelCommand("yolo11s", str(non_pt), "CPU")).blocker_code == "MODEL_CHECKPOINT_KIND_MISMATCH"
    assert service.verify(VerifyModelCommand("detr-resnet-50", str(wrong), "CPU")).blocker_code == "MODEL_ARCHITECTURE_MISMATCH"


def test_verified_capabilities_come_from_adapter_and_block_mismatch(tmp_path: Path) -> None:
    checkpoint = _transformer_checkpoint(tmp_path / "detr", "detr-resnet-50")

    class Adapter:
        capabilities = DetectionCapabilities(
            suppression_mode=DetectionSuppressionMode.NMS_BASED,
            pre_nms_output_available=True,
            class_probabilities_available=False,
            tta_compatible=False,
        )

    class Factory:
        def resolve(self, _):
            return Adapter()

    result = ModelVerificationService(factory_registry=Factory()).verify(
        VerifyModelCommand("detr-resnet-50", str(checkpoint), "CPU")
    )

    assert result.verified is False
    assert result.blocker_code == "MODEL_CAPABILITY_MISMATCH"
