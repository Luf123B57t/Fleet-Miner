from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fleet_miner.application.bootstrap import build_application_services
import fleet_miner.application.model_verification as model_verification
from fleet_miner.application.model_verification import ModelVerificationService
from fleet_miner.application.orchestrator import OrchestrationStage
from fleet_miner.application.ports import ModelConfigCommand, VerifyModelCommand
from fleet_miner.application.production_profiles import get_production_profile, validate_production_profile
from fleet_miner.config import Settings
from fleet_miner.domain.enums import PerceptionTask
from fleet_miner.inference.cache import CachedEmbeddingService
from fleet_miner.inference.embedding import resolve_production_image_encoder
from fleet_miner.scoring.model_risk.contracts import DenseArray
from fleet_miner.scoring.model_risk.pre_nms import PreNMSArtifactStore
from fleet_miner.scoring.model_risk.segmentation import (
    PixelEntropyCalculator,
    SegmentationSignalSource,
)
from fleet_miner.scoring.uncertainty import ModelRiskInputError


def test_bootstrap_wires_default_pre_nms_store(tmp_path: Path) -> None:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'fleet.db'}",
        artifact_dir=str(tmp_path / "artifacts"),
    )
    services = build_application_services(settings)
    stages = services.run_service._orchestrator._stages  # type: ignore[attr-defined]

    assert isinstance(stages.pre_nms_store, PreNMSArtifactStore)
    assert stages.pre_nms_store._root == (tmp_path / "artifacts" / "intermediate-model" / "pre-nms")  # type: ignore[attr-defined]
    assert stages.scoring_fn is not None
    assert stages.selection_fn is not None
    assert tuple(OrchestrationStage) == (
        OrchestrationStage.INGESTION,
        OrchestrationStage.QUALITY,
        OrchestrationStage.PERCEPTION,
        OrchestrationStage.EMBEDDING,
        OrchestrationStage.SCORING,
        OrchestrationStage.SELECTION,
        OrchestrationStage.PERSISTENCE,
    )


def test_openclip_local_checkpoint_is_required_and_part_of_identity(tmp_path: Path) -> None:
    checkpoint = tmp_path / "openclip.pt"
    checkpoint.write_bytes(b"checkpoint-a")
    first = resolve_production_image_encoder(
        encoder_name="OpenCLIP-ViT-B-32",
        pretrained_tag="",
        encoder_version="v1",
        checkpoint_ref=str(checkpoint),
    )
    checkpoint.write_bytes(b"checkpoint-b")
    second = resolve_production_image_encoder(
        encoder_name="OpenCLIP-ViT-B-32",
        pretrained_tag="",
        encoder_version="v1",
        checkpoint_ref=str(checkpoint),
    )
    assert first.metadata.config_hash != second.metadata.config_hash


def test_default_uncertainty_routes_are_model_aware(tmp_path: Path) -> None:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'fleet.db'}",
        artifact_dir=str(tmp_path / "artifacts"),
    )
    services = build_application_services(settings)
    scorer = services.run_service._orchestrator._stages.scoring_fn  # type: ignore[attr-defined]
    resolver = scorer.uncertainty_resolver
    cases = (
        ("YOLO", PerceptionTask.DETECTION, "LIUSUncertaintyAdapter", "lius"),
        ("DETR", PerceptionTask.DETECTION, "DetectionTTAUncertaintyAdapter", "tta_detection_disagreement"),
        ("SegFormer", PerceptionTask.SEGMENTATION, "SegFormerGMMAllUncertaintyAdapter", "pixel_entropy_gmm_all"),
        ("Depth Anything", PerceptionTask.DEPTH, "DepthTTAUncertaintyAdapter", "tta_relative_disagreement"),
    )
    for family, task, expected_type, expected_method in cases:
        version = {
            "YOLO": "v11",
            "DETR": "detr",
            "SegFormer": "b0-ade512",
            "Depth Anything": "v2-small",
        }[family]
        profile = get_production_profile(task, family, version)
        model = ModelConfigCommand(
            model_version=version,
            device="CPU",
            batch_size=1,
            perception_task=task,
            model_id=profile.model_id,
            model_family=family,
        )
        adapter = resolver.resolve(model=model, capabilities=None)
        assert type(adapter).__name__ == expected_type
        assert adapter.method == expected_method
        if family == "SegFormer":
            assert adapter._config.class_axis == 0  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("version", "model_id", "expected_type", "method"),
    (
        ("yolov5n", "yolov5n", "LIUSUncertaintyAdapter", "lius"),
        ("yolov9e", "yolov9e", "LIUSUncertaintyAdapter", "lius"),
        ("v10s", "yolov10s", "DetectionTTAUncertaintyAdapter", "tta_detection_disagreement"),
        ("v26x", "yolo26x", "DetectionTTAUncertaintyAdapter", "tta_detection_disagreement"),
    ),
)
def test_new_yolo_routes_are_selected_from_profile_method(tmp_path: Path, version: str, model_id: str, expected_type: str, method: str) -> None:
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'fleet.db'}", artifact_dir=str(tmp_path / "artifacts"))
    resolver = build_application_services(settings).run_service._orchestrator._stages.scoring_fn.uncertainty_resolver  # type: ignore[attr-defined]
    model = ModelConfigCommand(
        model_version=version,
        device="CPU",
        batch_size=1,
        perception_task=PerceptionTask.DETECTION,
        model_id=model_id,
        model_family="YOLO",
    )

    adapter = resolver.resolve(model=model, capabilities=None)

    assert type(adapter).__name__ == expected_type
    assert adapter.method == method


def test_production_segformer_probability_contract_is_chw_axis_zero(tmp_path: Path) -> None:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'fleet.db'}",
        artifact_dir=str(tmp_path / "artifacts"),
    )
    services = build_application_services(settings)
    resolver = services.run_service._orchestrator._stages.scoring_fn.uncertainty_resolver  # type: ignore[attr-defined]
    model = ModelConfigCommand(
        model_version="b0-ade512",
        device="CPU",
        batch_size=1,
        perception_task=PerceptionTask.SEGMENTATION,
        model_id="segformer-b0-ade512",
        model_family="SegFormer",
    )
    adapter = resolver.resolve(model=model, capabilities=None)
    assert adapter._config.class_axis == 0  # type: ignore[attr-defined]
    assert adapter._config.probability_tolerance == 1e-5  # type: ignore[attr-defined]

    probabilities = np.asarray(
        [
            [[0.200002, 0.1], [0.3, 0.4]],
            [[0.5, 0.6], [0.4, 0.2]],
            [[0.3, 0.3], [0.3, 0.4]],
        ],
        dtype=float,
    )
    assert probabilities.shape == (3, 2, 2)
    assert np.max(np.abs(probabilities.sum(axis=0) - 1.0)) == pytest.approx(2e-6)
    entropy = PixelEntropyCalculator().compute(
        DenseArray(shape=probabilities.shape, values=tuple(probabilities.reshape(-1))),
        source=SegmentationSignalSource.PROBABILITIES,
        class_axis=adapter._config.class_axis,  # type: ignore[attr-defined]
        probability_tolerance=adapter._config.probability_tolerance,  # type: ignore[attr-defined]
    )
    assert entropy.shape == (2, 2)

    malformed = probabilities.copy()
    malformed[0, 0, 0] += 0.1
    with pytest.raises(ModelRiskInputError, match="must sum to one"):
        PixelEntropyCalculator().compute(
            DenseArray(shape=malformed.shape, values=tuple(malformed.reshape(-1))),
            source=SegmentationSignalSource.PROBABILITIES,
            class_axis=adapter._config.class_axis,  # type: ignore[attr-defined]
            probability_tolerance=adapter._config.probability_tolerance,  # type: ignore[attr-defined]
        )


@pytest.mark.parametrize(
    ("task", "family", "version", "model_id", "expected_type", "method"),
    (
        (PerceptionTask.SEGMENTATION, "SegFormer", "b1-ade512", "segformer-b1-ade512", "SegFormerGMMAllUncertaintyAdapter", "pixel_entropy_gmm_all"),
        (PerceptionTask.SEGMENTATION, "SegFormer", "b4-ade512", "segformer-b4-ade512", "SegFormerGMMAllUncertaintyAdapter", "pixel_entropy_gmm_all"),
        (PerceptionTask.DEPTH, "Depth Anything", "v2-base", "depth-anything-v2-base", "DepthTTAUncertaintyAdapter", "tta_relative_disagreement"),
        (PerceptionTask.DEPTH, "Depth Anything", "v2-large", "depth-anything-v2-large", "DepthTTAUncertaintyAdapter", "tta_relative_disagreement"),
    ),
)
def test_new_model_routes_are_exact_profile_routes(
    tmp_path: Path, task: PerceptionTask, family: str, version: str, model_id: str, expected_type: str, method: str
) -> None:
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'fleet.db'}", artifact_dir=str(tmp_path / "artifacts"))
    resolver = build_application_services(settings).run_service._orchestrator._stages.scoring_fn.uncertainty_resolver  # type: ignore[attr-defined]

    adapter = resolver.resolve(
        model=ModelConfigCommand(model_version=version, device="CPU", batch_size=1, perception_task=task, model_id=model_id, model_family=family),
        capabilities=None,
    )

    assert type(adapter).__name__ == expected_type
    assert adapter.method == method


def test_default_embedding_path_uses_versioned_cache(tmp_path: Path) -> None:
    checkpoint = tmp_path / "openclip.pt"
    checkpoint.write_bytes(b"fixture")
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'fleet.db'}",
        artifact_dir=str(tmp_path / "artifacts"),
        embedding_checkpoint_ref=str(checkpoint),
    )
    services = build_application_services(settings)
    stages = services.run_service._orchestrator._stages  # type: ignore[attr-defined]
    assert isinstance(stages.embedding_extractor, CachedEmbeddingService)


def test_composition_shares_one_verifier_across_verify_preflight_and_create_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "detr"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"model_type":"detr","backbone":"resnet50"}', encoding="utf-8")
    (checkpoint / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    shared = ModelVerificationService()
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'fleet.db'}", artifact_dir=str(tmp_path / "artifacts"))
    services = build_application_services(settings, stage_overrides={"model_verification_service": shared})
    validator = services.preflight_service._validator  # type: ignore[attr-defined]

    assert services.model_verification_service is shared
    assert validator._model_verification_service is shared  # type: ignore[attr-defined]
    assert services.run_service._model_verification_service is shared  # type: ignore[attr-defined]

    calls = 0
    original = model_verification.validate_model_checkpoint_semantics

    def heavy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(model_verification, "validate_model_checkpoint_semantics", heavy)
    model = ModelConfigCommand(
        model_version="detr", device="CPU", batch_size=1, perception_task=PerceptionTask.DETECTION,
        model_id="detr-resnet-50", model_family="DETR", checkpoint_ref=str(checkpoint),
        uncertainty_method="tta_detection_disagreement",
    )
    profile = validate_production_profile(
        task=model.perception_task, model_family=model.model_family, model_version=model.model_version,
        model_id=model.model_id, declared_uncertainty_method=model.uncertainty_method,
    )

    assert services.model_verification_service.verify(
        VerifyModelCommand(model.model_id, str(checkpoint), "CPU", PerceptionTask.DETECTION)
    ).verified
    assert validator.validate_model_verification(SimpleNamespace(model=model), profile).verified  # type: ignore[attr-defined]
    assert services.run_service._model_verification_service.require_verified_model_config(model).verified  # type: ignore[attr-defined]
    assert calls == 1
