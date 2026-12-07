from dataclasses import replace
from pathlib import Path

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
from fleet_miner.application.preflight import ProductionRunPreflightError
from fleet_miner.application.production_services import (
    ProductionCalibrationResolver,
    ProductionModelConfigIdentityResolver,
)
from fleet_miner.domain.enums import PerceptionTask, SelectionStrategy
from fleet_miner.scoring.model_risk.calibration import (
    CalibrationArtifact,
    CalibrationArtifactIdentity,
    LocalCalibrationRepository,
)
from fleet_miner.scoring.model_risk.contracts import ModelRiskIdentity


def _command(config_hash: str | None = None, *, checkpoint_ref: str = "/models/yolo.pt") -> CreateRunCommand:
    return CreateRunCommand(
        name="model identity",
        dataset_id="dataset",
        model=ModelConfigCommand(
            "v11",
            "CPU",
            1,
            PerceptionTask.DETECTION,
            "yolo11s",
            "YOLO",
            checkpoint_ref,
            config_hash,
            uncertainty_method="lius",
        ),
        encoder=EncoderConfigCommand("OpenCLIP-ViT-B-32", "v1", 512, True),
        quality=QualityConfigCommand(),
        privacy=PrivacyConfigCommand(mode="PUBLIC_DATA", fail_closed=True),
        selection=SelectionConfigCommand(
            SelectionStrategy.HYBRID,
            1,
            1,
            "hybrid-v1",
            SelectionWeightsCommand(0.5, 0.3, 0.2, 0.0),
            SelectionConstraintsCommand(),
        ),
    )


def _save_artifact(repository: LocalCalibrationRepository, config_hash: str, *, split: str) -> None:
    identity = CalibrationArtifactIdentity(
        task=PerceptionTask.DETECTION,
        dataset_id="calibration-dataset",
        method="lius",
        model=ModelRiskIdentity("yolo11s", "v11", config_hash, "production-v1"),
        checkpoint_ref="/models/yolo.pt",
        split_hash=split,
        calibration_config_version="production-v1",
    )
    repository.save(CalibrationArtifact(identity=identity, kind="lius", payload={}))


def test_new_runs_do_not_discover_calibration_hashes_and_explicit_hashes_stay_strict(tmp_path: Path) -> None:
    repository = LocalCalibrationRepository(tmp_path)
    _save_artifact(repository, "hash-a", split="split-a")
    resolver = ProductionModelConfigIdentityResolver(ProductionCalibrationResolver(repository))

    assert resolver.canonicalize_new(_command()).model.config_hash is None
    assert resolver.canonicalize_new(_command("hash-a")).model.config_hash == "hash-a"
    assert resolver.canonicalize_new(_command("wrong-hash")).model.config_hash == "wrong-hash"

    correct = ModelRiskIdentity("yolo11s", "v11", "hash-a", "production-v1")
    wrong = ModelRiskIdentity("yolo11s", "v11", "wrong-hash", "production-v1")
    assert repository.find_compatible(
        task=PerceptionTask.DETECTION,
        method="lius",
        model=correct,
        checkpoint_ref="/models/yolo.pt",
        calibration_config_version="production-v1",
    )
    assert not repository.find_compatible(
        task=PerceptionTask.DETECTION,
        method="lius",
        model=wrong,
        checkpoint_ref="/models/yolo.pt",
        calibration_config_version="production-v1",
    )


def test_new_runs_leave_missing_hash_unchanged_even_with_candidate_artifacts(tmp_path: Path) -> None:
    repository = LocalCalibrationRepository(tmp_path)
    resolver = ProductionModelConfigIdentityResolver(ProductionCalibrationResolver(repository))

    assert resolver.canonicalize_new(_command()).model.config_hash is None

    _save_artifact(repository, "hash-a", split="split-a")
    _save_artifact(repository, "hash-b", split="split-b")
    assert resolver.canonicalize_new(_command()).model.config_hash is None

    detr = replace(
        _command(),
        model=replace(
            _command().model,
            model_version="detr",
            model_id="detr-resnet-50",
            model_family="DETR",
            uncertainty_method="tta_detection_disagreement",
        ),
    )
    assert resolver.canonicalize_new(detr).model.config_hash is None


def test_existing_checkpoint_supplies_locked_hash_without_discovery(tmp_path: Path, monkeypatch) -> None:
    calibration = ProductionCalibrationResolver(LocalCalibrationRepository(tmp_path))
    resolver = ProductionModelConfigIdentityResolver(calibration)
    locked = _command("locked-hash")

    monkeypatch.setattr(calibration, "find_candidates", lambda **_: pytest.fail("must not rediscover"))
    assert resolver.canonicalize_existing(_command(), locked).model.config_hash == "locked-hash"

    with pytest.raises(ValueError, match="stable model identity"):
        resolver.canonicalize_existing(_command(checkpoint_ref="/models/other.pt"), locked)
