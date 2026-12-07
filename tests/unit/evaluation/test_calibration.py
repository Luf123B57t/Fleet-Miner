from dataclasses import replace
from pathlib import Path

import pytest

from fleet_miner.domain.enums import PerceptionTask
from fleet_miner.domain.models import ArtifactReference, FrameRecord
from fleet_miner.evaluation.calibration import CalibrationSplitConfig, CalibrationSplitError, split_labeled_frames
from fleet_miner.scoring.model_risk.calibration import (
    CalibrationArtifactError,
    CalibrationArtifactIdentity,
    CalibrationService,
    DepthCalibrationBuilder,
    FrozenCalibrationProviders,
    LIUSCalibrationBuilder,
    LIUSCalibrationExample,
    LocalCalibrationRepository,
    SegmentationCalibrationBuilder,
)
from fleet_miner.scoring.model_risk.contracts import ModelRiskIdentity


def _frame(frame_id: str, *, scene: str | None = None) -> FrameRecord:
    return FrameRecord(
        dataset_id="benchmark",
        frame_id=frame_id,
        native_id=frame_id,
        image_uri=f"{frame_id}.jpg",
        scene=scene,
        ground_truth_refs={
            PerceptionTask.DETECTION: (ArtifactReference(uri=f"gt://{frame_id}", artifact_type="gt"),)
        },
    )


def _identity(*, version: str = "1", config_hash: str = "config", checkpoint_ref: str = "checkpoint-a", split: str = "split-a", method: str = "lius", task: PerceptionTask = PerceptionTask.DETECTION) -> CalibrationArtifactIdentity:
    return CalibrationArtifactIdentity(
        task=task,
        dataset_id="benchmark",
        method=method,
        model=ModelRiskIdentity("model", version, config_hash, "risk-v1"),
        checkpoint_ref=checkpoint_ref,
        split_hash=split,
        calibration_config_version="cal-v1",
    )


def test_split_is_deterministic_disjoint_complete_and_group_safe() -> None:
    frames = tuple(_frame(str(index), scene=f"scene-{index // 2}") for index in range(10))
    left = split_labeled_frames(frames, CalibrationSplitConfig(seed=7))
    right = split_labeled_frames(frames, CalibrationSplitConfig(seed=7))

    assert left == right
    assert not set(left.calibration_frame_ids) & set(left.evaluation_frame_ids)
    assert set(left.calibration_frame_ids) | set(left.evaluation_frame_ids) == {frame.frame_id for frame in frames}
    assert all(not (set(ids) & set(left.calibration_frame_ids) and set(ids) & set(left.evaluation_frame_ids)) for ids in (("0", "1"), ("2", "3"), ("4", "5"), ("6", "7"), ("8", "9")))


def test_split_supports_non_default_fraction_and_rejects_tiny_data() -> None:
    frames = tuple(_frame(str(index)) for index in range(10))
    split = split_labeled_frames(frames, CalibrationSplitConfig(calibration_fraction=0.30, seed=2))
    assert len(split.calibration_frame_ids) == 3
    with pytest.raises(CalibrationSplitError):
        split_labeled_frames((_frame("only"),))


def test_split_manifest_is_persisted_with_matching_calibration_artifact(tmp_path: Path) -> None:
    split = split_labeled_frames(tuple(_frame(str(index)) for index in range(5)))
    identity = _identity(split=split.split_hash)
    artifact = LIUSCalibrationBuilder().fit(
        identity=identity,
        examples=(
            LIUSCalibrationExample(1, 0.9, 4, 0.6),
            LIUSCalibrationExample(1, 0.2, 0, 0.1),
        ),
        tau_tp=0.50,
    )
    service = CalibrationService(LocalCalibrationRepository(tmp_path))
    service.save(artifact, split_manifest=split.to_manifest())

    loaded = service.load(artifact.identity)
    assert loaded is not None
    assert loaded.split_manifest is not None
    assert loaded.split_manifest["split_hash"] == split.split_hash
    with pytest.raises(CalibrationArtifactError, match="split manifest hash"):
        service.save(artifact, split_manifest={**split.to_manifest(), "split_hash": "wrong"})


def test_artifact_identity_changes_for_material_model_split_and_method_inputs() -> None:
    base = _identity()
    assert base.artifact_id != _identity(version="2").artifact_id
    assert base.artifact_id != _identity(config_hash="config-b").artifact_id
    assert base.artifact_id != _identity(checkpoint_ref="checkpoint-b").artifact_id
    assert base.artifact_id != _identity(split="split-b").artifact_id
    assert base.artifact_id != _identity(method="other").artifact_id


def test_g3_checkpoint_fingerprint_is_identity_material_and_same_content_save_is_immutable(tmp_path: Path) -> None:
    base = _identity()
    fingerprinted = replace(base, checkpoint_fingerprint="verified-checkpoint")
    assert base.artifact_id != fingerprinted.artifact_id
    artifact = LIUSCalibrationBuilder().fit(
        identity=fingerprinted,
        examples=(LIUSCalibrationExample(1, 0.9, 4, 0.6), LIUSCalibrationExample(1, 0.2, 0, 0.1)),
        tau_tp=0.5,
    )
    repository = LocalCalibrationRepository(tmp_path)
    repository.save(artifact)
    repository.save(artifact)
    conflicting = replace(artifact, payload={"classes": {}})
    with pytest.raises(CalibrationArtifactError, match="immutable identity"):
        repository.save(conflicting)


def test_lius_fit_uses_tau_labels_and_round_trips_without_default_coefficients(tmp_path: Path) -> None:
    examples = (
        LIUSCalibrationExample(1, 0.9, 4, 0.6),
        LIUSCalibrationExample(1, 0.2, 0, 0.1),
        LIUSCalibrationExample(2, 0.8, 2, 0.4),  # class 2 has only FP at tau .5
    )
    identity = _identity()
    artifact = LIUSCalibrationBuilder().fit(identity=identity, examples=examples, tau_tp=0.50)
    assert "1" in artifact.payload["classes"]
    assert "2" not in artifact.payload["classes"]
    repo = LocalCalibrationRepository(tmp_path)
    repo.save(artifact)
    loaded = repo.load(artifact.identity)
    assert loaded == artifact
    assert repo.load(_identity(version="2")) is None


def test_segmentation_and_depth_artifacts_round_trip(tmp_path: Path) -> None:
    segmentation_identity = _identity(task=PerceptionTask.SEGMENTATION, method="pixel_entropy_gmm_all")
    depth_identity = _identity(task=PerceptionTask.DEPTH, method="tta_relative_disagreement")
    segmentation = SegmentationCalibrationBuilder().fit(identity=segmentation_identity, features=((0.1, 0.2), (0.3, 0.5), (0.2, 0.4)))
    depth = DepthCalibrationBuilder().fit(identity=depth_identity, raw_scores=(0.1, 0.2, 0.8))
    repo = LocalCalibrationRepository(tmp_path)
    repo.save(segmentation)
    repo.save(depth)
    assert repo.load(segmentation.identity) == segmentation
    assert repo.load(depth.identity) == depth


def test_frozen_providers_only_serve_their_matching_artifact_identity() -> None:
    identity = _identity()
    artifact = LIUSCalibrationBuilder().fit(
        identity=identity,
        examples=(
            LIUSCalibrationExample(1, 0.9, 4, 0.6),
            LIUSCalibrationExample(1, 0.2, 0, 0.1),
        ),
        tau_tp=0.50,
    )
    provider = FrozenCalibrationProviders(artifact)

    assert provider.get(artifact.identity.to_model_risk_identity(), 1) is not None
    assert provider.get(_identity(version="other").to_model_risk_identity(), 1) is None


def test_lius_fit_parameter_changes_change_artifact_identity() -> None:
    identity = _identity()
    examples = (
        LIUSCalibrationExample(1, 0.9, 4, 0.6),
        LIUSCalibrationExample(1, 0.2, 0, 0.1),
    )
    lower_tau = LIUSCalibrationBuilder().fit(identity=identity, examples=examples, tau_tp=0.5)
    higher_tau = LIUSCalibrationBuilder().fit(identity=identity, examples=examples, tau_tp=0.7)

    assert lower_tau.identity.artifact_id != higher_tau.identity.artifact_id
    assert "1" in lower_tau.payload["classes"]
    assert "1" not in higher_tau.payload["classes"]
