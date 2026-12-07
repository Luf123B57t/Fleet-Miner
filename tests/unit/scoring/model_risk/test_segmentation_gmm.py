from fleet_miner.domain.enums import PerceptionTask
from fleet_miner.scoring.model_risk.calibration import (
    CalibrationArtifactIdentity,
    FrozenCalibrationProviders,
    SegmentationCalibrationBuilder,
)
from fleet_miner.scoring.model_risk.contracts import ModelRiskIdentity


def test_general_segmentation_gmm_persists_json_safe_parameters_and_scores() -> None:
    identity = CalibrationArtifactIdentity(
        task=PerceptionTask.SEGMENTATION,
        dataset_id="calibration",
        method="pixel_entropy_gmm_all",
        model=ModelRiskIdentity("seg", "1", "model", "seg-gmm-all-v1"),
        checkpoint_ref="local",
        split_hash="split",
        calibration_config_version="seg-gmm-all-v1",
    )
    features = tuple(tuple((row + column) / 100.0 for column in range(16)) for row in range(10))
    artifact = SegmentationCalibrationBuilder().fit(identity=identity, features=features)

    assert artifact.payload["feature_schema_version"] == "SEG_GMM_ALL_SCHEMA_V1"
    assert 1 <= artifact.payload["component_count"] <= 5
    assert len(artifact.payload["scaler_mean"]) == 16
    assert FrozenCalibrationProviders(artifact).score_nll(
        features[0], artifact.identity.to_model_risk_identity()
    ) is not None

