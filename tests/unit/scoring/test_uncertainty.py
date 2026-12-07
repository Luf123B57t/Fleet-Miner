"""Generic uncertainty boundary tests; no model algorithm executes here."""

import pytest

from fleet_miner.domain.enums import PerceptionTask, UncertaintyStatus
from fleet_miner.domain.models import DetectionOutput, FrameRecord, UncertaintyResult
from fleet_miner.inference.models import DetectionCapabilities, DetectionSuppressionMode
from fleet_miner.scoring.model_risk.contracts import ModelRiskContext, ModelRiskIdentity
from fleet_miner.scoring.uncertainty import (
    ModelRiskInputError,
    UncertaintyAdapter,
    build_non_scoring_result,
    build_ok_result,
)


class UnsupportedDetectionUncertainty:
    method = "future_method"

    def estimate(self, context: ModelRiskContext) -> UncertaintyResult:
        return build_non_scoring_result(
            context,
            method="future_method",
            status=UncertaintyStatus.UNSUPPORTED,
            diagnostic_code="not_implemented",
        )


def _context() -> ModelRiskContext:
    return ModelRiskContext(
        frame=FrameRecord(
            dataset_id="dataset-a",
            frame_id="frame-a",
            native_id="native-a",
            image_uri="frame-a.jpg",
        ),
        prediction=DetectionOutput(task_type=PerceptionTask.DETECTION),
        capabilities=DetectionCapabilities(
            suppression_mode=DetectionSuppressionMode.NMS_FREE,
            pre_nms_output_available=False,
            class_probabilities_available=True,
            tta_compatible=True,
        ),
        identity=ModelRiskIdentity(
            model_id="model-a",
            model_version="1",
            config_hash="hash-a",
            method_config_version="risk-v1",
        ),
    )


def test_uncertainty_adapter_is_task_specific_and_has_no_default_algorithm() -> None:
    adapter = UnsupportedDetectionUncertainty()
    assert isinstance(adapter, UncertaintyAdapter)
    result = adapter.estimate(_context())
    assert result.status == "unsupported"
    assert result.frame_score_normalized is None
    assert result.components["diagnostic_code"] == "not_implemented"


def test_ok_result_uses_canonical_identity_and_finite_scores() -> None:
    result = build_ok_result(
        _context(),
        method="future_method",
        raw=2.0,
        normalized=0.5,
        components={"source": "unit"},
    )

    assert result.status is UncertaintyStatus.OK
    assert result.frame_score_raw == 2.0
    assert result.frame_score_normalized == 0.5
    assert result.model_id == "model-a"
    assert result.method_config_version == "risk-v1"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True])
def test_ok_result_rejects_invalid_numeric_values(value: object) -> None:
    with pytest.raises(ModelRiskInputError):
        build_ok_result(
            _context(),
            method="future_method",
            raw=value,  # type: ignore[arg-type]
            normalized=0.5,
        )


def test_non_scoring_builder_rejects_ok_status() -> None:
    with pytest.raises(ModelRiskInputError, match="cannot use OK"):
        build_non_scoring_result(
            _context(),
            method="future_method",
            status=UncertaintyStatus.OK,
            diagnostic_code="invalid",
        )
