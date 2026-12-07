import pytest

from fleet_miner.domain.enums import DepthType, PerceptionTask, UncertaintyStatus
from fleet_miner.domain.models import ArtifactReference, DepthOutput, FrameRecord
from fleet_miner.inference.models import DepthCapabilities
from fleet_miner.scoring.model_risk.calibration import (
    CalibrationArtifactIdentity,
    DepthCalibrationBuilder,
    FrozenCalibrationProviders,
)
from fleet_miner.scoring.model_risk.contracts import (
    CalibrationIdentity,
    DenseArray,
    ModelRiskContext,
    ModelRiskIdentity,
    TTAPass,
    TTAPolicy,
    TTATransform,
    TTATransformKind,
)
from fleet_miner.scoring.model_risk.depth import (
    DepthTTAConfig,
    DepthTTAUncertaintyAdapter,
)
from fleet_miner.scoring.normalization import FrozenECDFNormalizer
from fleet_miner.scoring.uncertainty import ModelRiskExecutionError


def _reference(name: str) -> ArtifactReference:
    return ArtifactReference(uri=f"file:///artifacts/{name}.bin", artifact_type=name)


def _identity() -> ModelRiskIdentity:
    return ModelRiskIdentity("depth-a", "1", "hash-a", "risk-v1")


def _calibration() -> CalibrationIdentity:
    return CalibrationIdentity(
        "depth-cal-a",
        "dataset-a",
        "tta_relative_disagreement",
        _identity(),
    )


def _output(
    name: str,
    *,
    depth_type: DepthType = DepthType.RELATIVE,
    mask: bool = True,
) -> DepthOutput:
    return DepthOutput(
        task_type=PerceptionTask.DEPTH,
        depth_map_ref=_reference(f"{name}-depth"),
        depth_type=depth_type,
        valid_mask_ref=_reference(f"{name}-mask") if mask else None,
        height=1,
        width=2,
    )


def _context(
    output: DepthOutput,
    *,
    mask_available: bool,
    tta: bool = True,
) -> ModelRiskContext:
    return ModelRiskContext(
        frame=FrameRecord(
            dataset_id="dataset-a",
            frame_id="frame-a",
            native_id="native-a",
            image_uri="frame-a.jpg",
        ),
        prediction=output,
        capabilities=DepthCapabilities(
            depth_types=frozenset({output.depth_type}),
            valid_mask_available=mask_available,
            tta_compatible=tta,
        ),
        identity=_identity(),
    )


def _policy(*, flip: bool = True) -> TTAPolicy:
    second = (
        TTATransform(TTATransformKind.HORIZONTAL_FLIP)
        if flip
        else TTATransform(TTATransformKind.BRIGHTNESS, factor=1.1)
    )
    return TTAPolicy((TTATransform(TTATransformKind.ORIGINAL), second))


class FakeExecutor:
    def __init__(self, passes: tuple[TTAPass, ...]) -> None:
        self.passes = passes

    def run(self, frame: FrameRecord, policy: TTAPolicy, *, canonical_prediction) -> tuple[TTAPass, ...]:
        return self.passes


class FakeReader:
    def __init__(self, arrays: dict[str, DenseArray]) -> None:
        self.arrays = arrays

    def read(self, reference: ArtifactReference) -> DenseArray:
        try:
            return self.arrays[reference.uri]
        except KeyError as exc:
            raise ModelRiskExecutionError("missing artifact") from exc


class FakeECDFProvider:
    def __init__(self, normalizer: FrozenECDFNormalizer | None) -> None:
        self.normalizer = normalizer

    def get(self, calibration: CalibrationIdentity) -> FrozenECDFNormalizer | None:
        return self.normalizer


class FirstPixelValidity:
    def valid_mask(self, depth: DenseArray, depth_type: DepthType) -> tuple[bool, ...]:
        return (True,) + (False,) * (len(depth.values) - 1)


def _adapter(
    *,
    policy: TTAPolicy,
    passes: tuple[TTAPass, ...],
    arrays: dict[str, DenseArray],
    validity_policy: FirstPixelValidity | None = None,
    calibration: CalibrationIdentity | None = None,
) -> DepthTTAUncertaintyAdapter:
    return DepthTTAUncertaintyAdapter(
        config=DepthTTAConfig(policy=policy),
        executor=FakeExecutor(passes),
        reader=FakeReader(arrays),
        calibration=calibration,
        ecdf_provider=FakeECDFProvider(
            FrozenECDFNormalizer("depth-cal-a", (0.0, 0.1, 0.5), "depth_ecdf")
        )
        if calibration is not None
        else None,
        validity_policy=validity_policy,
    )


def test_relative_depth_inverse_flip_and_median_alignment() -> None:
    original = _output("original")
    flipped = _output("flipped")
    policy = _policy()
    passes = (
        TTAPass(policy.transforms[0], original, 2, 1),
        TTAPass(policy.transforms[1], flipped, 2, 1),
    )
    arrays = {
        original.depth_map_ref.uri: DenseArray((1, 2), (1.0, 2.0)),
        original.valid_mask_ref.uri: DenseArray((1, 2), (1.0, 1.0)),  # type: ignore[union-attr]
        flipped.depth_map_ref.uri: DenseArray((1, 2), (4.0, 2.0)),
        flipped.valid_mask_ref.uri: DenseArray((1, 2), (1.0, 1.0)),  # type: ignore[union-attr]
    }

    result = _adapter(
        policy=policy,
        passes=passes,
        arrays=arrays,
        calibration=_calibration(),
    ).estimate(_context(original, mask_available=True))

    assert result.status is UncertaintyStatus.OK
    assert result.frame_score_raw == pytest.approx(0.0)
    assert result.frame_score_normalized == pytest.approx(1 / 3)
    assert result.components["depth_type"] == "relative"


def test_depth_consumes_fitted_ecdf_without_adding_evaluation_scores() -> None:
    artifact_identity = CalibrationArtifactIdentity(
        task=PerceptionTask.DEPTH,
        dataset_id="dataset-a",
        method="tta_relative_disagreement",
        model=_identity(),
        checkpoint_ref="checkpoint-a",
        split_hash="split-a",
        calibration_config_version="cal-v1",
    )
    artifact = DepthCalibrationBuilder().fit(
        identity=artifact_identity,
        raw_scores=(0.1, 0.2, 0.8),
    )
    provider = FrozenCalibrationProviders(artifact)
    original = _output("original")
    flipped = _output("flipped")
    policy = _policy()
    passes = (
        TTAPass(policy.transforms[0], original, 2, 1),
        TTAPass(policy.transforms[1], flipped, 2, 1),
    )
    arrays = {
        original.depth_map_ref.uri: DenseArray((1, 2), (1.0, 2.0)),
        original.valid_mask_ref.uri: DenseArray((1, 2), (1.0, 1.0)),  # type: ignore[union-attr]
        flipped.depth_map_ref.uri: DenseArray((1, 2), (4.0, 2.0)),
        flipped.valid_mask_ref.uri: DenseArray((1, 2), (1.0, 1.0)),  # type: ignore[union-attr]
    }
    result = DepthTTAUncertaintyAdapter(
        config=DepthTTAConfig(policy=policy),
        executor=FakeExecutor(passes),
        reader=FakeReader(arrays),
        calibration=artifact.identity.to_model_risk_identity(),
        ecdf_provider=provider,
    ).estimate(_context(original, mask_available=True))

    assert result.status is UncertaintyStatus.OK
    assert artifact.payload["reference_scores"] == (0.1, 0.2, 0.8)


def test_metric_depth_is_compared_directly_without_scale_alignment() -> None:
    original = _output("original", depth_type=DepthType.METRIC)
    second = _output("second", depth_type=DepthType.METRIC)
    policy = _policy(flip=False)
    passes = (
        TTAPass(policy.transforms[0], original, 2, 1),
        TTAPass(policy.transforms[1], second, 2, 1),
    )
    arrays = {
        original.depth_map_ref.uri: DenseArray((1, 2), (1.0, 1.0)),
        original.valid_mask_ref.uri: DenseArray((1, 2), (1.0, 1.0)),  # type: ignore[union-attr]
        second.depth_map_ref.uri: DenseArray((1, 2), (2.0, 2.0)),
        second.valid_mask_ref.uri: DenseArray((1, 2), (1.0, 1.0)),  # type: ignore[union-attr]
    }

    result = _adapter(
        policy=policy,
        passes=passes,
        arrays=arrays,
        calibration=_calibration(),
    ).estimate(_context(original, mask_available=True))

    assert result.status is UncertaintyStatus.OK
    assert result.frame_score_raw == pytest.approx(0.5 / 1.500001)
    assert result.frame_score_normalized == pytest.approx(2 / 3)


def test_missing_mask_requires_explicit_validity_policy() -> None:
    original = _output("original", mask=False)
    second = _output("second", mask=False)
    policy = _policy(flip=False)
    passes = (
        TTAPass(policy.transforms[0], original, 2, 1),
        TTAPass(policy.transforms[1], second, 2, 1),
    )
    arrays = {
        original.depth_map_ref.uri: DenseArray((1, 2), (1.0, -100.0)),
        second.depth_map_ref.uri: DenseArray((1, 2), (1.0, 100.0)),
    }
    context = _context(original, mask_available=False)
    unsupported = _adapter(
        policy=policy,
        passes=passes,
        arrays=arrays,
        calibration=_calibration(),
    ).estimate(context)
    supported = _adapter(
        policy=policy,
        passes=passes,
        arrays=arrays,
        validity_policy=FirstPixelValidity(),
        calibration=_calibration(),
    ).estimate(context)

    assert unsupported.status is UncertaintyStatus.UNSUPPORTED
    assert unsupported.components["diagnostic_code"] == "depth_validity_policy_unavailable"
    assert supported.status is UncertaintyStatus.OK
    assert supported.frame_score_raw == pytest.approx(0.0)


def test_depth_empty_mask_near_zero_median_and_missing_calibration_are_explicit() -> None:
    original = _output("original")
    second = _output("second")
    policy = _policy(flip=False)
    passes = (
        TTAPass(policy.transforms[0], original, 2, 1),
        TTAPass(policy.transforms[1], second, 2, 1),
    )
    empty_arrays = {
        original.depth_map_ref.uri: DenseArray((1, 2), (1.0, 2.0)),
        original.valid_mask_ref.uri: DenseArray((1, 2), (0.0, 0.0)),  # type: ignore[union-attr]
        second.depth_map_ref.uri: DenseArray((1, 2), (1.0, 2.0)),
        second.valid_mask_ref.uri: DenseArray((1, 2), (1.0, 1.0)),  # type: ignore[union-attr]
    }
    zero_arrays = {
        original.depth_map_ref.uri: DenseArray((1, 2), (0.0, 0.0)),
        original.valid_mask_ref.uri: DenseArray((1, 2), (1.0, 1.0)),  # type: ignore[union-attr]
        second.depth_map_ref.uri: DenseArray((1, 2), (1.0, 2.0)),
        second.valid_mask_ref.uri: DenseArray((1, 2), (1.0, 1.0)),  # type: ignore[union-attr]
    }
    context = _context(original, mask_available=True)

    empty = _adapter(
        policy=policy,
        passes=passes,
        arrays=empty_arrays,
        calibration=_calibration(),
    ).estimate(context)
    zero = _adapter(
        policy=policy,
        passes=passes,
        arrays=zero_arrays,
        calibration=_calibration(),
    ).estimate(context)
    uncalibrated = _adapter(
        policy=policy,
        passes=passes,
        arrays=empty_arrays,
        calibration=None,
    ).estimate(context)

    assert empty.status is UncertaintyStatus.NO_PREDICTION
    assert zero.status is UncertaintyStatus.ERROR
    assert uncalibrated.status is UncertaintyStatus.UNCALIBRATED


def test_depth_requires_tta_capability() -> None:
    original = _output("original")
    adapter = _adapter(policy=_policy(), passes=(), arrays={}, calibration=_calibration())

    result = adapter.estimate(_context(original, mask_available=True, tta=False))

    assert result.status is UncertaintyStatus.UNSUPPORTED
