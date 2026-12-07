import pytest

from fleet_miner.domain.enums import PerceptionTask, UncertaintyStatus
from fleet_miner.domain.models import ArtifactReference, FrameRecord, SegmentationOutput
from fleet_miner.inference.models import SegmentationCapabilities
from fleet_miner.scoring.model_risk.calibration import (
    CalibrationArtifactIdentity,
    FrozenCalibrationProviders,
    SegmentationCalibrationBuilder,
)
from fleet_miner.scoring.model_risk.contracts import (
    CalibrationIdentity,
    DenseArray,
    ModelRiskContext,
    ModelRiskIdentity,
)
from fleet_miner.scoring.model_risk.segmentation import (
    PixelEntropyCalculator,
    SegFormerGMMAllUncertaintyAdapter,
    SegmentationRiskConfig,
    SegmentationSignalSource,
)
from fleet_miner.scoring.normalization import FrozenECDFNormalizer
from fleet_miner.scoring.uncertainty import ModelRiskExecutionError, ModelRiskInputError


def _reference(name: str) -> ArtifactReference:
    return ArtifactReference(uri=f"file:///artifacts/{name}.bin", artifact_type=name)


def _identity() -> ModelRiskIdentity:
    return ModelRiskIdentity("segformer-a", "1", "hash-a", "risk-v1")


def _calibration() -> CalibrationIdentity:
    return CalibrationIdentity(
        "seg-cal-a",
        "dataset-a",
        "pixel_entropy_gmm_all",
        _identity(),
    )


def _context(
    output: SegmentationOutput,
    *,
    logits: bool,
    probabilities: bool,
) -> ModelRiskContext:
    return ModelRiskContext(
        frame=FrameRecord(
            dataset_id="dataset-a",
            frame_id="frame-a",
            native_id="native-a",
            image_uri="frame-a.jpg",
        ),
        prediction=output,
        capabilities=SegmentationCapabilities(
            pixel_logits_available=logits,
            probability_map_available=probabilities,
        ),
        identity=_identity(),
    )


class FakeReader:
    def __init__(self, arrays: dict[str, DenseArray]) -> None:
        self.arrays = arrays

    def read(self, reference: ArtifactReference) -> DenseArray:
        try:
            return self.arrays[reference.uri]
        except KeyError as exc:
            raise ModelRiskExecutionError("missing artifact") from exc


class RecordingFeatureExtractor:
    def __init__(self) -> None:
        self.received: DenseArray | None = None

    def extract(self, entropy_map: DenseArray) -> tuple[float, ...]:
        self.received = entropy_map
        return (sum(entropy_map.values) / len(entropy_map.values), max(entropy_map.values))


class FakeGMMProvider:
    def __init__(self, score: float | None = 2.0) -> None:
        self.score = score

    def score_nll(
        self,
        features: tuple[float, ...],
        calibration: CalibrationIdentity,
    ) -> float | None:
        return self.score


class FakeECDFProvider:
    def __init__(self, normalizer: FrozenECDFNormalizer | None) -> None:
        self.normalizer = normalizer

    def get(self, calibration: CalibrationIdentity) -> FrozenECDFNormalizer | None:
        return self.normalizer


def _output(*, logits: bool = False, probabilities: bool = True) -> SegmentationOutput:
    return SegmentationOutput(
        task_type=PerceptionTask.SEGMENTATION,
        mask_ref=_reference("mask"),
        logits_ref=_reference("logits") if logits else None,
        probability_map_ref=_reference("probabilities") if probabilities else None,
        height=1,
        width=2,
    )


def test_pixel_entropy_from_probabilities_is_normalized() -> None:
    result = PixelEntropyCalculator().compute(
        DenseArray(shape=(2, 2), values=(0.5, 1.0, 0.5, 0.0)),
        source=SegmentationSignalSource.PROBABILITIES,
        class_axis=0,
        probability_tolerance=1e-6,
    )

    assert result.shape == (2,)
    assert result.values == pytest.approx((1.0, 0.0))


def test_pixel_entropy_uses_stable_softmax_for_large_logits() -> None:
    result = PixelEntropyCalculator().compute(
        DenseArray(shape=(1, 2), values=(1000.0, 1000.0)),
        source=SegmentationSignalSource.LOGITS,
        class_axis=1,
        probability_tolerance=1e-6,
    )

    assert result.values == pytest.approx((1.0,))


@pytest.mark.parametrize("source", list(SegmentationSignalSource))
def test_numpy_entropy_matches_scalar_reference(source: SegmentationSignalSource) -> None:
    import math

    import numpy as np

    rng = np.random.default_rng(221)
    values = rng.normal(size=(7, 5, 4))
    if source is SegmentationSignalSource.PROBABILITIES:
        values = np.exp(values)
        values /= values.sum(axis=0, keepdims=True)
    dense = DenseArray(values.shape, tuple(float(value) for value in values.reshape(-1)))
    calculator = PixelEntropyCalculator()

    actual = calculator.compute_numpy(
        values, source=source, class_axis=0, probability_tolerance=1e-6
    )
    expected = []
    for row in range(5):
        for col in range(4):
            probabilities = calculator._probabilities(
                dense, source, 0, (row, col), (20, 4, 1), 7, 1e-6
            )
            expected.append(
                -sum(value * math.log(value) for value in probabilities if value > 0)
                / math.log(7)
            )

    np.testing.assert_allclose(actual.reshape(-1), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "array",
    [
        DenseArray(shape=(2, 1), values=(-0.1, 1.1)),
        DenseArray(shape=(2, 1), values=(0.2, 0.2)),
    ],
)
def test_pixel_entropy_rejects_invalid_probability_domain(array: DenseArray) -> None:
    with pytest.raises(ModelRiskInputError):
        PixelEntropyCalculator().compute(
            array,
            source=SegmentationSignalSource.PROBABILITIES,
            class_axis=0,
            probability_tolerance=1e-6,
        )


def test_pixel_entropy_rejects_invalid_class_axis_and_single_class() -> None:
    calculator = PixelEntropyCalculator()
    with pytest.raises(ModelRiskInputError, match="class_axis"):
        calculator.compute(
            DenseArray(shape=(2, 1), values=(0.5, 0.5)),
            source=SegmentationSignalSource.PROBABILITIES,
            class_axis=3,
            probability_tolerance=1e-6,
        )
    with pytest.raises(ModelRiskInputError, match="more than one class"):
        calculator.compute(
            DenseArray(shape=(1, 1), values=(1.0,)),
            source=SegmentationSignalSource.PROBABILITIES,
            class_axis=0,
            probability_tolerance=1e-6,
        )


def test_segmentation_gmm_seam_returns_nll_and_frozen_ecdf_score() -> None:
    output = _output()
    array = DenseArray(shape=(2, 2), values=(0.5, 0.9, 0.5, 0.1))
    extractor = RecordingFeatureExtractor()
    adapter = SegFormerGMMAllUncertaintyAdapter(
        config=SegmentationRiskConfig(SegmentationSignalSource.PROBABILITIES),
        reader=FakeReader({output.probability_map_ref.uri: array}),  # type: ignore[union-attr]
        calibration=_calibration(),
        feature_extractor=extractor,
        gmm_provider=FakeGMMProvider(2.0),
        ecdf_provider=FakeECDFProvider(
            FrozenECDFNormalizer("seg-cal-a", (1.0, 2.0, 3.0), "segmentation_ecdf")
        ),
    )

    result = adapter.estimate(_context(output, logits=False, probabilities=True))

    assert result.status is UncertaintyStatus.OK
    assert result.frame_score_raw == 2.0
    assert result.frame_score_normalized == pytest.approx(2 / 3)
    assert extractor.received is not None
    assert all(0 <= value <= 1 for value in extractor.received.values)
    assert result.uncertainty_map_ref is None
    assert result.components["calibration_id"] == "seg-cal-a"


def test_segmentation_consumes_fitted_gmm_and_ecdf_without_refitting() -> None:
    output = _output()
    artifact_identity = CalibrationArtifactIdentity(
        task=PerceptionTask.SEGMENTATION,
        dataset_id="dataset-a",
        method="pixel_entropy_gmm_all",
        model=_identity(),
        checkpoint_ref="checkpoint-a",
        split_hash="split-a",
        calibration_config_version="cal-v1",
    )
    artifact = SegmentationCalibrationBuilder().fit(
        identity=artifact_identity,
        features=((0.2, 0.4), (0.3, 0.6), (0.4, 0.8)),
    )
    provider = FrozenCalibrationProviders(artifact)
    result = SegFormerGMMAllUncertaintyAdapter(
        config=SegmentationRiskConfig(SegmentationSignalSource.PROBABILITIES),
        reader=FakeReader(
            {output.probability_map_ref.uri: DenseArray((2, 2), (0.5, 0.9, 0.5, 0.1))}  # type: ignore[union-attr]
        ),
        calibration=artifact.identity.to_model_risk_identity(),
        feature_extractor=RecordingFeatureExtractor(),
        gmm_provider=provider,
        ecdf_provider=provider,
    ).estimate(_context(output, logits=False, probabilities=True))

    assert result.status is UncertaintyStatus.OK
    assert result.components["calibration_id"] == artifact.identity.artifact_id


def test_segmentation_requires_declared_signal_without_fallback() -> None:
    output = _output(probabilities=True)
    adapter = SegFormerGMMAllUncertaintyAdapter(
        config=SegmentationRiskConfig(SegmentationSignalSource.LOGITS),
        reader=FakeReader({}),
        calibration=None,
        feature_extractor=None,
        gmm_provider=None,
        ecdf_provider=None,
    )

    result = adapter.estimate(_context(output, logits=False, probabilities=True))

    assert result.status is UncertaintyStatus.UNSUPPORTED
    assert result.frame_score_normalized is None


def test_segmentation_empty_pixels_and_missing_calibration_are_explicit() -> None:
    output = _output()
    context = _context(output, logits=False, probabilities=True)
    empty = SegFormerGMMAllUncertaintyAdapter(
        config=SegmentationRiskConfig(SegmentationSignalSource.PROBABILITIES),
        reader=FakeReader(
            {output.probability_map_ref.uri: DenseArray(shape=(2, 0), values=())}  # type: ignore[union-attr]
        ),
        calibration=None,
        feature_extractor=None,
        gmm_provider=None,
        ecdf_provider=None,
    ).estimate(context)
    uncalibrated = SegFormerGMMAllUncertaintyAdapter(
        config=SegmentationRiskConfig(SegmentationSignalSource.PROBABILITIES),
        reader=FakeReader(
            {output.probability_map_ref.uri: DenseArray(shape=(2, 1), values=(0.5, 0.5))}  # type: ignore[union-attr]
        ),
        calibration=None,
        feature_extractor=None,
        gmm_provider=None,
        ecdf_provider=None,
    ).estimate(context)

    assert empty.status is UncertaintyStatus.NO_PREDICTION
    assert uncalibrated.status is UncertaintyStatus.UNCALIBRATED


def test_segmentation_reader_failure_and_invalid_probabilities_return_error() -> None:
    output = _output()
    context = _context(output, logits=False, probabilities=True)
    missing = SegFormerGMMAllUncertaintyAdapter(
        config=SegmentationRiskConfig(SegmentationSignalSource.PROBABILITIES),
        reader=FakeReader({}),
        calibration=_calibration(),
        feature_extractor=RecordingFeatureExtractor(),
        gmm_provider=FakeGMMProvider(),
        ecdf_provider=FakeECDFProvider(None),
    ).estimate(context)
    invalid = SegFormerGMMAllUncertaintyAdapter(
        config=SegmentationRiskConfig(SegmentationSignalSource.PROBABILITIES),
        reader=FakeReader(
            {output.probability_map_ref.uri: DenseArray(shape=(2, 1), values=(0.2, 0.2))}  # type: ignore[union-attr]
        ),
        calibration=_calibration(),
        feature_extractor=RecordingFeatureExtractor(),
        gmm_provider=FakeGMMProvider(),
        ecdf_provider=FakeECDFProvider(None),
    ).estimate(context)

    assert missing.status is UncertaintyStatus.ERROR
    assert invalid.status is UncertaintyStatus.ERROR
    assert invalid.components["diagnostic_code"] == "invalid_segmentation_probabilities"
