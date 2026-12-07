from PIL import Image

from fleet_miner.domain.enums import BBoxFormat, BBoxUnit, DepthType, PerceptionTask
from fleet_miner.domain.models import (
    ArtifactReference,
    DepthOutput,
    DetectionOutput,
    FrameRecord,
    PredictionRecord,
)
from fleet_miner.scoring.model_risk.contracts import TTAPolicy, TTATransform, TTATransformKind
from fleet_miner.scoring.model_risk.production_tta import (
    ProductionDepthTTAExecutor,
    ProductionDetectionTTAExecutor,
)


def _frame() -> FrameRecord:
    return FrameRecord(dataset_id="d", frame_id="f", native_id="n", image_uri="image.png")


def _policy() -> TTAPolicy:
    return TTAPolicy((
        TTATransform(TTATransformKind.ORIGINAL),
        TTATransform(TTATransformKind.HORIZONTAL_FLIP),
        TTATransform(TTATransformKind.BRIGHTNESS, factor=1.1),
        TTATransform(TTATransformKind.CONTRAST, factor=1.1),
    ))


class _DetectionAdapter:
    def __init__(self) -> None:
        self.calls = 0

    def predict_transformed_image(self, frame, image):
        self.calls += 1
        return DetectionOutput(
            task_type=PerceptionTask.DETECTION,
            instances=[PredictionRecord(
                class_id=1,
                class_name="car",
                confidence=0.9,
                bbox=(1.0, 1.0, 3.0, 3.0),
                bbox_format=BBoxFormat.XYXY,
                bbox_unit=BBoxUnit.PIXEL,
                class_probabilities={"car": 0.9, "person": 0.1},
            )],
        )


class _DepthAdapter:
    def __init__(self) -> None:
        self.calls = 0

    def predict_transformed_image(self, frame, image):
        self.calls += 1
        return DepthOutput(
            task_type=PerceptionTask.DEPTH,
            depth_map_ref=ArtifactReference(uri=f"depth-{self.calls}", artifact_type="depth-map"),
            depth_type=DepthType.RELATIVE,
            valid_mask_ref=ArtifactReference(uri=f"mask-{self.calls}", artifact_type="depth-valid-mask"),
            height=image.height,
            width=image.width,
        )


def test_detection_tta_runs_exactly_four_deterministic_passes() -> None:
    adapter = _DetectionAdapter()
    canonical = _DetectionAdapter().predict_transformed_image(_frame(), Image.new("RGB", (8, 6)))
    executor = ProductionDetectionTTAExecutor(
        adapter=adapter,
        image_loader=lambda frame: Image.new("RGB", (8, 6), (100, 100, 100)),
    )
    first = executor.run(_frame(), _policy(), canonical_prediction=canonical)
    second = executor.run(_frame(), _policy(), canonical_prediction=canonical)

    assert [item.transform.kind for item in first] == list(
        transform.kind for transform in _policy().transforms
    )
    assert first[2].transform.factor == 1.1
    assert first[3].transform.factor == 1.1
    assert adapter.calls == 6
    assert first[0].output == canonical
    assert [item.output.instances[0].bbox for item in first] == [
        item.output.instances[0].bbox for item in second
    ]


def test_depth_tta_reuses_backend_boundary_for_all_passes() -> None:
    adapter = _DepthAdapter()
    canonical = _DepthAdapter().predict_transformed_image(_frame(), Image.new("RGB", (8, 6)))
    executor = ProductionDepthTTAExecutor(
        adapter=adapter,
        image_loader=lambda frame: Image.new("RGB", (8, 6), (100, 100, 100)),
    )

    passes = executor.run(_frame(), _policy(), canonical_prediction=canonical)

    assert len(passes) == 4
    assert adapter.calls == 3
    assert passes[0].output == canonical
    assert all(item.output.task_type is PerceptionTask.DEPTH for item in passes)


def test_tta_progress_callback_reports_only_completed_passes() -> None:
    events: list[tuple[str, int, int]] = []
    executor = ProductionDetectionTTAExecutor(
        adapter=_DetectionAdapter(),
        image_loader=lambda frame: Image.new("RGB", (8, 6)),
        progress_callback=lambda frame, index, total: events.append((frame.frame_id, index, total)),
    )

    canonical = _DetectionAdapter().predict_transformed_image(_frame(), Image.new("RGB", (8, 6)))
    executor.run(_frame(), _policy(), canonical_prediction=canonical)

    assert events == [("f", 1, 4), ("f", 2, 4), ("f", 3, 4), ("f", 4, 4)]
