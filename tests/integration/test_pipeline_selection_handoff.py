from collections.abc import Sequence

from PIL import Image

from fleet_miner.application.ports import (
    SelectionConfigCommand,
    SelectionConstraintsCommand,
    SelectionWeightsCommand,
    SoftQuotaConfigCommand,
    SoftQuotaContextCommand,
)
from fleet_miner.domain.enums import (
    ModelRiskMethod,
    PerceptionTask,
    QualityStatus,
    SelectionStrategy,
    UncertaintyStatus,
)
from fleet_miner.domain.models import (
    DetectionOutput,
    FrameRecord,
    PredictionOutput,
    UncertaintyResult,
)
from fleet_miner.inference.cache import CachedEmbeddingService, VersionedEmbeddingCache
from fleet_miner.inference.embedding import EmbeddingExtractor, EmbeddingResult, EncoderMetadata
from fleet_miner.inference.models import DetectionCapabilities, DetectionSuppressionMode, QualityConfig
from fleet_miner.inference.perception import PerceptionAdapterRegistry
from fleet_miner.inference.quality import QualityChecker
from fleet_miner.scoring.memory import NoveltyScorer, RarityScorer
from fleet_miner.scoring.model_risk.contracts import ModelRiskContext, ModelRiskIdentity
from fleet_miner.scoring.model_risk.router import UncertaintyRouteConfig, UncertaintyRouter
from fleet_miner.scoring.normalization import FrozenPercentileNormalizer
from fleet_miner.selection.hybrid import HybridSelectionEngine, SelectionCandidate


class FakeEncoder:
    def __init__(self) -> None:
        self.metadata = EncoderMetadata("fake", "v1", "encoder-hash", expected_dimension=2)
        self._vectors = iter(((1.0, 0.0), (0.0, 1.0)))

    def encode_batch(self, images: Sequence[Image.Image]) -> Sequence[Sequence[float]]:
        return (next(self._vectors),)


class FakePerception:
    task_type = PerceptionTask.DETECTION
    model_id = "fake-detector"
    model_family = "fake"
    model_version = "v1"
    checkpoint_ref = None
    capabilities = DetectionCapabilities(
        suppression_mode=DetectionSuppressionMode.NMS_FREE,
        pre_nms_output_available=False,
        class_probabilities_available=True,
        tta_compatible=True,
    )

    def predict(self, frame: FrameRecord) -> PredictionOutput:
        return DetectionOutput(task_type=PerceptionTask.DETECTION, instances=[])


class FakeRiskAdapter:
    method = ModelRiskMethod.DETECTION_TTA.value

    def estimate(self, context: ModelRiskContext) -> UncertaintyResult:
        return UncertaintyResult(
            task_type=context.prediction.task_type,
            method=self.method,
            status=UncertaintyStatus.OK,
            frame_score_raw=0.5,
            frame_score_normalized=0.5,
            method_config_version=context.identity.method_config_version,
        )


def _frame(frame_id: str) -> FrameRecord:
    return FrameRecord(
        dataset_id="dataset",
        frame_id=frame_id,
        native_id=frame_id,
        image_uri=f"{frame_id}.jpg",
    )


def _normalizer(reference_type: str, calibration_id: str) -> FrozenPercentileNormalizer:
    return FrozenPercentileNormalizer(
        calibration_id=calibration_id,
        config_version="cal-v1",
        reference_type=reference_type,  # type: ignore[arg-type]
        encoder_name="fake",
        encoder_version="v1",
        encoder_config_hash="encoder-hash",
        q_low_value=0.0,
        q_high_value=2.0,
    )


def test_public_interfaces_support_configured_quota_orchestration_smoke() -> None:
    frames = (_frame("a"), _frame("b"))
    checker = QualityChecker(QualityConfig(blur_threshold=0, min_brightness=0, max_brightness=1))
    def image_loader(_frame: FrameRecord) -> Image.Image:
        return Image.new("RGB", (4, 4), (127, 127, 127))
    assert all(checker.check(image_loader(frame)).status is QualityStatus.PASS for frame in frames)

    perception = FakePerception()
    adapter = PerceptionAdapterRegistry((perception,)).resolve(
        PerceptionTask.DETECTION,
        "fake-detector",
    )
    router = UncertaintyRouter(
        adapters={ModelRiskMethod.DETECTION_TTA: FakeRiskAdapter()}
    )
    risk_adapter = router.resolve(
        task_type=adapter.task_type,
        capabilities=adapter.capabilities,
        config=UncertaintyRouteConfig(ModelRiskMethod.DETECTION_TTA, "route-v1"),
    )
    cached_embeddings = CachedEmbeddingService(
        extractor=EmbeddingExtractor(FakeEncoder(), image_loader),
        cache=VersionedEmbeddingCache(),
    )
    embeddings = tuple(cached_embeddings.get_or_compute(frame) for frame in frames)
    known_memory = (
        type(embeddings[0])(
            dataset_id="historical",
            frame_id="known",
            vector=(-1.0, 0.0),
            metadata=embeddings[0].metadata,
        ),
    )
    novelty = NoveltyScorer(
        config_version="novelty-v1",
        normalizer=_normalizer("known_memory", "novelty-cal"),
    )
    rarity = RarityScorer(
        config_version="rarity-v1",
        normalizer=_normalizer("current_pool", "rarity-cal"),
    )
    candidates = []
    for frame, embedding in zip(frames, embeddings, strict=True):
        prediction = adapter.predict(frame)
        risk = risk_adapter.estimate(
            ModelRiskContext(
                frame=frame,
                prediction=prediction,
                capabilities=adapter.capabilities,
                identity=ModelRiskIdentity(
                    model_id=adapter.model_id,
                    model_version=adapter.model_version,
                    config_hash="model-hash",
                    method_config_version="risk-v1",
                ),
            )
        )
        candidates.append(
            SelectionCandidate(
                frame=frame,
                embedding=embedding,
                uncertainty=risk,
                novelty=novelty.score(embedding, known_memory).to_score_component(),
                rarity=rarity.score(embedding, embeddings).to_score_component(),
            )
        )

    batch = HybridSelectionEngine().select(
        tuple(candidates),
        SelectionConfigCommand(
            strategy=SelectionStrategy.HYBRID,
            top_k=2,
            seed=7,
            config_version="selection-v1",
            weights=SelectionWeightsCommand(uncertainty=0.5, novelty=0.3, rarity=0.2, quality=0),
            constraints=SelectionConstraintsCommand(
                soft_quota=SoftQuotaConfigCommand(
                    class_max_fraction=0.5,
                    cluster_enabled=False,
                ),
                soft_quota_context=SoftQuotaContextCommand(
                    perception_task=PerceptionTask.DETECTION,
                    class_ids_by_frame={"a": ("common",), "b": ("rare",)},
                    known_class_frame_counts={"common": 100, "rare": 0},
                    known_class_frame_total=100,
                ),
            ),
        ),
    )

    assert batch.selected_frame_ids == ("b", "a")
    assert batch.soft_quota_trace is not None
    assert batch.soft_quota_trace.selected_by_class_quota == ("b",)


def test_handoff_selection_preserves_no_quota_smoke_path() -> None:
    frame = _frame("only")
    candidate = SelectionCandidate(
        frame=frame,
        embedding=EmbeddingResult(
            dataset_id=frame.dataset_id,
            frame_id=frame.frame_id,
            vector=(1.0, 0.0),
            metadata=EncoderMetadata("fake", "v1", "encoder-hash", expected_dimension=2),
        ),
        uncertainty=UncertaintyResult(
            task_type=PerceptionTask.DETECTION,
            method="fake",
            status=UncertaintyStatus.OK,
            frame_score_raw=0.5,
            frame_score_normalized=0.5,
            method_config_version="risk-v1",
        ),
    )
    batch = HybridSelectionEngine().select(
        (candidate,),
        SelectionConfigCommand(
            strategy=SelectionStrategy.HYBRID,
            top_k=1,
            seed=7,
            config_version="selection-v1",
            weights=SelectionWeightsCommand(uncertainty=1.0, novelty=0.0, rarity=0.0, quality=0),
            constraints=SelectionConstraintsCommand(),
        ),
    )

    assert batch.selected_frame_ids == ("only",)
    assert batch.soft_quota_trace is None
