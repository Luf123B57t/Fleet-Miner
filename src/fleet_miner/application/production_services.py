"""Concrete scoring and selection composition for the production pipeline."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fleet_miner.application.model_verification import ModelVerificationError, assert_exact_profile_capabilities
from fleet_miner.application.orchestrator import (
    ModelRiskUnavailableError,
    OrchestrationStage,
    PipelineContext,
    PipelineExecutionError,
)
from fleet_miner.application.ports import CreateRunCommand
from fleet_miner.application.soft_quota_context import ProductionSoftQuotaContextBuilder
from fleet_miner.application.production_profiles import validate_production_profile
from fleet_miner.domain.enums import PerceptionTask, ProcessingStatus, SelectionStrategy, UncertaintyStatus
from fleet_miner.domain.models import (
    CanonicalAIOutput,
    FrameScore,
    ProcessingError,
    ProvenanceModel,
    ScoreComponent,
    UncertaintyResult,
)
from fleet_miner.inference.detector import _local_image_loader
from fleet_miner.inference.embedding import EmbeddingResult
from fleet_miner.scoring.guide_like import GuideLikeScore, compute_guide_like_scores
from fleet_miner.scoring.memory import BulkKNNProgress, NoveltyScorer, RarityScorer
from fleet_miner.scoring.model_risk.calibration import (
    FrozenCalibrationProviders,
    LocalCalibrationRepository,
)
from fleet_miner.scoring.model_risk.contracts import ModelRiskContext, ModelRiskIdentity
from fleet_miner.scoring.model_risk.depth import DepthTTAConfig, DepthTTAUncertaintyAdapter
from fleet_miner.scoring.model_risk.detection import (
    DetectionTTAConfig,
    DetectionTTAUncertaintyAdapter,
    LIUSConfig,
    LIUSUncertaintyAdapter,
)
from fleet_miner.scoring.model_risk.production_tta import (
    TTA_POLICY_V1_CONFIG_VERSION,
    ProductionDepthTTAExecutor,
    ProductionDetectionTTAExecutor,
)
from fleet_miner.scoring.model_risk.segmentation import (
    SegFormerGMMAllUncertaintyAdapter,
    SegmentationRiskConfig,
    SegmentationSignalSource,
)
from fleet_miner.scoring.model_risk.segmentation_features import (
    NpyDenseArtifactReader,
    SegmentationGMMAllFeatureExtractor,
)
from fleet_miner.scoring.normalization import FrozenPercentileNormalizer
from fleet_miner.selection.hybrid import HybridSelectionBatch, HybridSelectionEngine, SelectionCandidate
from fleet_miner.selection.progress import SelectionProgressCallback, SelectionProgressEvent
from fleet_miner.selection.random import RandomSelectionEngine
from fleet_miner.selection.uncertainty import UncertaintySelectionEngine

_SEGMENTATION_GMM_ALL_MODEL_IDS = frozenset({
    "segformer-b0-ade512", "segformer-b1-ade512", "segformer-b2-ade512",
    "segformer-b3-ade512", "segformer-b4-ade512",
    "deeplabv3-resnet50", "deeplabv3-resnet101", "deeplabv3-mobilenet-v3-large",
})
_RELATIVE_DEPTH_TTA_MODEL_IDS = frozenset({
    "depth-anything-v2-small", "depth-anything-v2-base", "depth-anything-v2-large",
})


@dataclass(frozen=True, slots=True)
class ProductionFrameScore:
    frame: Any
    prediction: Any
    embedding: EmbeddingResult
    uncertainty: UncertaintyResult
    novelty: ScoreComponent | None
    rarity: ScoreComponent | None
    quality: Any | None
    guide_like: GuideLikeScore | None = None


@dataclass(frozen=True, slots=True)
class ProductionScoringResult:
    """Canonical, fully scored candidates handed to the selection engine."""

    frames: tuple[ProductionFrameScore, ...]


def is_lius_class_calibration_gap(result: UncertaintyResult) -> bool:
    """True only for the per-frame LIUS CLC absence that GUIDE-like may rescue."""

    return (
        result.method == "lius"
        and result.status is UncertaintyStatus.UNCALIBRATED
        and result.components.get("diagnostic_code") == "lius_class_calibration_unavailable"
    )


def _lius_calibrated_class_ids(frozen_calibration: object | None) -> frozenset[int]:
    artifact = getattr(frozen_calibration, "artifact", None)
    payload = getattr(artifact, "payload", None)
    classes = payload.get("classes") if isinstance(payload, Mapping) else None
    return frozenset(int(class_id) for class_id in classes) if isinstance(classes, Mapping) else frozenset()


def _model_risk_failure(risk: UncertaintyResult, frame_id: str) -> ModelRiskUnavailableError:
    diagnostic = risk.components.get("diagnostic_code", "unknown_model_risk_diagnostic")
    detail = f"model-risk status={risk.status.value}, diagnostic={diagnostic}, frame_id={frame_id}"
    if risk.status is UncertaintyStatus.UNCALIBRATED:
        if is_lius_class_calibration_gap(risk):
            missing_class = risk.components.get("missing_class_id")
            return ModelRiskUnavailableError(
                "LIUS_CLASS_CALIBRATION_UNAVAILABLE",
                f"LIUS class calibration is unavailable ({detail}, missing_class_id={missing_class}).",
                retryable=False,
            )
        return ModelRiskUnavailableError("MODEL_RISK_UNCALIBRATED", detail, retryable=False)
    if risk.status in {UncertaintyStatus.UNSUPPORTED, UncertaintyStatus.NO_PREDICTION}:
        return ModelRiskUnavailableError("MODEL_RISK_UNSUPPORTED", detail, retryable=False)
    return ModelRiskUnavailableError("MODEL_RISK_EXECUTION_ERROR", detail, retryable=True)


class ProductionCalibrationResolver:
    """Load one compatible frozen model-risk artifact, never fit at runtime."""

    def __init__(self, repository: LocalCalibrationRepository | None = None) -> None:
        self._repository = repository

    def resolve(self, *, model, method: str):
        if self._repository is None:
            return None, None
        method_config_version = self.method_config_version(method)
        identity = ModelRiskIdentity(
            model_id=model.model_id,
            model_version=model.model_version,
            config_hash=model.config_hash or "unconfigured-model",
            method_config_version=method_config_version,
        )
        matches = self._repository.find_compatible(
            task=model.perception_task,
            method=method,
            model=identity,
            checkpoint_ref=model.checkpoint_ref,
            calibration_config_version=method_config_version,
        )
        if len(matches) > 1:
            raise PipelineExecutionError(f"AMBIGUOUS_CALIBRATION: {method}")
        if not matches:
            return None, None
        artifact = matches[0]
        return artifact.identity.to_model_risk_identity(), FrozenCalibrationProviders(artifact)

    @staticmethod
    def method_config_version(method: str) -> str:
        return (
            TTA_POLICY_V1_CONFIG_VERSION
            if method in {"tta_detection_disagreement", "tta_relative_disagreement"}
            else "production-v1"
        )

    def find_candidates(self, *, model, method: str):
        """Discover frozen artifacts only while resolving a missing model hash."""
        if self._repository is None:
            return ()
        method_config_version = self.method_config_version(method)
        return self._repository.find_candidates(
            task=model.perception_task,
            method=method,
            model_id=model.model_id,
            model_version=model.model_version,
            method_config_version=method_config_version,
            checkpoint_ref=model.checkpoint_ref,
            calibration_config_version=method_config_version,
        )


class ProductionModelConfigIdentityResolver:
    """Canonicalize production model config identity before a new run is validated."""

    def __init__(self, calibration_resolver: ProductionCalibrationResolver) -> None:
        self._calibration = calibration_resolver

    def canonicalize_new(self, command: CreateRunCommand) -> CreateRunCommand:
        # G2 deliberately does not discover or choose calibration artifacts.
        # A caller-supplied config hash remains part of the exact model identity;
        # G3 owns artifact lookup and reuse policy.
        return command

    def canonicalize_existing(
        self,
        command: CreateRunCommand,
        locked_command: CreateRunCommand,
    ) -> CreateRunCommand:
        if command.model.config_hash is not None:
            return command
        if self._stable_model_identity(command) != self._stable_model_identity(locked_command):
            raise ValueError("existing run has a different stable model identity")
        return replace(
            command,
            model=replace(command.model, config_hash=locked_command.model.config_hash),
        )

    @staticmethod
    def _stable_model_identity(command: CreateRunCommand) -> tuple[object, ...]:
        profile = validate_production_profile(
            task=command.model.perception_task,
            model_family=command.model.model_family,
            model_version=command.model.model_version,
            model_id=command.model.model_id,
            declared_uncertainty_method=command.model.uncertainty_method,
        )
        return (
            command.model.perception_task,
            command.model.model_family,
            command.model.model_id,
            command.model.model_version,
            command.model.checkpoint_ref,
            profile.uncertainty_method,
        )


class ProductionUncertaintyResolver:
    """Resolve the authoritative U method from model family and capabilities."""

    def __init__(self, *, overrides: Mapping[object, object] | None = None, calibration_resolver=None) -> None:
        self._overrides = dict(overrides or {})
        self._calibration = calibration_resolver or ProductionCalibrationResolver()

    @property
    def routes(self) -> tuple[str, ...]:
        return ("lius", "tta_detection_disagreement", "pixel_entropy_gmm_all", "tta_relative_disagreement")

    def resolve(
        self, *, model, capabilities, pre_nms_provider=None, perception_adapter=None,
        frozen_calibration=None, tta_progress_callback=None,
    ):
        if capabilities is not None and capabilities.task_type is not model.perception_task:
            raise PipelineExecutionError("perception capability task does not match run model task")
        try:
            profile = validate_production_profile(
                task=model.perception_task, model_family=model.model_family,
                model_version=model.model_version,
                model_id=model.model_id, declared_uncertainty_method=model.uncertainty_method,
            )
        except ValueError as error:
            raise PipelineExecutionError(str(error)) from error
        if capabilities is not None:
            try:
                assert_exact_profile_capabilities(profile, capabilities)
            except ModelVerificationError as error:
                raise PipelineExecutionError(f"{error.code}: {error}") from error
        key = (model.perception_task, model.model_family)
        if key in self._overrides:
            adapter = self._overrides[key]
            self._validate_declared_method(model, adapter)
            return adapter
        if model.perception_task in self._overrides:
            adapter = self._overrides[model.perception_task]
            self._validate_declared_method(model, adapter)
            return adapter
        if profile.uncertainty_method == "lius":
            self._validate_declared_method_value(model, profile.uncertainty_method)
            calibration, provider = (None, None) if frozen_calibration is None else (frozen_calibration.artifact.identity.to_model_risk_identity(), frozen_calibration.provider)
            if frozen_calibration is None:
                calibration, provider = self._calibration.resolve(model=model, method="lius")
            return LIUSUncertaintyAdapter(
                config=LIUSConfig(),
                pre_nms_provider=pre_nms_provider,
                calibration_provider=provider,
                calibration=calibration,
            )
        if profile.uncertainty_method == "tta_detection_disagreement":
            self._validate_declared_method_value(model, profile.uncertainty_method)
            return DetectionTTAUncertaintyAdapter(
                config=DetectionTTAConfig(policy=_default_tta_policy()),
                executor=ProductionDetectionTTAExecutor(
                    adapter=perception_adapter,
                    image_loader=_local_image_loader,
                    progress_callback=tta_progress_callback,
                ),
            )
        if profile.model_id in _SEGMENTATION_GMM_ALL_MODEL_IDS:
            self._validate_declared_method_value(model, profile.uncertainty_method)
            calibration, provider = (None, None) if frozen_calibration is None else (frozen_calibration.artifact.identity.to_model_risk_identity(), frozen_calibration.provider)
            if frozen_calibration is None:
                calibration, provider = self._calibration.resolve(model=model, method="pixel_entropy_gmm_all")
            return SegFormerGMMAllUncertaintyAdapter(
                config=SegmentationRiskConfig(
                    signal_source=SegmentationSignalSource.PROBABILITIES,
                    class_axis=0,
                    probability_tolerance=1e-5,
                ),
                reader=NpyDenseArtifactReader(),
                calibration=calibration,
                feature_extractor=SegmentationGMMAllFeatureExtractor(),
                gmm_provider=provider,
                ecdf_provider=provider,
            )
        if profile.model_id in _RELATIVE_DEPTH_TTA_MODEL_IDS:
            self._validate_declared_method_value(model, profile.uncertainty_method)
            calibration, provider = (None, None) if frozen_calibration is None else (frozen_calibration.artifact.identity.to_model_risk_identity(), frozen_calibration.provider)
            if frozen_calibration is None:
                calibration, provider = self._calibration.resolve(model=model, method="tta_relative_disagreement")
            return DepthTTAUncertaintyAdapter(
                config=DepthTTAConfig(policy=_default_tta_policy()),
                executor=ProductionDepthTTAExecutor(
                    adapter=perception_adapter,
                    image_loader=_local_image_loader,
                    progress_callback=tta_progress_callback,
                ),
                reader=NpyDenseArtifactReader(),
                calibration=calibration,
                ecdf_provider=provider,
            )
        raise PipelineExecutionError(
            f"no authoritative uncertainty route for {model.perception_task}:{model.model_family}"
        )

    @staticmethod
    def _validate_declared_method(model, adapter) -> None:
        declared = model.uncertainty_method
        if declared and declared != getattr(adapter, "method", None):
            raise PipelineExecutionError(
                f"uncertainty_method '{declared}' does not match authoritative route '{getattr(adapter, 'method', None)}'"
            )

    @staticmethod
    def _validate_declared_method_value(model, expected: str) -> None:
        if model.uncertainty_method and model.uncertainty_method != expected:
            raise PipelineExecutionError(
                f"uncertainty_method '{model.uncertainty_method}' does not match authoritative route '{expected}'"
            )


def _default_tta_policy():
    from fleet_miner.scoring.model_risk.contracts import TTAPolicy, TTATransform, TTATransformKind

    return TTAPolicy(
        transforms=(
            TTATransform(TTATransformKind.ORIGINAL),
            TTATransform(TTATransformKind.HORIZONTAL_FLIP),
            TTATransform(TTATransformKind.BRIGHTNESS, factor=1.1),
            TTATransform(TTATransformKind.CONTRAST, factor=1.1),
        )
    )


class ProductionScoringService:
    """Resolve U/N/R using injected canonical adapters and frozen profiles."""

    def __init__(
        self,
        *,
        uncertainty_adapters: Mapping[PerceptionTask, object] | None = None,
        uncertainty_resolver: ProductionUncertaintyResolver | None = None,
        novelty_scorer: NoveltyScorer | None = None,
        rarity_scorer: RarityScorer | None = None,
        calibration_lifecycle_service=None,
        selection_normalization_lifecycle_service=None,
    ) -> None:
        self._uncertainty = dict(uncertainty_adapters or {})
        self._resolver = uncertainty_resolver or ProductionUncertaintyResolver(overrides=self._uncertainty)
        self._novelty = novelty_scorer
        self._rarity = rarity_scorer
        self._calibration_lifecycle = calibration_lifecycle_service
        self._selection_normalization_lifecycle = selection_normalization_lifecycle_service

    @property
    def uncertainty_resolver(self) -> ProductionUncertaintyResolver:
        return self._resolver

    def __call__(
        self,
        context: PipelineContext,
        frames: Sequence[Any],
        completed: Mapping[OrchestrationStage, object],
        known_memory: object | None,
    ) -> ProductionScoringResult:
        perception = completed.get(OrchestrationStage.PERCEPTION)
        embeddings_stage = completed.get(OrchestrationStage.EMBEDDING)
        predictions = perception.get("predictions", {}) if isinstance(perception, Mapping) else {}
        embeddings = embeddings_stage.get("embeddings", {}) if isinstance(embeddings_stage, Mapping) else {}
        quality_stage = completed.get(OrchestrationStage.QUALITY)
        quality = quality_stage.get("quality", {}) if isinstance(quality_stage, Mapping) else {}
        known_entries = tuple(getattr(known_memory, "entries", ()) or ())
        current_pool = tuple(embeddings.values())
        results: list[ProductionFrameScore] = []
        eligible_ids = tuple(frame.frame_id for frame in frames)
        prediction_ids = set(predictions)
        embedding_ids = set(embeddings)
        if prediction_ids != set(eligible_ids):
            raise PipelineExecutionError("SCORING prediction ids do not match eligible frames")
        if embedding_ids != set(eligible_ids):
            raise PipelineExecutionError("SCORING embedding ids do not match eligible frames")
        perception_stage = completed.get(OrchestrationStage.PERCEPTION)
        pre_nms_provider = perception_stage.get("pre_nms_provider") if isinstance(perception_stage, Mapping) else None
        frozen_calibration = None
        def lifecycle_progress_callback(
            *, substage: str, current_frame_id: str | None = None,
            current_frame_index: int | None = None, current_frame_total: int | None = None,
            substage_completed_units: int | None = None, substage_total_units: int | None = None,
        ) -> None:
            if context.progress is not None:
                context.progress.set_substage(
                    substage,
                    current_frame_id=current_frame_id,
                    current_frame_index=current_frame_index,
                    current_frame_total=current_frame_total,
                    substage_completed_units=substage_completed_units,
                    substage_total_units=substage_total_units,
                )

        if self._calibration_lifecycle is not None:
            try:
                frozen_calibration = self._calibration_lifecycle.bind_for_run(
                    run_id=context.run_id, command=context.command, perception=context.perception,
                    progress_callback=lifecycle_progress_callback if context.progress is not None else None,
                )
            except Exception as error:
                raise PipelineExecutionError(f"CALIBRATION_BUILD_FAILED: {error}") from error
        novelty_scorer = self._novelty
        rarity_scorer = self._rarity
        if self._selection_normalization_lifecycle is not None and (novelty_scorer is None or rarity_scorer is None):
            try:
                normalizers = self._selection_normalization_lifecycle.bind_for_run(
                    command=context.command,
                    known_memory=known_memory,
                    progress_callback=lifecycle_progress_callback if context.progress is not None else None,
                )
            except Exception as error:
                raise PipelineExecutionError(f"SELECTION_NORMALIZER_BUILD_FAILED: {error}") from error
            if novelty_scorer is None and normalizers.novelty.normalizer is not None:
                profile = normalizers.novelty.normalizer
                novelty_scorer = NoveltyScorer(k=20, config_version=profile.config_version, normalizer=profile)
            if rarity_scorer is None and normalizers.rarity.normalizer is not None:
                profile = normalizers.rarity.normalizer
                rarity_scorer = RarityScorer(k=20, config_version=profile.config_version, normalizer=profile)
        scored_embeddings = tuple(embeddings[frame_id] for frame_id in eligible_ids)
        novelty_required = context.command.selection.weights.novelty > 0
        rarity_required = context.command.selection.weights.rarity > 0

        def build_bulk_scoring_progress_observer(substage: str):
            if context.progress is None:
                return None

            def publish_bulk_progress_event(event: BulkKNNProgress) -> None:
                context.progress.begin_frame_batch(
                    start_index=event.start_index,
                    end_index=event.end_index,
                    total=event.total,
                    batch_index=event.batch_index,
                    total_batches=event.total_batches,
                    substage=substage,
                    activity=substage,
                )

            return publish_bulk_progress_event

        if novelty_required:
            if novelty_scorer is None:
                raise PipelineExecutionError("required Known-Memory N normalizer is not configured")
            novelty_results_by_id = dict(zip(
                eligible_ids, novelty_scorer.score_many(
                    scored_embeddings, known_entries, progress_callback=build_bulk_scoring_progress_observer("scoring_novelty"),
                ), strict=True,
            ))
        else:
            novelty_results_by_id = {}
        if rarity_required:
            if rarity_scorer is None:
                raise PipelineExecutionError("required Current-Pool R normalizer is not configured")
            rarity_results_by_id = dict(zip(
                eligible_ids, rarity_scorer.score_many(
                    scored_embeddings, current_pool, progress_callback=build_bulk_scoring_progress_observer("scoring_rarity"),
                ), strict=True,
            ))
        else:
            rarity_results_by_id = {}
        def tta_progress_callback(frame, pass_index: int, total_passes: int) -> None:
            if context.progress is not None:
                context.progress.update_substage_progress(
                    pass_index, total_passes, current_frame_id=frame.frame_id
                )

        adapter = self._resolver.resolve(
            model=context.command.model,
            capabilities=context.perception.capabilities,
            pre_nms_provider=pre_nms_provider,
            perception_adapter=context.perception,
            frozen_calibration=(
                frozen_calibration
                if frozen_calibration is not None and frozen_calibration.artifact is not None
                else None
            ),
            tta_progress_callback=tta_progress_callback if context.progress is not None else None,
        )
        identity = (
            frozen_calibration.identity.model
            if frozen_calibration is not None and frozen_calibration.identity is not None
            else ModelRiskIdentity(
            model_id=context.command.model.model_id,
            model_version=context.command.model.model_version,
            config_hash=context.command.model.config_hash or "unconfigured-model",
            method_config_version=getattr(adapter, "config_version", "production-v1"),
            )
        )
        guide_like_by_id = (
            compute_guide_like_scores(
                predictions,
                calibrated_class_ids=_lius_calibrated_class_ids(frozen_calibration),
            )
            if isinstance(adapter, LIUSUncertaintyAdapter)
            else {}
        )
        for completed_units, frame in enumerate(frames, start=1):
            prediction = predictions.get(frame.frame_id)
            embedding = embeddings.get(frame.frame_id)
            if prediction is None:
                raise PipelineExecutionError(f"SCORING missing prediction for eligible frame '{frame.frame_id}'")
            if not isinstance(embedding, EmbeddingResult):
                raise PipelineExecutionError(f"SCORING missing embedding for eligible frame '{frame.frame_id}'")
            method = getattr(adapter, "method", None)
            substage = {
                "lius": "scoring_detection_lius",
                "tta_detection_disagreement": "scoring_detection_tta",
                "pixel_entropy_gmm_all": "scoring_segmentation_entropy",
                "tta_relative_disagreement": "scoring_depth_tta",
            }.get(method)
            if context.progress is not None and substage is not None:
                begin_frame = getattr(context.progress, "begin_frame", None)
                if callable(begin_frame):
                    begin_frame(index=completed_units, total=len(frames), frame_id=frame.frame_id, substage=substage, activity="scoring_model_risk")
                else:
                    context.progress.set_substage(substage, current_frame_id=frame.frame_id, current_frame_index=completed_units, current_frame_total=len(frames))
                if method in {"tta_detection_disagreement", "tta_relative_disagreement"}:
                    context.progress.update_substage_progress(0, 4, current_frame_id=frame.frame_id)
            risk = adapter.estimate(
                ModelRiskContext(
                    frame=frame,
                    prediction=prediction,
                    capabilities=context.perception.capabilities,
                    identity=identity,
                )
            )
            if novelty_required:
                novelty_result = novelty_results_by_id[frame.frame_id]
                novelty = novelty_result.to_score_component()
                if novelty is None:
                    raise PipelineExecutionError("required Known-Memory N normalization is unavailable")
            else:
                novelty = None
            if rarity_required:
                rarity_result = rarity_results_by_id[frame.frame_id]
                rarity = rarity_result.to_score_component()
                if rarity is None:
                    raise PipelineExecutionError("required Current-Pool R normalization is unavailable")
            else:
                # Rarity is an optional selection component.  Do not require a
                # current-pool normalizer for the U-only local LIUS profile.
                rarity = None
            if risk.status is UncertaintyStatus.OK and (
                risk.frame_score_raw is None or risk.frame_score_normalized is None
            ):
                raise _model_risk_failure(risk, frame.frame_id)
            if (
                risk.status is not UncertaintyStatus.NO_DETECTION
                and risk.frame_score_normalized is None
                and not is_lius_class_calibration_gap(risk)
            ):
                raise _model_risk_failure(risk, frame.frame_id)
            results.append(
                ProductionFrameScore(
                    frame=frame,
                    prediction=prediction,
                    embedding=embedding,
                    uncertainty=risk,
                    novelty=novelty,
                    rarity=rarity,
                    quality=quality.get(frame.frame_id),
                    guide_like=guide_like_by_id.get(frame.frame_id),
                )
            )
            if context.progress is not None:
                context.progress.advance(completed_units, current_frame_id=frame.frame_id)
        if context.progress is not None:
            context.progress.complete()
        return ProductionScoringResult(frames=tuple(results))


class ProductionSelectionService:
    """Dispatch canonical Hybrid, Uncertainty, or Random acquisition without changing U."""

    def __init__(self, engine: HybridSelectionEngine | None = None, random_engine: RandomSelectionEngine | None = None, soft_quota_context_builder: ProductionSoftQuotaContextBuilder | None = None) -> None:
        self._engine = engine or HybridSelectionEngine()
        self._uncertainty_engine = UncertaintySelectionEngine(self._engine)
        self._random_engine = random_engine or RandomSelectionEngine()
        self._soft_quota_context_builder = soft_quota_context_builder

    def __call__(self, context: PipelineContext, scoring: ProductionScoringResult) -> dict[str, object]:
        if not isinstance(scoring, ProductionScoringResult):
            raise PipelineExecutionError("SCORING did not provide ProductionScoringResult")
        candidates = tuple(
            SelectionCandidate(
                frame=item.frame,
                embedding=item.embedding,
                uncertainty=item.uncertainty,
                novelty=item.novelty,
                rarity=item.rarity,
            )
            for item in scoring.frames
        )
        rescue_ids = frozenset(
            item.frame.frame_id
            for item in scoring.frames
            if is_lius_class_calibration_gap(item.uncertainty) and item.guide_like is not None
        )
        selection = context.command.selection
        if (
            selection.strategy is not SelectionStrategy.RANDOM
            and selection.constraints.soft_quota is not None
        ):
            if self._soft_quota_context_builder is None:
                raise PipelineExecutionError("Soft Quota context builder is unavailable")
            selection = replace(
                selection,
                constraints=replace(
                    selection.constraints,
                    soft_quota_context=self._soft_quota_context_builder.build(command=context.command, scoring=scoring),
                ),
            )
        strategy = selection.strategy
        progress_callback = self._build_selection_progress_observer(context, strategy)
        if strategy is SelectionStrategy.RANDOM:
            batch = self._random_engine.select(candidates, selection, progress_callback=progress_callback)
        elif strategy is SelectionStrategy.UNCERTAINTY:
            batch = self._uncertainty_engine.select(
                candidates,
                selection,
                {item.frame.frame_id: item.guide_like for item in scoring.frames if item.guide_like is not None},
                rescue_ids,
                progress_callback=progress_callback,
            )
        elif rescue_ids:
            batch = self._select_hybrid_with_lius_rescue(candidates, context, scoring, rescue_ids, selection, progress_callback)
        else:
            batch = self._engine.select(candidates, selection, progress_callback=progress_callback)
        by_id = {item.frame.frame_id: item for item in scoring.frames}
        batch = self._record_selection_explanation(batch, by_id, rescue_ids, strategy.value)
        records: list[CanonicalAIOutput] = []
        for decision in batch.decisions:
            if not decision.selection.selected:
                continue
            item = by_id.get(decision.frame_id)
            if item is None:
                raise PipelineExecutionError(
                    f"SELECTION returned decision for unknown frame '{decision.frame_id}'"
                )
            if item.uncertainty.status is UncertaintyStatus.OK:
                uncertainty_component = ScoreComponent(
                    raw=item.uncertainty.frame_score_raw,
                    normalized=item.uncertainty.frame_score_normalized,
                    method=item.uncertainty.method,
                )
            elif item.uncertainty.status is UncertaintyStatus.NO_DETECTION or decision.frame_id in rescue_ids:
                uncertainty_component = None
            else:
                raise PipelineExecutionError(f"uncertainty status {item.uncertainty.status.value} cannot enter selection")
            scores = FrameScore(
                uncertainty=uncertainty_component,
                novelty=item.novelty,
                rarity=item.rarity,
                normalization_method="frozen-profile",
                base_priority_score=decision.base_priority_score,
            )
            provenance = ProvenanceModel(
                schema_version="2.0",
                run_id=context.run_id,
                config_version=context.command.schema_version,
                model_name=context.command.model.model_id,
                model_version=context.command.model.model_version,
                model_id=context.command.model.model_id,
                model_family=context.command.model.model_family,
                checkpoint_ref=context.command.model.checkpoint_ref,
                config_hash=context.command.model.config_hash,
                encoder_name=context.command.encoder.encoder_name,
                encoder_version=context.command.encoder.encoder_version,
                processed_at=datetime.now(UTC),
            )
            records.append(
                CanonicalAIOutput(
                    provenance=provenance,
                    frame=item.frame,
                    quality=item.quality,
                    perception_output=item.prediction,
                    predictions=list(getattr(item.prediction, "instances", ())),
                    uncertainty_result=item.uncertainty,
                    scores=scores,
                    selection=decision.selection,
                    processing=ProcessingError(
                        status=ProcessingStatus.NO_DETECTION
                        if item.uncertainty.status is UncertaintyStatus.NO_DETECTION
                        else ProcessingStatus.SUCCESS
                    ),
                )
            )
        return {"records": tuple(records), "selection": batch}

    @staticmethod
    def _build_selection_progress_observer(
        context: PipelineContext, strategy: SelectionStrategy
    ) -> SelectionProgressCallback | None:
        if context.progress is None:
            return None
        phases = (
            ("selection_random_draw", "selection_finalize")
            if strategy is SelectionStrategy.RANDOM
            else ("selection_ranking", "selection_constraints", "selection_diversity", "selection_soft_quota", "selection_finalize")
        )
        phase_step_by_name = {
            phase: step_number for step_number, phase in enumerate(phases, start=1)
        }
        active_selection_phase: str | None = None

        def publish_progress_event(event: SelectionProgressEvent) -> None:
            nonlocal active_selection_phase
            if event.phase not in phase_step_by_name:
                return
            phase_changed = event.phase != active_selection_phase
            if active_selection_phase is not None and phase_changed:
                completed_phase_count = phase_step_by_name[active_selection_phase]
                context.progress.advance(completed_phase_count, current_frame_id=None)
            active_selection_phase = event.phase
            total = event.total_units
            completed = event.completed_units
            if not phase_changed and total is not None and total > 0 and completed is not None:
                stride = max(1, math.ceil(total / 50))
                if completed not in {0, total} and completed % stride:
                    return
            context.progress.set_substage(
                event.phase,
                current_frame_id=event.current_frame_id,
                current_frame_index=completed,
                current_frame_total=total,
                substage_completed_units=event.accepted_count,
                substage_total_units=event.target_count,
            )

        return publish_progress_event

    def _select_hybrid_with_lius_rescue(self, candidates, context, scoring, rescue_ids, selection, progress_callback=None) -> HybridSelectionBatch:
        by_id = {item.frame.frame_id: item for item in scoring.frames}
        weights = selection.weights

        def canonical_score(frame_id: str) -> float:
            item = by_id[frame_id]
            uncertainty = item.uncertainty.frame_score_normalized if item.uncertainty.status is UncertaintyStatus.OK else 0.0
            novelty = item.novelty.normalized if item.novelty is not None else 0.0
            rarity = item.rarity.normalized if item.rarity is not None else 0.0
            return weights.uncertainty * uncertainty + weights.novelty * novelty + weights.rarity * rarity

        canonical = sorted(
            (candidate for candidate in candidates if candidate.frame.frame_id not in rescue_ids),
            key=lambda candidate: (-canonical_score(candidate.frame.frame_id), candidate.frame.frame_id),
        )
        rescue = sorted(
            (candidate for candidate in candidates if candidate.frame.frame_id in rescue_ids),
            key=lambda candidate: (
                -by_id[candidate.frame.frame_id].guide_like.normalized_score,
                -(weights.novelty * (by_id[candidate.frame.frame_id].novelty.normalized if by_id[candidate.frame.frame_id].novelty else 0.0) + weights.rarity * (by_id[candidate.frame.frame_id].rarity.normalized if by_id[candidate.frame.frame_id].rarity else 0.0)),
                candidate.frame.frame_id,
            ),
        )
        ranked = (*canonical[: selection.top_k], *rescue[: selection.top_k], *canonical[selection.top_k :], *rescue[selection.top_k :])
        config = replace(
            selection,
            constraints=replace(
                selection.constraints,
                candidate_multiplier=max(selection.constraints.candidate_multiplier, 2.0),
            ),
        )
        return self._engine.refine_ranked(
            ranked,
            config,
            tuple(candidate.frame.frame_id for candidate in ranked),
            allowed_lius_guide_rescue_frame_ids=rescue_ids,
            progress_callback=progress_callback,
        )

    @staticmethod
    def _record_selection_explanation(batch: HybridSelectionBatch, by_id, rescue_ids: frozenset[str], strategy: str) -> HybridSelectionBatch:
        """Persist already computed evidence without changing the selected set."""
        if strategy == "random":
            return replace(
                batch,
                decisions=tuple(
                    replace(
                        decision,
                        selection=decision.selection.model_copy(update={
                            "diversity_score": None,
                            "rare_case_used": False,
                            "rare_case_score": None,
                            "selection_route": "RANDOM_UNIFORM",
                            "fallback_reason": None,
                        }),
                    )
                    for decision in batch.decisions
                ),
            )
        return replace(
            batch,
            decisions=tuple(
                replace(
                    decision,
                    selection=decision.selection.model_copy(
                        update={
                            "diversity_score": decision.diversity_score,
                            "rare_case_used": decision.frame_id in rescue_ids or (strategy == "uncertainty" and by_id[decision.frame_id].guide_like is not None),
                            "rare_case_score": by_id[decision.frame_id].guide_like.normalized_score if decision.frame_id in rescue_ids or (strategy == "uncertainty" and by_id[decision.frame_id].guide_like is not None) else None,
                            "selection_route": "HYBRID_RARE_CASE_RESCUE" if decision.frame_id in rescue_ids and strategy == "hybrid" else "UNCERTAINTY_RARE_CASE_RESCUE" if decision.frame_id in rescue_ids else "UNCERTAINTY_MODEL_RISK_PLUS_RARE_CASE" if strategy == "uncertainty" and by_id[decision.frame_id].guide_like is not None else "UNCERTAINTY_MODEL_RISK" if strategy == "uncertainty" else "HYBRID_CANONICAL",
                            # Fixed-K provenance takes precedence in the single fallback field;
                            # GUIDE-like acquisition provenance remains in selection_route/rare_case.
                            "fallback_reason": decision.selection.fallback_reason or ("GUIDE_RESCUE_LIUS_CLASS_CALIBRATION" if decision.frame_id in rescue_ids else None),
                        }
                    ),
                ) if decision.selection.selected else decision
                for decision in batch.decisions
            ),
        )


def encoder_config_hash(*, encoder_name: str, encoder_version: str, checkpoint_hash: str) -> str:
    """Compatibility wrapper for the canonical OpenCLIP identity contract."""

    from fleet_miner.inference.embedding import openclip_encoder_config_hash

    return openclip_encoder_config_hash(
        encoder_name=encoder_name,
        encoder_version=encoder_version,
        checkpoint_identity=checkpoint_hash,
    )


def load_frozen_normalizer(path: str, *, reference_type: str) -> FrozenPercentileNormalizer:
    """Load one immutable normalizer profile; never fit values at runtime."""

    profile_path = Path(path)
    if not profile_path.is_file():
        raise PipelineExecutionError(f"normalization profile is not available: {path}")
    try:
        payload = json.loads(profile_path.read_text(encoding="utf-8"))
        if payload.get("reference_type") != reference_type:
            raise ValueError("normalizer reference_type does not match")
        return FrozenPercentileNormalizer(**{
            key: payload[key]
            for key in (
                "calibration_id", "config_version", "reference_type", "encoder_name", "encoder_version",
                "encoder_config_hash", "q_low_value", "q_high_value", "q_low", "q_high",
            )
        })
    except Exception as exc:
        raise PipelineExecutionError(f"invalid frozen normalization profile: {path}") from exc
