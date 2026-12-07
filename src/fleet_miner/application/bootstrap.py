"""Transport-agnostic production composition root.

This module constructs concrete storage and data-ingestion dependencies for a
transport such as FastAPI or a CLI. It deliberately does not choose or load a
perception model: the run-scoped provider resolves a registered adapter only when a worker
executes a queued run.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fleet_miner.application.artifact_service import PipelineArtifactService
from fleet_miner.application.batch import BatchService
from fleet_miner.application.batch_export import BatchExportService
from fleet_miner.application.calibration_bootstrap import AnnotationBootstrapService
from fleet_miner.application.calibration_build import LIUSCalibrationBuildService
from fleet_miner.application.calibration_lifecycle import ProductionCalibrationLifecycleService
from fleet_miner.application.dataset_management import DatasetManagementService
from fleet_miner.application.dispatcher import LocalRunDispatcher
from fleet_miner.application.known_reference import KnownReferenceService
from fleet_miner.application.labeling import LabelingService
from fleet_miner.application.labeling_connectors import CvatConnector, LabelStudioConnector
from fleet_miner.application.model_factory import (
    ProductionModelFactoryRegistry,
    checkpoint_identity,
    resolve_runtime_device,
    validate_model_checkpoint_layout,
)
from fleet_miner.application.model_verification import ModelVerificationService
from fleet_miner.application.orchestrator import (
    CanonicalPersistenceStage,
    PipelineOrchestrator,
    RunCheckpoint,
    RunCheckpointRepository,
)
from fleet_miner.application.perception_provider import ProductionPerceptionProvider
from fleet_miner.application.ports import (
    DatasetIndexCommand,
    DatasetIndexResult,
    DatasetManifestSnapshot,
    ValidationIssueSnapshot,
)
from fleet_miner.application.preflight import (
    RunPreflightService,
    build_production_run_preflight_validator,
)
from fleet_miner.application.production_services import (
    ProductionCalibrationResolver,
    ProductionModelConfigIdentityResolver,
    ProductionScoringService,
    ProductionSelectionService,
    ProductionUncertaintyResolver,
)
from fleet_miner.application.production_stages import ProductionPipelineStages
from fleet_miner.application.review import ReviewService
from fleet_miner.application.review_artifacts import ReviewArtifactResolver
from fleet_miner.application.roots import project_root
from fleet_miner.application.run_service import RepositoryRunMetadataPersistence, RunService
from fleet_miner.application.selection_normalization_lifecycle import SelectionNormalizationLifecycleService
from fleet_miner.application.selection_comparison import SelectionComparisonService
from fleet_miner.application.shell import ShellReadService
from fleet_miner.config import Settings, get_settings
from fleet_miner.data.manifest import load_yaml, resolve_root_uri, validate_profile
from fleet_miner.data.registry import DatasetAdapterRegistry
from fleet_miner.domain.errors import ConfigurationError
from fleet_miner.inference.cache import CachedEmbeddingService, VersionedEmbeddingCache
from fleet_miner.inference.perception import PerceptionAdapterRegistry
from fleet_miner.inference.quality import QualityChecker
from fleet_miner.scoring.memory_manifest import KnownMemoryProvider
from fleet_miner.scoring.model_risk.calibration import CalibrationService, LocalCalibrationRepository
from fleet_miner.scoring.model_risk.pre_nms import PreNMSArtifactStore
from fleet_miner.storage.artifacts import PipelineArtifactWriter
from fleet_miner.storage.checkpoints import SQLiteRunCheckpointRepository
from fleet_miner.storage.database import connect_database, initialize_database
from fleet_miner.storage.repositories import (
    AIOutputRepository,
    BatchRepository,
    DatasetPartitionRepository,
    DatasetRepository,
    ExportRepository,
    ReviewRepository,
    RunRepository,
)

_REPOSITORY_ROOT = project_root()
_BUILT_IN_PROFILES = {
    "NUSCENES": _REPOSITORY_ROOT / "configs" / "datasets" / "nuscenes_mini.yaml",
    "BDD100K": _REPOSITORY_ROOT / "configs" / "datasets" / "bdd100k.yaml",
    "WAYMO_OPEN": _REPOSITORY_ROOT / "configs" / "datasets" / "waymo_open.yaml",
    "KITTI_DEPTH": _REPOSITORY_ROOT / "configs" / "datasets" / "kitti_depth.yaml",
}
_DEVELOPER_SOURCE_TYPES = {
    "FOLDER": "folder",
    "MANIFEST_CSV": "csv",
    "MANIFEST_JSON": "json",
    "MANIFEST_JSONL": "jsonl",
}


class InMemoryRunCheckpointRepository(RunCheckpointRepository):
    """Process-local durable-boundary store for the application process.

    The application keeps checkpoint storage separate from canonical run/config/frame
    records, which continue to use the existing SQLite repositories.
    """

    def __init__(self) -> None:
        self._checkpoints: dict[str, RunCheckpoint] = {}

    def get(self, run_id: str) -> RunCheckpoint:
        try:
            return self._checkpoints[run_id]
        except KeyError as error:
            raise KeyError(f"run '{run_id}' does not exist") from error

    def save(self, checkpoint: RunCheckpoint) -> None:
        self._checkpoints[checkpoint.run_id] = checkpoint


class DatasetIndexService:
    """Application adapter from ``DatasetIndexCommand`` to the production dataset indexer."""

    def __init__(
        self,
        datasets: DatasetRepository,
        *,
        registry: DatasetAdapterRegistry | None = None,
        workspace_root: Path | None = None,
    ) -> None:
        self._datasets = datasets
        self._registry = registry or DatasetAdapterRegistry()
        self._workspace_root = (workspace_root or _REPOSITORY_ROOT).resolve()

    def index_dataset(self, command: DatasetIndexCommand, actor_id: str) -> DatasetIndexResult:
        del actor_id
        from fleet_miner.data.identity import FRAME_ID_RULE

        if command.id_generation_rule != FRAME_ID_RULE:
            raise ValueError(f"id_generation_rule must be {FRAME_ID_RULE}")
        root = resolve_root_uri(command.root_uri)
        profile = self._profile_for(command)
        indexed = self._registry.index(
            profile,
            root,
            skip_invalid=command.skip_invalid_items,
            workspace_root=self._workspace_root,
        )
        self._datasets.persist_index_result(
            indexed,
            name=command.name,
            source_uri=command.root_uri,
            dataset_type=command.source_type,
            schema_version=command.schema_version,
            metadata={
                "manifest_uri": command.manifest_uri,
                "metadata_mapping": dict(command.metadata_mapping),
            },
        )
        limitations = self._compatibility_limitations(indexed.frames)
        return DatasetIndexResult(
            dataset=DatasetManifestSnapshot(
                dataset_id=indexed.dataset_id,
                root_uri=command.root_uri,
                source_type=command.source_type,
                camera=command.camera,
                schema_version=command.schema_version,
                name=command.name,
                manifest_uri=command.manifest_uri,
            ),
            total_items=indexed.total_seen,
            valid_items=indexed.valid_count,
            invalid_items=indexed.skipped_count,
            duplicate_ids=sum(issue.code == "DUPLICATE_SOURCE_IDENTITY" for issue in indexed.issues),
            issues=tuple(
                ValidationIssueSnapshot(
                    field=issue.field or "dataset",
                    message=issue.message,
                    file=issue.source_ref,
                    item_id=issue.native_id,
                )
                for issue in indexed.issues
            ),
            preview_frame_ids=tuple(frame.frame_id for frame in indexed.frames[:10]),
            compatibility="FULL" if not limitations else "CORE",
            compatibility_limitations=limitations,
            field_availability={
                "image_uri": len(indexed.frames),
                "frame_id": len(indexed.frames),
                "scene": sum(frame.scene is not None for frame in indexed.frames),
                "timestamp": sum(frame.timestamp is not None for frame in indexed.frames),
                "camera_channel": sum(
                    frame.camera_channel is not None for frame in indexed.frames
                ),
            },
        )

    def _profile_for(self, command: DatasetIndexCommand) -> dict[str, Any]:
        profile_path = _BUILT_IN_PROFILES.get(command.source_type)
        if profile_path is not None:
            profile = load_yaml(profile_path)
            profile["root_uri"] = command.root_uri
            validate_profile(profile)
            return profile

        format_name = _DEVELOPER_SOURCE_TYPES.get(command.source_type)
        if format_name is None:
            raise ValueError(f"unsupported dataset source type '{command.source_type}'")
        if format_name == "folder":
            # FolderAdapter derives image URI and stable native identity from
            # each discovered file; manifest-column mapping is not applicable.
            mapping: dict[str, str | None] = {}
            profile: dict[str, Any] = {
                "profile_version": "1.0",
                "profile_id": f"application-{command.name}",
                "display_name": command.name,
                "built_in": False,
                "developer_mode": True,
                "source_type": "folder",
                "dataset_id": self._dataset_id(command),
                "root_uri": command.root_uri,
                "camera_channels": [command.camera] if command.camera else [],
                "source_options": {"mapping": mapping},
                "capabilities": {},
                "task_capabilities": None,
            }
        else:
            if not command.manifest_uri:
                raise ValueError("manifest_uri is required for manifest dataset sources")
            mapping = self._mapping(command.metadata_mapping)
            profile = {
                "profile_version": "1.0",
                "profile_id": f"application-{command.name}",
                "display_name": command.name,
                "built_in": False,
                "developer_mode": True,
                "source_type": "custom_manifest",
                "dataset_id": self._dataset_id(command),
                "root_uri": command.root_uri,
                "camera_channels": [command.camera] if command.camera else [],
                "source_options": {
                    "input_format": format_name,
                    "manifest_uri": command.manifest_uri,
                    "mapping": mapping,
                    "timestamp_unit": "us",
                    "metadata_columns": [],
                },
                "capabilities": {},
                "task_capabilities": None,
            }
        validate_profile(profile)
        return profile

    @staticmethod
    def _dataset_id(command: DatasetIndexCommand) -> str:
        profile_id = command.metadata_mapping.get("profile_id")
        if isinstance(profile_id, str) and profile_id.startswith("developer-"):
            return profile_id.removeprefix("developer-")
        return "-".join(part for part in command.name.lower().replace("_", " ").split() if part)

    @staticmethod
    def _mapping(value: Mapping[str, str]) -> dict[str, str | None]:
        keys = ("image_uri", "native_id", "scene", "timestamp", "camera_channel", "annotation_uri", "ground_truth_refs", "task_capabilities")
        mapping = {key: value.get(key) or None for key in keys}
        if not mapping["image_uri"]:
            raise ValueError("image_uri mapping is required")
        return mapping

    @staticmethod
    def _compatibility_limitations(frames: tuple[object, ...]) -> tuple[str, ...]:
        missing_scene = any(getattr(frame, "scene", None) is None for frame in frames)
        missing_timestamp = any(getattr(frame, "timestamp", None) is None for frame in frames)
        limitations: list[str] = []
        if missing_scene:
            limitations.append("scene-aware coverage is limited or unavailable for this indexed dataset")
        if missing_timestamp:
            limitations.append("temporal filtering is limited or unavailable for this indexed dataset")
        return tuple(limitations)


@dataclass(frozen=True, slots=True)
class ApplicationServices:
    """Concrete services exposed by the production composition root."""

    run_service: RunService
    preflight_service: RunPreflightService
    model_verification_service: ModelVerificationService
    ingestion_service: DatasetIndexService
    review_service: ReviewService
    selection_comparison_service: SelectionComparisonService
    batch_service: BatchService
    export_service: BatchExportService
    labeling_service: LabelingService
    shell_service: ShellReadService
    dispatcher: LocalRunDispatcher
    annotation_bootstrap_service: AnnotationBootstrapService
    calibration_build_service: LIUSCalibrationBuildService
    known_reference_service: KnownReferenceService
    dataset_management_service: DatasetManagementService


def _database_path(database_url: str) -> str:
    prefix = "sqlite:///"
    if not database_url.startswith(prefix):
        raise ConfigurationError("DATABASE_URL must use a local sqlite:/// database URL")
    path = database_url.removeprefix(prefix)
    if not path or path.startswith("?") or "?" in path or "#" in path:
        raise ConfigurationError("DATABASE_URL must include a local SQLite file path without query or fragment")
    if path == ":memory:":
        raise ConfigurationError("DATABASE_URL must reference a local SQLite file, not an in-memory database")
    return path


def build_application_services(
    settings: Settings | None = None,
    *,
    stage_overrides: Mapping[str, object] | None = None,
) -> ApplicationServices:
    """Construct local production services without model/network initialization."""

    configured = settings or get_settings()
    runtime_default_device = resolve_runtime_device(configured.device)
    database_path = _database_path(configured.database_url)
    initialize_database(database_path)
    connection = connect_database(database_path)
    datasets = DatasetRepository(connection)
    partitions = DatasetPartitionRepository(connection)
    runs = RunRepository(connection)
    checkpoints = SQLiteRunCheckpointRepository(database_path)
    overrides = stage_overrides or {}
    pre_nms_store = overrides.get("pre_nms_store") or PreNMSArtifactStore(
        Path(configured.artifact_dir) / "intermediate-model" / "pre-nms"
    )
    calibration_root = Path(configured.calibration_dir)
    calibration_repository = overrides.get("calibration_repository") or LocalCalibrationRepository(
        Path(configured.calibration_dir) / "model-risk"
    )
    calibration_resolver = overrides.get("calibration_resolver") or ProductionCalibrationResolver(
        calibration_repository
    )
    calibration_lifecycle = overrides.get("calibration_lifecycle_service") or ProductionCalibrationLifecycleService(
        datasets=datasets,
        partitions=partitions,
        runs=runs,
        repository=calibration_repository,
    )
    uncertainty_resolver = overrides.get("uncertainty_resolver") or ProductionUncertaintyResolver(
        overrides=overrides.get("uncertainty_adapters"),
        calibration_resolver=calibration_resolver,
    )
    from fleet_miner.application.soft_quota_context import ProductionSoftQuotaContextBuilder
    selection_service = overrides.get("selection_service") or ProductionSelectionService(
        overrides.get("selection_engine"),
        soft_quota_context_builder=ProductionSoftQuotaContextBuilder(datasets=datasets, partitions=partitions),
    )
    embedding_extractor = overrides.get("embedding_extractor")
    if embedding_extractor is None and configured.embedding_checkpoint_ref:
        from fleet_miner.inference.embedding import EmbeddingExtractor, resolve_production_image_encoder

        encoder = resolve_production_image_encoder(
            encoder_name="OpenCLIP-ViT-B-32",
            pretrained_tag="local-checkpoint",
            encoder_version="v1",
            device=runtime_default_device,
            checkpoint_ref=configured.embedding_checkpoint_ref,
        )
        embedding_extractor = EmbeddingExtractor(encoder)
    if overrides.get("embedding_service") is not None:
        embedding_extractor = overrides["embedding_service"]
    elif embedding_extractor is not None:
        embedding_extractor = CachedEmbeddingService(
            extractor=embedding_extractor,
            cache=overrides.get("embedding_cache") or VersionedEmbeddingCache(),
            batch_size=configured.embedding_batch_size,
        )
    selection_normalization_lifecycle = overrides.get("selection_normalization_lifecycle_service") or SelectionNormalizationLifecycleService(
        datasets=datasets,
        partitions=partitions,
        repository=calibration_root / "selection-normalizers",
        embedding_extractor=embedding_extractor,
        encoder_config_hash=(
            embedding_extractor.backend.metadata.config_hash
            if embedding_extractor is not None and hasattr(embedding_extractor, "backend")
            else None
        ),
    )
    scoring_service = overrides.get("scoring_service") or ProductionScoringService(
        uncertainty_adapters=overrides.get("uncertainty_adapters"),
        uncertainty_resolver=uncertainty_resolver,
        novelty_scorer=overrides.get("novelty_scorer"),
        rarity_scorer=overrides.get("rarity_scorer"),
        calibration_lifecycle_service=calibration_lifecycle,
        selection_normalization_lifecycle_service=selection_normalization_lifecycle,
    )
    artifact_service = PipelineArtifactService(
        AIOutputRepository(connection),
        overrides.get("artifact_writer")
        or PipelineArtifactWriter(Path(configured.artifact_dir) / "pipeline"),
    )
    stages = ProductionPipelineStages(
        datasets=datasets,
        partitions=partitions,
        quality_checker=QualityChecker(),
        embedding_extractor=embedding_extractor,
        persistence=overrides.get("persistence")
        or CanonicalPersistenceStage(AIOutputRepository(connection), artifact_service, partitions),
        pre_nms_store=pre_nms_store,
        scoring_fn=overrides.get("scoring_fn") or scoring_service,
        selection_fn=overrides.get("selection_fn") or selection_service,
        known_memory_provider=KnownMemoryProvider(),
    )
    perception_provider = overrides.get("perception_provider") or ProductionPerceptionProvider(
        factory_registry=ProductionModelFactoryRegistry(
            artifact_root=Path(configured.artifact_dir) / "intermediate-model",
            default_device=runtime_default_device,
        )
    )
    orchestrator = PipelineOrchestrator(
        checkpoints,
        PerceptionAdapterRegistry(),
        stages,
        stage_observer=overrides.get("stage_observer"),
        perception_provider=perception_provider,
    )
    run_service: RunService
    dispatcher = LocalRunDispatcher(
        lambda run_id, from_stage: run_service.execute_run(run_id, from_stage=from_stage)
    )
    encoder_identity_resolver = None
    model_checkpoint_identity_resolver = None
    if configured.embedding_checkpoint_ref:
        runtime_metadata = embedding_extractor.backend.metadata
        def _lock_encoder_identity(command):
            if command.encoder.encoder_name != runtime_metadata.encoder_name:
                raise ValueError("run encoder_name does not match production encoder")
            if command.encoder.encoder_version != runtime_metadata.encoder_version:
                raise ValueError("run encoder_version does not match production encoder")
            if command.encoder.dimension != runtime_metadata.expected_dimension:
                raise ValueError("run encoder dimension does not match production encoder")
            if not command.encoder.normalized:
                raise ValueError("production encoder must use L2 normalization")
            from fleet_miner.inference.embedding import openclip_checkpoint_identity

            digest = openclip_checkpoint_identity(configured.embedding_checkpoint_ref)
            return {
                "encoder_name": runtime_metadata.encoder_name,
                "encoder_version": runtime_metadata.encoder_version,
                "checkpoint_ref": str(Path(configured.embedding_checkpoint_ref).expanduser().resolve()),
                "checkpoint_hash": digest,
                "config_hash": runtime_metadata.config_hash,
            }

        encoder_identity_resolver = _lock_encoder_identity
    def _lock_model_identity(command):
        path = validate_model_checkpoint_layout(command.model)
        return {
            "model_id": command.model.model_id,
            "model_family": command.model.model_family,
            "checkpoint_ref": command.model.checkpoint_ref or "",
            "resolved_path": str(path),
            "checkpoint_hash": checkpoint_identity(str(path)),
        }

    model_checkpoint_identity_resolver = _lock_model_identity
    model_config_identity_resolver = ProductionModelConfigIdentityResolver(calibration_resolver)
    model_verification_service = overrides.get("model_verification_service") or ModelVerificationService(
        default_device=runtime_default_device
    )
    preflight_validator = build_production_run_preflight_validator(
        datasets=datasets,
        settings=configured,
        partitions=partitions,
        calibration_resolver=calibration_resolver,
        calibration_lifecycle_service=calibration_lifecycle,
        selection_normalization_lifecycle_service=selection_normalization_lifecycle,
        model_verification_service=model_verification_service,
        encoder_config_hash=(
            embedding_extractor.backend.metadata.config_hash
            if embedding_extractor is not None and hasattr(embedding_extractor, "backend")
            else None
        ),
    )
    preflight_service = RunPreflightService(
        preflight_validator,
        model_config_identity_resolver=model_config_identity_resolver,
    )
    run_service = RunService(
        checkpoints,
        orchestrator,
        metadata_persistence=RepositoryRunMetadataPersistence(runs),
        dispatcher=dispatcher,
        encoder_identity_resolver=encoder_identity_resolver,
        model_checkpoint_identity_resolver=model_checkpoint_identity_resolver,
        model_config_identity_resolver=model_config_identity_resolver,
        preflight_validator=preflight_validator,
        model_verification_service=model_verification_service,
        calibration_lifecycle_service=calibration_lifecycle,
    )
    run_service.reconcile_orphaned_runs()
    review_service = ReviewService(
        runs=runs,
        outputs=AIOutputRepository(connection),
        datasets=datasets,
        reviews=ReviewRepository(connection),
        artifacts=ReviewArtifactResolver(
            artifact_root=Path(configured.artifact_dir),
            data_root=Path(configured.data_dir),
        ),
    )
    selection_comparison_service = SelectionComparisonService(
        checkpoints=checkpoints,
        selection_service=selection_service,
    )
    batch_repository = BatchRepository(connection)
    export_repository = ExportRepository(connection)
    batch_service = BatchService(
        runs=runs,
        outputs=AIOutputRepository(connection),
        reviews=ReviewRepository(connection),
        batches=batch_repository,
    )
    export_service = BatchExportService(
        outputs=AIOutputRepository(connection),
        batches=batch_repository,
        exports=export_repository,
        export_root=Path(configured.artifact_dir) / "exports",
        datasets=DatasetRepository(connection),
        artifacts=ReviewArtifactResolver(artifact_root=Path(configured.artifact_dir), data_root=Path(configured.data_dir)),
    )
    connectors = {}
    if configured.cvat_url and configured.cvat_token:
        connectors["CVAT"] = CvatConnector(configured.cvat_url, configured.cvat_token, verify_tls=configured.cvat_verify_tls, timeout=configured.labeling_timeout_seconds, auth_scheme="token")
    if configured.label_studio_url and configured.label_studio_token:
        connectors["LABEL_STUDIO"] = LabelStudioConnector(configured.label_studio_url, configured.label_studio_token, verify_tls=configured.label_studio_verify_tls, timeout=configured.labeling_timeout_seconds)
    labeling_service = LabelingService(
        batches=batch_repository,
        exports=export_repository,
        outputs=AIOutputRepository(connection),
        datasets=datasets,
        batch_service=batch_service,
        artifacts=ReviewArtifactResolver(artifact_root=Path(configured.artifact_dir), data_root=Path(configured.data_dir)),
        connectors=connectors,
    )
    shell_service = ShellReadService(datasets=datasets, runs=runs)
    return ApplicationServices(
        run_service=run_service,
        preflight_service=preflight_service,
        model_verification_service=model_verification_service,
        ingestion_service=DatasetIndexService(datasets),
        review_service=review_service,
        selection_comparison_service=selection_comparison_service,
        batch_service=batch_service,
        export_service=export_service,
        labeling_service=labeling_service,
        shell_service=shell_service,
        dispatcher=dispatcher,
        annotation_bootstrap_service=AnnotationBootstrapService(datasets, partitions),
        calibration_build_service=LIUSCalibrationBuildService(
            datasets=datasets,
            perception_provider=perception_provider,
            calibration_service=CalibrationService(
                LocalCalibrationRepository(Path(configured.calibration_dir) / "model-risk")
            ),
        ),
        known_reference_service=KnownReferenceService(
            datasets=datasets, embedding_service=embedding_extractor, artifact_root=Path(configured.artifact_dir)
        ),
        dataset_management_service=DatasetManagementService(datasets),
    )
