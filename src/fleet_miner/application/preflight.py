"""Fail-closed production validation and read-only Create Run readiness."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from fleet_miner.application.model_factory import (
    ModelResolutionError,
    resolve_runtime_device,
    validate_model_checkpoint_layout,
)
from fleet_miner.application.model_verification import ModelVerificationError
from fleet_miner.application.ports import CreateRunCommand, SelectionWeightsCommand
from fleet_miner.application.production_profiles import (
    ProductionProfile,
    get_model_version_profile,
    validate_production_profile,
)
from fleet_miner.scoring.memory_manifest import KnownMemoryIntegrityError, KnownMemoryProvider


class ProductionRunPreflightError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{code}: {message}")


class NormalizerLoader(Protocol):
    def __call__(self, path: str, *, reference_type: str) -> object: ...


class ModelConfigCanonicalizer(Protocol):
    def canonicalize_new(self, command: CreateRunCommand) -> CreateRunCommand: ...


@dataclass(frozen=True, slots=True)
class ReadinessCheck:
    code: str
    status: str
    blocking: bool
    message: str | None = None
    remediation: str | None = None


@dataclass(frozen=True, slots=True)
class RunPreflightReadiness:
    ready: bool
    checks: tuple[ReadinessCheck, ...]
    blocking_reasons: tuple[str, ...]
    requested_weights: SelectionWeightsCommand
    effective_weights: SelectionWeightsCommand
    novelty_status: str
    novelty_reason: str | None
    model_profile: ProductionProfile | None
    canonical_command: CreateRunCommand
    dataset_frame_count: int | None


def normalize_novelty_without_reference(command: CreateRunCommand) -> CreateRunCommand:
    """Return the canonical no-reference command shared by preflight and create."""

    reference = command.reference_set_ref
    if reference is not None and reference.strip():
        return command
    weights = command.selection.weights
    if weights.novelty <= 0 or weights.quality > 0:
        return command
    remaining = weights.uncertainty + weights.rarity
    if remaining <= 0:
        raise ValueError(
            "NOVELTY_REFERENCE_REQUIRED: reference_set_ref is absent "
            "and no positive uncertainty/rarity weight remains"
        )
    return replace(
        command,
        selection=replace(
            command.selection,
            weights=replace(
                weights,
                uncertainty=weights.uncertainty / remaining,
                novelty=0.0,
                rarity=weights.rarity / remaining,
                quality=0.0,
            ),
        ),
    )


class ProductionRunPreflightValidator:
    """Validate persisted inputs without inference or model construction."""

    def __init__(
        self,
        *,
        datasets,
        settings,
        partitions=None,
        calibration_resolver=None,
        calibration_lifecycle_service=None,
        selection_normalization_lifecycle_service=None,
        model_verification_service=None,
        normalizer_loader: NormalizerLoader | None = None,
        encoder_config_hash: str | None = None,
        openclip_runtime_probe: Callable[[], object] | None = None,
    ) -> None:
        self._datasets = datasets
        self._partitions = partitions
        self._settings = settings
        self._calibration = calibration_resolver
        self._calibration_lifecycle = calibration_lifecycle_service
        self._selection_normalization_lifecycle = selection_normalization_lifecycle_service
        self._model_verification_service = model_verification_service
        self._load_normalizer = normalizer_loader
        self._encoder_config_hash = encoder_config_hash
        self._openclip_runtime_probe = openclip_runtime_probe

    def __call__(self, command: CreateRunCommand) -> None:
        frames = self.validate_dataset(command)
        profile = self.validate_model_profile(command)
        self.validate_selection(command)
        verification = self.validate_model_verification(command, profile)
        self.validate_calibration_lifecycle(command, verification)
        self.validate_encoder(command)
        known_memory = self.validate_known_reference(command, frames)
        self.validate_selection_normalizers(command, known_memory)

    def validate_dataset(self, command: CreateRunCommand):
        if self._datasets.get_dataset(command.dataset_id) is None:
            self._fail("DATASET_NOT_FOUND", f"dataset '{command.dataset_id}' is not indexed")
        if not command.partition_id:
            self._fail("DATASET_PARTITION_REQUIRED", "production runs require a persisted DatasetPartition")
        if self._partitions is None:
            self._fail("DATASET_PARTITION_UNAVAILABLE", "DatasetPartition persistence is unavailable")
        partition = self._partitions.get(command.partition_id)
        metadata = self._partitions.get_metadata(command.partition_id)
        if partition is None or metadata is None:
            self._fail("DATASET_PARTITION_NOT_FOUND", "dataset partition does not exist")
        if partition.current_dataset_id != command.dataset_id:
            self._fail("DATASET_PARTITION_SOURCE_MISMATCH", "dataset partition does not belong to run dataset")
        if partition.perception_task is not command.model.perception_task:
            self._fail("DATASET_PARTITION_TASK_MISMATCH", "dataset partition task does not match run task")
        if not metadata["production_eligible"]:
            self._fail("DATASET_PARTITION_NOT_PRODUCTION_ELIGIBLE", "dataset partition is evaluation or simulation only")
        current_records = {frame.frame_id: frame for frame in self._datasets.list_frame_records(command.dataset_id)}
        frames = [current_records[frame_id] for frame_id in partition.unlabeled_frame_ids if frame_id in current_records]
        if len(frames) != len(partition.unlabeled_frame_ids):
            self._fail("DATASET_PARTITION_FRAME_MISSING", "dataset partition references unavailable U frames")
        label_dataset_id = partition.labeled_source_dataset_id or command.dataset_id
        labeled_records = {frame.frame_id: frame for frame in self._datasets.list_frame_records(label_dataset_id)}
        if any(frame_id not in labeled_records for frame_id in partition.labeled_frame_ids):
            self._fail("DATASET_PARTITION_FRAME_MISSING", "dataset partition references unavailable L frames")
        if any(
            command.model.perception_task not in (labeled_records[frame_id].ground_truth_refs or {})
            for frame_id in partition.labeled_frame_ids
        ):
            self._fail("DATASET_PARTITION_GROUND_TRUTH_INVALID", "labeled partition frames lack canonical ground truth")
        if any(
            labeled_records[frame_id].task_capabilities is not None
            and command.model.perception_task not in labeled_records[frame_id].task_capabilities
            for frame_id in partition.labeled_frame_ids
        ):
            self._fail("DATASET_PARTITION_TASK_MISMATCH", "labeled partition frames do not support run task")
        if not frames:
            self._fail("DATASET_EMPTY", f"dataset '{command.dataset_id}' contains no frames")
        if len(frames) < 2:
            self._fail("CURRENT_POOL_TOO_SMALL", "Current Fleet Pool requires at least two indexed frames")
        if command.selection.top_k > len(frames):
            self._fail("TOP_K_EXCEEDS_DATASET", "selection.top_k exceeds mining pool U size")
        if getattr(command.privacy.mode, "value", command.privacy.mode) != "PUBLIC_DATA":
            self._fail(
                "REAL_DATA_PRIVACY_NOT_IMPLEMENTED",
                "REAL_DATA anonymization is not available in the current build",
            )
        incompatible = [
            frame.frame_id
            for frame in frames
            if frame.task_capabilities is not None
            and command.model.perception_task not in frame.task_capabilities
        ]
        if incompatible:
            self._fail("DATASET_TASK_INCOMPATIBLE", f"frames do not support task: {incompatible[:3]}")
        return frames

    def lookup_model_profile(self, command: CreateRunCommand) -> ProductionProfile:
        try:
            return get_model_version_profile(
                command.model.perception_task,
                command.model.model_family,
                command.model.model_version,
            )
        except ValueError as error:
            self._fail("UNSUPPORTED_MODEL_PROFILE", str(error))

    def validate_model_profile(self, command: CreateRunCommand) -> ProductionProfile:
        try:
            return validate_production_profile(
                task=command.model.perception_task,
                model_family=command.model.model_family,
                model_version=command.model.model_version,
                model_id=command.model.model_id,
                declared_uncertainty_method=command.model.uncertainty_method,
            )
        except ValueError as error:
            self._fail("UNSUPPORTED_MODEL_PROFILE", str(error))

    def validate_selection(self, command: CreateRunCommand) -> None:
        if command.model.model_family == "YOLO" and command.model.batch_size != 1:
            self._fail("UNSUPPORTED_BATCH_SIZE", "YOLO batch sizes above 1 failed required true pre-NMS parity")
        if command.model.batch_size not in {1, 2, 4, 8}:
            self._fail("UNSUPPORTED_BATCH_SIZE", "Production inference supports batch_size values 1, 2, 4, or 8")
        try:
            from fleet_miner.domain.enums import SelectionStrategy
            from fleet_miner.selection.hybrid import validate_hybrid_selection_static_config
            from fleet_miner.selection.random import validate_random_selection_config
            from fleet_miner.selection.uncertainty import validate_uncertainty_selection_config

            if command.selection.strategy is SelectionStrategy.HYBRID:
                validate_hybrid_selection_static_config(command.selection)
            elif command.selection.strategy is SelectionStrategy.UNCERTAINTY:
                validate_uncertainty_selection_config(command.selection)
            elif command.selection.strategy is SelectionStrategy.RANDOM:
                validate_random_selection_config(command.selection)
            else:
                raise ValueError("production supports only HYBRID, UNCERTAINTY and RANDOM selection")
        except Exception as error:
            self._fail("INVALID_SELECTION_CONFIG", str(error))

    def validate_checkpoint_and_device(self, command: CreateRunCommand, profile: ProductionProfile) -> None:
        try:
            validate_model_checkpoint_layout(command.model, profile=profile)
            resolve_runtime_device(command.model.device)
        except ModelResolutionError as error:
            code = "DEVICE_UNAVAILABLE" if "device" in str(error).lower() else "MODEL_CHECKPOINT_UNAVAILABLE"
            self._fail(code, str(error))

    def validate_model_verification(self, command: CreateRunCommand, profile: ProductionProfile) -> object | None:
        if self._model_verification_service is None:
            self.validate_checkpoint_and_device(command, profile)
            return None
        try:
            return self._model_verification_service.require_verified_model_config(command.model)
        except ModelVerificationError as error:
            self._fail(error.code, str(error))

    def validate_encoder(self, command: CreateRunCommand) -> None:
        if command.encoder.encoder_name != "OpenCLIP-ViT-B-32":
            self._fail("ENCODER_UNSUPPORTED", "production selection requires OpenCLIP-ViT-B-32")
        if command.encoder.encoder_version != "v1" or command.encoder.dimension != 512:
            self._fail("ENCODER_IDENTITY_MISMATCH", "production OpenCLIP identity must be v1 with dimension 512")
        if not command.encoder.normalized:
            self._fail("ENCODER_NOT_NORMALIZED", "production OpenCLIP embeddings must be L2 normalized")
        checkpoint = getattr(self._settings, "embedding_checkpoint_ref", "")
        if not checkpoint or not Path(checkpoint).expanduser().is_file():
            self._fail("OPENCLIP_CHECKPOINT_UNAVAILABLE", "EMBEDDING_CHECKPOINT_REF must name a local file")
        if self._openclip_runtime_probe is not None:
            try:
                self._openclip_runtime_probe()
            except Exception as error:
                from fleet_miner.inference.embedding import OpenCLIPRuntimeUnavailableError

                if isinstance(error, OpenCLIPRuntimeUnavailableError):
                    self._fail(
                        "OPENCLIP_RUNTIME_UNAVAILABLE",
                        f"{error}. Install Fleet Miner runtime dependencies from requirements.txt and restart the backend.",
                    )
                raise

    def validate_known_reference(self, command: CreateRunCommand, frames):
        if command.selection.weights.novelty <= 0:
            return None
        if not command.reference_set_ref:
            self._fail("KNOWN_MEMORY_REQUIRED", "reference_set_ref is required when effective novelty weight is positive")
        try:
            manifest = KnownMemoryProvider().resolve(
                command.reference_set_ref,
                expected_hash=command.reference_set_hash,
            )
        except (KnownMemoryIntegrityError, OSError, ValueError) as error:
            self._fail("KNOWN_MEMORY_INVALID", str(error))
        if not manifest.entries:
            self._fail("KNOWN_MEMORY_EMPTY", "Known Memory manifest has no entries")
        overlap = sorted({frame.frame_id for frame in frames}.intersection(item.frame_id for item in manifest.entries))
        if overlap:
            self._fail("KNOWN_MEMORY_OVERLAP", f"Known Memory overlaps runtime dataset ({len(overlap)} frames)")
        if (
            manifest.encoder_name != command.encoder.encoder_name
            or manifest.encoder_version != command.encoder.encoder_version
            or manifest.embedding_dimension != command.encoder.dimension
            or (
                self._encoder_config_hash is not None
                and manifest.encoder_config_hash != self._encoder_config_hash
            )
            or manifest.normalization != "l2"
        ):
            self._fail("KNOWN_MEMORY_ENCODER_MISMATCH", "Known Memory encoder identity is incompatible")
        return manifest

    def validate_normalizers(self, command: CreateRunCommand) -> None:
        """Legacy explicit-profile validation seam; production uses L lifecycle."""
        if self._load_normalizer is None:
            return
        requirements: list[tuple[str, str]] = []
        if command.selection.weights.novelty > 0:
            requirements.append(("novelty.json", "known_memory"))
        if command.selection.weights.rarity > 0:
            requirements.append(("rarity.json", "current_pool"))
        for name, reference_type in requirements:
            try:
                profile = self._load_normalizer(str(Path(self._settings.calibration_dir) / name), reference_type=reference_type)
                if (
                    getattr(profile, "encoder_name", None) != command.encoder.encoder_name
                    or getattr(profile, "encoder_version", None) != command.encoder.encoder_version
                    or (
                        self._encoder_config_hash is not None
                        and getattr(profile, "encoder_config_hash", None) != self._encoder_config_hash
                    )
                ):
                    expected = str(getattr(profile, "encoder_config_hash", ""))[:8]
                    current = str(self._encoder_config_hash or "")[:8]
                    self._fail(
                        "NORMALIZER_ENCODER_MISMATCH",
                        f"{reference_type} normalizer was created for a different OpenCLIP encoder "
                        f"(expected config {expected}…, current config {current}…). "
                        "Use the checkpoint that produced this calibration or install a compatible calibration profile.",
                    )
            except Exception as error:
                if isinstance(error, ProductionRunPreflightError):
                    raise
                self._fail("NORMALIZER_UNAVAILABLE", f"{reference_type} normalizer is unavailable: {error}")

    def validate_selection_normalizers(self, command: CreateRunCommand, known_memory=None) -> None:
        if self._selection_normalization_lifecycle is None:
            return
        inspection = self._selection_normalization_lifecycle.inspect(command, known_memory=known_memory)
        for resolution in (inspection.novelty, inspection.rarity):
            if resolution.status == "blocked":
                message = resolution.blocker_reason or "selection normalizer is blocked"
                code = message.split(":", 1)[0]
                self._fail(code, message)

    def validate_calibration(self, command: CreateRunCommand, profile: ProductionProfile) -> None:
        expected_method = profile.uncertainty_method
        if self._calibration is None or profile.calibration_required is not True:
            return
        try:
            calibration, provider = self._calibration.resolve(model=command.model, method=expected_method)
        except Exception as error:
            self._fail("U_CALIBRATION_UNAVAILABLE", str(error))
        if calibration is None:
            if expected_method == "lius":
                self._fail("LIUS_CALIBRATION_REQUIRED", "No compatible LIUS calibration artifact exists.")
            if expected_method == "pixel_entropy_gmm_all":
                self._fail("SEGMENTATION_CALIBRATION_REQUIRED", "No compatible SegFormer GMM-All calibration artifact exists.")
            self._fail("U_CALIBRATION_UNAVAILABLE", f"no frozen calibration for {expected_method}")
        expected_kind = {"lius": "lius", "pixel_entropy_gmm_all": "segmentation_gmm", "tta_relative_disagreement": "depth_ecdf"}.get(expected_method)
        artifact = getattr(provider, "artifact", None)
        if expected_kind is not None and getattr(artifact, "kind", None) != expected_kind:
            self._fail("CALIBRATION_KIND_MISMATCH", f"expected {expected_kind}, got {getattr(artifact, 'kind', None)}")

    def validate_calibration_lifecycle(self, command: CreateRunCommand, verification) -> object | None:
        if self._calibration_lifecycle is None or verification is None:
            return None
        resolution = self._calibration_lifecycle.inspect(command, verification)
        if resolution.status == "blocked":
            self._fail("CALIBRATION_BLOCKED", resolution.blocker_reason or "calibration lifecycle is blocked")
        return resolution

    @staticmethod
    def _fail(code: str, message: str) -> None:
        raise ProductionRunPreflightError(code, message)


class RunPreflightService:
    """Read-only readiness aggregation over production validation stages."""

    def __init__(
        self,
        validator: ProductionRunPreflightValidator,
        *,
        model_config_identity_resolver: ModelConfigCanonicalizer | None = None,
    ) -> None:
        self._validator = validator
        self._model_config_identity_resolver = model_config_identity_resolver

    def preflight(self, command: CreateRunCommand) -> RunPreflightReadiness:
        checks: list[ReadinessCheck] = []
        requested_weights = command.selection.weights
        canonical = command
        try:
            canonical = normalize_novelty_without_reference(command)
        except ValueError as error:
            checks.append(ReadinessCheck("INVALID_SELECTION_CONFIG", "blocked", True, str(error)))

        frames = None
        try:
            frames = self._validator.validate_dataset(canonical)
            checks.append(ReadinessCheck("DATASET", "ready", True))
        except ProductionRunPreflightError as error:
            checks.append(ReadinessCheck(error.code, "blocked", True, str(error)))

        profile = None
        model_ready = False
        try:
            profile = self._validator.lookup_model_profile(canonical)
        except ProductionRunPreflightError as error:
            checks.append(ReadinessCheck(error.code, "blocked", True, str(error)))
        else:
            if not profile.available:
                checks.append(ReadinessCheck("UNSUPPORTED_MODEL_VERSION", "blocked", True, f"{profile.label} is not supported"))
            else:
                try:
                    self._validator.validate_model_profile(canonical)
                    if self._model_config_identity_resolver is not None:
                        canonical = self._model_config_identity_resolver.canonicalize_new(canonical)
                    model_ready = True
                    checks.append(ReadinessCheck("MODEL_VERSION", "ready", True))
                except ProductionRunPreflightError as error:
                    code = "MODEL_ID_MISMATCH" if "model_id" in str(error) else error.code
                    checks.append(ReadinessCheck(code, "blocked", True, str(error)))

        try:
            self._validator.validate_selection(canonical)
            checks.append(ReadinessCheck("SELECTION", "ready", True))
        except ProductionRunPreflightError as error:
            checks.append(ReadinessCheck(error.code, "blocked", True, str(error)))

        checkpoint_ready = False
        verification = None
        if profile is not None and profile.available and model_ready:
            try:
                verification = self._validator.validate_model_verification(canonical, profile)
                checkpoint_ready = True
                checks.extend(
                    (
                        ReadinessCheck("CHECKPOINT", "ready", True),
                        ReadinessCheck("DEVICE", "ready", True),
                        ReadinessCheck("CAPABILITIES", "ready", True),
                        ReadinessCheck("MODEL_RISK_ROUTE", "ready", True),
                    )
                )
            except ProductionRunPreflightError as error:
                checks.append(ReadinessCheck(error.code, "blocked", True, str(error)))

        try:
            self._validator.validate_encoder(canonical)
            checks.append(ReadinessCheck("ENCODER", "ready", True))
        except ProductionRunPreflightError as error:
            checks.append(ReadinessCheck(error.code, "blocked", True, str(error)))

        no_reference = not (command.reference_set_ref and command.reference_set_ref.strip())
        known_memory = None
        if no_reference:
            checks.append(ReadinessCheck("KNOWN_REFERENCE", "disabled", False, "Novelty is disabled without Known / Labeled Reference."))
            novelty_status, novelty_reason = "disabled", "KNOWN_REFERENCE_ABSENT"
        elif frames is None:
            novelty_status, novelty_reason = "unavailable", "DATASET_NOT_READY"
        else:
            try:
                known_memory = self._validator.validate_known_reference(canonical, frames)
                checks.append(ReadinessCheck("KNOWN_REFERENCE", "ready", True))
                novelty_status, novelty_reason = "enabled", None
            except ProductionRunPreflightError as error:
                checks.append(ReadinessCheck(error.code, "blocked", True, str(error)))
                novelty_status, novelty_reason = "unavailable", error.code

        selection_normalization = self._validator._selection_normalization_lifecycle
        if selection_normalization is not None:
            inspection = selection_normalization.inspect(canonical, known_memory=known_memory)
            for code, resolution in (
                ("NOVELTY_NORMALIZATION", inspection.novelty),
                ("RARITY_NORMALIZATION", inspection.rarity),
            ):
                checks.append(
                    ReadinessCheck(
                        code,
                        resolution.status,
                        resolution.status == "blocked",
                        resolution.blocker_reason,
                    )
                )

        if profile is not None and profile.available and checkpoint_ready:
            try:
                resolution = self._validator.validate_calibration_lifecycle(canonical, verification)
                # A required calibration with no artifact is buildable by Start.  Keep
                # this public readiness state aligned with the API schema instead of
                # leaking the retired ``required_later`` internal wording.
                status = "pending_build" if resolution is None and profile.calibration_required else (
                    "not_required" if resolution is None else resolution.status
                )
                checks.append(ReadinessCheck("CALIBRATION", status, status == "blocked", None))
            except ProductionRunPreflightError as error:
                checks.append(ReadinessCheck(error.code, "blocked", True, str(error)))

        blockers = tuple(check.code for check in checks if check.blocking and check.status != "ready")
        return RunPreflightReadiness(
            ready=not blockers,
            checks=tuple(checks),
            blocking_reasons=blockers,
            requested_weights=requested_weights,
            effective_weights=canonical.selection.weights,
            novelty_status=novelty_status,
            novelty_reason=novelty_reason,
            model_profile=profile,
            canonical_command=canonical,
            dataset_frame_count=None if frames is None else len(frames),
        )


def build_production_run_preflight_validator(
    *, datasets, settings, partitions=None, calibration_resolver=None, calibration_lifecycle_service=None, selection_normalization_lifecycle_service=None, model_verification_service=None, normalizer_loader=None, encoder_config_hash=None, openclip_runtime_probe=None
):
    """Build the same lightweight validator used by API and CLI paths."""
    if calibration_resolver is None:
        from fleet_miner.application.production_services import ProductionCalibrationResolver
        from fleet_miner.scoring.model_risk.calibration import LocalCalibrationRepository

        calibration_resolver = ProductionCalibrationResolver(
            LocalCalibrationRepository(Path(settings.calibration_dir) / "model-risk")
        )
    if normalizer_loader is None:
        from fleet_miner.application.production_services import load_frozen_normalizer

        normalizer_loader = load_frozen_normalizer
    if openclip_runtime_probe is None:
        from fleet_miner.inference.embedding import load_openclip_runtime

        openclip_runtime_probe = load_openclip_runtime
    if model_verification_service is None:
        from fleet_miner.application.model_verification import ModelVerificationService

        model_verification_service = ModelVerificationService(default_device=getattr(settings, "device", "auto"))
    if calibration_lifecycle_service is None and partitions is not None:
        from fleet_miner.application.calibration_lifecycle import ProductionCalibrationLifecycleService
        from fleet_miner.scoring.model_risk.calibration import LocalCalibrationRepository

        calibration_lifecycle_service = ProductionCalibrationLifecycleService(
            datasets=datasets,
            partitions=partitions,
            runs=None,
            repository=LocalCalibrationRepository(Path(settings.calibration_dir) / "model-risk"),
        )
    if encoder_config_hash is None and getattr(settings, "embedding_checkpoint_ref", ""):
        try:
            from fleet_miner.inference.embedding import (
                openclip_checkpoint_identity,
                openclip_encoder_config_hash,
            )

            encoder_config_hash = openclip_encoder_config_hash(
                encoder_name="OpenCLIP-ViT-B-32",
                encoder_version="v1",
                checkpoint_identity=openclip_checkpoint_identity(settings.embedding_checkpoint_ref),
            )
        except Exception as error:
            raise ProductionRunPreflightError(
                "ENCODER_IDENTITY_UNAVAILABLE",
                f"unable to resolve the configured OpenCLIP checkpoint identity: {error}",
            ) from error
    if selection_normalization_lifecycle_service is None and partitions is not None:
        from fleet_miner.application.selection_normalization_lifecycle import SelectionNormalizationLifecycleService

        selection_normalization_lifecycle_service = SelectionNormalizationLifecycleService(
            datasets=datasets,
            partitions=partitions,
            repository=Path(settings.calibration_dir) / "selection-normalizers",
            encoder_config_hash=encoder_config_hash,
        )
    return ProductionRunPreflightValidator(
        datasets=datasets,
        settings=settings,
        partitions=partitions,
        calibration_resolver=calibration_resolver,
        calibration_lifecycle_service=calibration_lifecycle_service,
        selection_normalization_lifecycle_service=selection_normalization_lifecycle_service,
        model_verification_service=model_verification_service,
        normalizer_loader=normalizer_loader,
        encoder_config_hash=encoder_config_hash,
        openclip_runtime_probe=openclip_runtime_probe,
    )
