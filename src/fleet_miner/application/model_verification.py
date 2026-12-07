"""Read-only exact-profile model and capability verification."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import asdict, dataclass, is_dataclass
from enum import Enum
from pathlib import Path
from threading import Event, RLock
from typing import Any

from fleet_miner.application.model_factory import (
    ModelResolutionError,
    ProductionModelFactoryRegistry,
    checkpoint_identity,
    resolve_runtime_device,
    resolve_model_checkpoint,
    validate_model_checkpoint_semantics,
)
from fleet_miner.application.ports import ModelConfigCommand, VerifyModelCommand
from fleet_miner.application.production_profiles import (
    ProductionProfile,
    get_production_profile_by_model_id,
    validate_production_profile,
)
from fleet_miner.domain.enums import DepthType, PerceptionTask
from fleet_miner.inference.models import (
    DepthCapabilities,
    DetectionCapabilities,
    DetectionSuppressionMode,
    PerceptionCapabilities,
    SegmentationCapabilities,
)

MODEL_VERIFICATION_VERSION = "model-verify/3"
_MAX_VERIFICATION_CACHE_ENTRIES = 32


@dataclass(slots=True)
class _InFlightVerification:
    completed: Event
    result: "ModelVerificationResult | None" = None


class ModelVerificationError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class ModelVerificationResult:
    verified: bool
    model_id: str
    task: PerceptionTask | None
    architecture: str | None
    variant: str | None
    checkpoint_status: str
    checkpoint_kind: str | None
    checkpoint_layout: str | None
    requested_device: str
    resolved_device: str | None
    declared_capabilities: dict[str, object]
    verified_capabilities: dict[str, object] | None
    uncertainty_method: str | None
    calibration_required: bool | None
    verification_version: str
    verification_fingerprint: str | None
    blocker_code: str | None = None
    blocker_reason: str | None = None
    resolved_checkpoint_ref: str | None = None


def assert_exact_profile_capabilities(profile: ProductionProfile, capabilities: PerceptionCapabilities) -> None:
    """Validate the frozen route requirements; never select an alternative route."""

    if capabilities.task_type is not profile.task:
        raise ModelVerificationError("MODEL_CAPABILITY_MISMATCH", "adapter capability task does not match exact profile")
    if profile.uncertainty_method == "lius":
        valid = (
            isinstance(capabilities, DetectionCapabilities)
            and capabilities.suppression_mode is DetectionSuppressionMode.NMS_BASED
            and capabilities.pre_nms_output_available
        )
    elif profile.uncertainty_method == "tta_detection_disagreement":
        valid = (
            isinstance(capabilities, DetectionCapabilities)
            and capabilities.suppression_mode is DetectionSuppressionMode.NMS_FREE
            and capabilities.class_probabilities_available
            and capabilities.tta_compatible
        )
    elif profile.uncertainty_method == "pixel_entropy_gmm_all":
        valid = (
            isinstance(capabilities, SegmentationCapabilities)
            and (capabilities.pixel_logits_available or capabilities.probability_map_available)
        )
    elif profile.uncertainty_method == "tta_relative_disagreement":
        valid = (
            isinstance(capabilities, DepthCapabilities)
            and DepthType.RELATIVE in capabilities.depth_types
            and capabilities.valid_mask_available
            and capabilities.tta_compatible
        )
    else:
        valid = False
    if not valid:
        raise ModelVerificationError(
            "MODEL_CAPABILITY_MISMATCH",
            f"verified adapter capabilities do not satisfy {profile.model_id}'s exact risk route",
        )


class ModelVerificationService:
    """Verify local checkpoints without inference or persistent side effects."""

    def __init__(self, *, default_device: str = "auto", factory_registry: ProductionModelFactoryRegistry | None = None) -> None:
        self._default_device = resolve_runtime_device(default_device)
        self._factory = factory_registry or ProductionModelFactoryRegistry(default_device=self._default_device)
        self._cache: OrderedDict[tuple[object, ...], ModelVerificationResult] = OrderedDict()
        self._inflight: dict[tuple[object, ...], _InFlightVerification] = {}
        self._cache_lock = RLock()

    def verify(self, command: VerifyModelCommand) -> ModelVerificationResult:
        try:
            profile = get_production_profile_by_model_id(command.model_id)
        except ValueError as error:
            return self._blocked(command, None, "UNSUPPORTED_MODEL_ID", str(error))
        if command.perception_task is not None and command.perception_task is not profile.task:
            return self._blocked(command, profile, "MODEL_TASK_MISMATCH", "requested task does not match exact model profile")
        model = ModelConfigCommand(
            model_version=profile.version,
            device=command.device,
            batch_size=1,
            perception_task=profile.task,
            model_id=command.model_id,
            model_family=profile.model_family,
            checkpoint_ref=command.checkpoint_ref,
            uncertainty_method=profile.uncertainty_method,
        )
        return self.verify_model_config(model)

    def verify_model_config(self, model: ModelConfigCommand) -> ModelVerificationResult:
        try:
            profile = validate_production_profile(
                task=model.perception_task,
                model_family=model.model_family,
                model_version=model.model_version,
                model_id=model.model_id,
                declared_uncertainty_method=model.uncertainty_method,
            )
        except ValueError as error:
            return self._blocked_for_model(model, None, "UNSUPPORTED_MODEL_PROFILE", str(error))
        try:
            checkpoint = resolve_model_checkpoint(model, profile=profile)
            requested = str(model.device.value if hasattr(model.device, "value") else model.device).upper()
            device = resolve_runtime_device(requested)
            key = _verification_cache_key(model, profile, checkpoint, requested, device)
        except (ModelResolutionError, OSError) as error:
            message = str(error) or "checkpoint changed while verification evidence was prepared"
            return self._blocked_for_model(model, profile, _resolution_code(message), message)

        with self._cache_lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached
            in_flight = self._inflight.get(key)
            if in_flight is None:
                in_flight = _InFlightVerification(Event())
                self._inflight[key] = in_flight
                owner = True
            else:
                owner = False
        if not owner:
            in_flight.completed.wait()
            if in_flight.result is not None:
                return in_flight.result
            # Defensive fallback: an unexpected owner failure must not leave a
            # caller waiting forever or trusting missing evidence.
            return self.verify_model_config(model)

        result: ModelVerificationResult
        try:
            result = self._verify_uncached(model, profile, checkpoint, requested, device)
        except Exception as error:  # pragma: no cover - defensive single-flight release
            result = self._blocked_for_model(model, profile, "MODEL_RUNTIME_INSPECTION_FAILED", str(error))
        finally:
            with self._cache_lock:
                # A modification while verification was running never becomes
                # cached evidence for the signature observed at its start.
                try:
                    unchanged = _verification_cache_key(model, profile, checkpoint, requested, device) == key
                except OSError:
                    unchanged = False
                if result.verified and unchanged:
                    self._cache[key] = result
                    self._cache.move_to_end(key)
                    while len(self._cache) > _MAX_VERIFICATION_CACHE_ENTRIES:
                        self._cache.popitem(last=False)
                flight = self._inflight.pop(key)
                flight.result = result
                flight.completed.set()
        return result

    def _verify_uncached(
        self,
        model: ModelConfigCommand,
        profile: ProductionProfile,
        checkpoint,
        requested: str,
        device: str,
    ) -> ModelVerificationResult:
        try:
            checkpoint = validate_model_checkpoint_semantics(model, profile=profile)
            adapter = self._factory.resolve(model)
            capabilities = adapter.capabilities
            assert_exact_profile_capabilities(profile, capabilities)
            identity = checkpoint_identity(str(checkpoint.path))
            return ModelVerificationResult(
                verified=True,
                model_id=model.model_id,
                task=profile.task,
                architecture=profile.architecture,
                variant=profile.variant,
                checkpoint_status="verified",
                checkpoint_kind=checkpoint.kind,
                checkpoint_layout=checkpoint.layout,
                requested_device=requested,
                resolved_device=device,
                declared_capabilities=dict(profile.declared_capabilities),
                verified_capabilities=_capability_payload(capabilities),
                uncertainty_method=profile.uncertainty_method,
                calibration_required=profile.calibration_required,
                verification_version=MODEL_VERIFICATION_VERSION,
                verification_fingerprint=_verification_fingerprint(model.model_id, checkpoint, identity=identity),
                resolved_checkpoint_ref=str(checkpoint.path),
            )
        except ModelVerificationError as error:
            return self._blocked_for_model(model, profile, error.code, str(error))
        except ModelResolutionError as error:
            message = str(error)
            return self._blocked_for_model(model, profile, _resolution_code(message), message)
        except Exception as error:
            return self._blocked_for_model(model, profile, "MODEL_RUNTIME_INSPECTION_FAILED", str(error))

    def require_verified_model_config(self, model: ModelConfigCommand) -> ModelVerificationResult:
        result = self.verify_model_config(model)
        if not result.verified:
            raise ModelVerificationError(result.blocker_code or "MODEL_VERIFICATION_FAILED", result.blocker_reason or "model verification failed")
        return result

    def _blocked(self, command: VerifyModelCommand, profile: ProductionProfile | None, code: str, reason: str) -> ModelVerificationResult:
        return ModelVerificationResult(
            verified=False,
            model_id=command.model_id,
            task=None if profile is None else profile.task,
            architecture=None if profile is None else profile.architecture,
            variant=None if profile is None else profile.variant,
            checkpoint_status="blocked",
            checkpoint_kind=None if profile is None else profile.checkpoint_kind,
            checkpoint_layout=None if profile is None else profile.checkpoint_layout,
            requested_device=str(command.device).upper(),
            resolved_device=None,
            declared_capabilities={} if profile is None else dict(profile.declared_capabilities),
            verified_capabilities=None,
            uncertainty_method=None if profile is None else profile.uncertainty_method,
            calibration_required=None if profile is None else profile.calibration_required,
            verification_version=MODEL_VERIFICATION_VERSION,
            verification_fingerprint=None,
            blocker_code=code,
            blocker_reason=reason,
        )

    def _blocked_for_model(self, model: ModelConfigCommand, profile: ProductionProfile | None, code: str, reason: str) -> ModelVerificationResult:
        return self._blocked(
            VerifyModelCommand(
                model_id=model.model_id,
                checkpoint_ref=model.checkpoint_ref or "",
                device=str(model.device.value if hasattr(model.device, "value") else model.device),
                perception_task=model.perception_task,
            ),
            profile,
            code,
            reason,
        )


def _capability_payload(capabilities: PerceptionCapabilities) -> dict[str, object]:
    payload = asdict(capabilities) if is_dataclass(capabilities) else {}
    return _json_value(payload)


def _json_value(value: Any):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, set | frozenset | tuple | list):
        return [_json_value(item) for item in value]
    return value


def _resolution_code(message: str) -> str:
    lower = message.lower()
    if "unproven model identity" in lower:
        return "UNPROVEN_MODEL_IDENTITY"
    if "device" in lower:
        return "DEVICE_UNAVAILABLE"
    if "does not exist" in lower:
        return "MODEL_CHECKPOINT_UNAVAILABLE"
    if "checkpoint kind" in lower or ".pt" in lower or "model directory" in lower or "model file" in lower:
        return "MODEL_CHECKPOINT_KIND_MISMATCH"
    if "must be" in lower or "missing" in lower or "shard" in lower or "unsafe" in lower or "weight index" in lower:
        return "MODEL_CHECKPOINT_LAYOUT_INVALID"
    if "does not match" in lower or "not a detection" in lower or "prove" in lower or "architecture" in lower:
        return "MODEL_ARCHITECTURE_MISMATCH"
    return "MODEL_CHECKPOINT_INVALID"


def _verification_fingerprint(model_id: str, checkpoint, *, identity: str | None = None) -> str:
    identity = identity or checkpoint_identity(str(checkpoint.path))
    payload = "\0".join(
        (model_id, checkpoint.layout, checkpoint.recipe_id or "", MODEL_VERIFICATION_VERSION, identity)
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _verification_cache_key(
    model: ModelConfigCommand,
    profile: ProductionProfile,
    checkpoint,
    requested_device: str,
    resolved_device: str,
) -> tuple[object, ...]:
    return (
        model.model_id,
        profile.model_family,
        profile.version,
        str(checkpoint.path),
        checkpoint.layout,
        requested_device,
        resolved_device,
        MODEL_VERIFICATION_VERSION,
        _checkpoint_source_signature(checkpoint),
    )


def _checkpoint_source_signature(checkpoint) -> tuple[tuple[str, int, int], ...]:
    """Cheap, narrowly scoped source evidence for cache invalidation."""

    path = Path(checkpoint.path)
    if path.is_file():
        stat = path.stat()
        return ((str(path), stat.st_size, stat.st_mtime_ns),)
    files = [
        candidate
        for name in ("config.json", "preprocessor_config.json", "processor_config.json", "image_processor_config.json")
        if (candidate := path / name).is_file()
    ]
    for name in ("model.safetensors", "pytorch_model.bin"):
        candidate = path / name
        if candidate.is_file():
            files.append(candidate)
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index = path / name
        if not index.is_file():
            continue
        files.append(index)
        try:
            payload = json.loads(index.read_text(encoding="utf-8"))
            shards = payload.get("weight_map", {}).values()
        except (OSError, json.JSONDecodeError, AttributeError):
            shards = ()
        for shard in set(shards):
            if isinstance(shard, str):
                files.append(path / shard)
    signature = []
    for candidate in sorted(set(files)):
        stat = candidate.stat()
        signature.append((candidate.relative_to(path).as_posix(), stat.st_size, stat.st_mtime_ns))
    return tuple(signature)
