"""Generic image embedding extraction and an optional OpenCLIP reference backend."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from urllib.parse import unquote, urlparse

from PIL import Image, UnidentifiedImageError

from fleet_miner.domain.errors import FleetMinerError, OptionalDependencyMissingError
from fleet_miner.domain.models import EmbeddingRecord, FrameRecord
from fleet_miner.inference.models import ImageReadError
from fleet_miner.local_uri import LocalURIError, normalize_user_path_input

ImageLoader = Callable[[FrameRecord], Image.Image]
ZERO_NORM_TOLERANCE = 1e-12
PRODUCTION_ENCODER_NAME = "OpenCLIP-ViT-B-32"
OPENCLIP_IDENTITY_VERSION = "content-sha256-v2"


class OpenCLIPCheckpointFormat(str, Enum):
    SUPPORTED_STATE_DICT = "SUPPORTED_STATE_DICT"
    UNSUPPORTED_TORCHSCRIPT = "UNSUPPORTED_TORCHSCRIPT"
    UNSUPPORTED_OR_CORRUPT = "UNSUPPORTED_OR_CORRUPT"


class EmbeddingError(FleetMinerError):
    """Base error for image embedding failures."""


class EncoderModelLoadError(EmbeddingError):
    """Raised when a pretrained encoder cannot be initialized."""


class EmbeddingOutputError(EmbeddingError):
    """Raised when an encoder emits an invalid embedding batch."""


class UnsupportedEncoderConfigurationError(EmbeddingError):
    """Raised when production embedding configuration is missing or unsupported."""


class OpenCLIPRuntimeUnavailableError(OptionalDependencyMissingError):
    """Raised when the lazily loaded OpenCLIP Python runtime is unavailable."""

    failure_code = "OPENCLIP_RUNTIME_UNAVAILABLE"


@lru_cache(maxsize=1)
def load_openclip_runtime() -> tuple[Any, Any]:
    """Import OpenCLIP lazily without loading checkpoint weights."""

    try:
        torch = importlib.import_module("torch")
        open_clip = importlib.import_module("open_clip")
    except ImportError as exc:
        missing = exc.name or "a required dependency"
        raise OpenCLIPRuntimeUnavailableError(
            f"OpenCLIP runtime dependency is unavailable: {missing} (install open-clip-torch)"
        ) from exc
    return torch, open_clip


@dataclass(frozen=True, slots=True)
class EncoderMetadata:
    """Traceable encoder identity without imposing a universal dimension."""

    encoder_name: str
    encoder_version: str
    config_hash: str
    expected_dimension: int | None = None

    def __post_init__(self) -> None:
        for field_name in ("encoder_name", "encoder_version", "config_hash"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if self.expected_dimension is not None and self.expected_dimension <= 0:
            raise ValueError("expected_dimension must be positive when provided")


@dataclass(frozen=True, slots=True)
class EmbeddingResult:
    """Inference-local vector plus the identity needed by cache and storage."""

    dataset_id: str
    frame_id: str
    vector: tuple[float, ...]
    metadata: EncoderMetadata

    @property
    def dimension(self) -> int:
        return len(self.vector)

    def to_record(self, embedding_uri: str, *, dtype: str = "float32") -> EmbeddingRecord:
        """Create the canonical reference record after a storage URI is assigned."""
        return EmbeddingRecord(
            embedding_uri=embedding_uri,
            dimension=self.dimension,
            dtype=dtype,
            normalized=True,
            encoder_name=self.metadata.encoder_name,
            encoder_version=self.metadata.encoder_version,
        )


@runtime_checkable
class ImageEncoderBackend(Protocol):
    """Model-agnostic pretrained image encoder boundary."""

    @property
    def metadata(self) -> EncoderMetadata: ...

    def encode_batch(self, images: Sequence[Image.Image]) -> Sequence[Sequence[float]]: ...


def _config_hash(config: dict[str, object]) -> str:
    payload = json.dumps(config, allow_nan=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def openclip_checkpoint_identity(ref: str | Path) -> str:
    """Return the path-independent semantic identity of a local OpenCLIP file."""

    try:
        path = Path(normalize_user_path_input(str(ref))).expanduser()
    except LocalURIError as exc:
        raise UnsupportedEncoderConfigurationError(str(exc)) from exc
    if not path.is_file():
        raise UnsupportedEncoderConfigurationError(
            f"OpenCLIP checkpoint_ref must be an existing local file: {ref}"
        )
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def classify_openclip_checkpoint(ref: str | Path) -> OpenCLIPCheckpointFormat:
    """Classify a local archive without deserializing pickle payloads."""

    try:
        path = Path(normalize_user_path_input(str(ref))).expanduser()
    except LocalURIError:
        return OpenCLIPCheckpointFormat.UNSUPPORTED_OR_CORRUPT
    if not path.is_file() or not zipfile.is_zipfile(path):
        return OpenCLIPCheckpointFormat.UNSUPPORTED_OR_CORRUPT
    try:
        with zipfile.ZipFile(path) as archive:
            names = tuple(archive.namelist())
    except (OSError, zipfile.BadZipFile):
        return OpenCLIPCheckpointFormat.UNSUPPORTED_OR_CORRUPT
    if any(name.endswith("constants.pkl") or "/code/" in name for name in names):
        return OpenCLIPCheckpointFormat.UNSUPPORTED_TORCHSCRIPT
    if any(name.endswith("data.pkl") for name in names) and any("/data/" in name for name in names):
        return OpenCLIPCheckpointFormat.SUPPORTED_STATE_DICT
    return OpenCLIPCheckpointFormat.UNSUPPORTED_OR_CORRUPT


def openclip_encoder_config_hash(
    *,
    encoder_name: str,
    encoder_version: str,
    checkpoint_identity: str,
    pretrained_tag: str = "local-checkpoint",
) -> str:
    """Hash the versioned OpenCLIP semantic identity used by runtime artifacts."""

    return _config_hash(
        {
            "identity_version": OPENCLIP_IDENTITY_VERSION,
            "encoder_name": encoder_name,
            "encoder_version": encoder_version,
            "model_name": OpenCLIPViTB32Encoder.model_name,
            "pretrained_tag": pretrained_tag,
            "checkpoint_identity": checkpoint_identity,
        }
    )


def _local_image_loader(frame: FrameRecord) -> Image.Image:
    raw_uri = frame.image_uri
    parsed = urlparse(raw_uri)
    if parsed.scheme == "file":
        path_text = unquote(parsed.path)
        if parsed.netloc:
            path_text = f"//{parsed.netloc}{path_text}"
        elif len(path_text) >= 3 and path_text[0] == "/" and path_text[2] == ":":
            path_text = path_text[1:]
        path = Path(path_text)
    elif parsed.scheme and not (len(parsed.scheme) == 1 and raw_uri[1:3] in {":\\", ":/"}):
        raise ImageReadError(f"frame '{frame.frame_id}' image_uri must reference a local file")
    else:
        path = Path(raw_uri)
    try:
        with Image.open(path) as image:
            image.load()
            return image.convert("RGB")
    except (OSError, UnidentifiedImageError) as exc:
        raise ImageReadError(f"unable to read image for frame '{frame.frame_id}'") from exc


class EmbeddingExtractor:
    """Load canonical frames, encode them in order, and L2-normalize outputs."""

    def __init__(self, backend: ImageEncoderBackend, image_loader: ImageLoader | None = None) -> None:
        self.backend = backend
        self._image_loader = image_loader or _local_image_loader

    def encode(self, frame: FrameRecord) -> EmbeddingResult:
        return self.encode_batch((frame,))[0]

    def prepare(self) -> None:
        """Initialize a backend when it explicitly supports preparation."""

        prepare = getattr(self.backend, "prepare", None)
        if callable(prepare):
            prepare()

    def encode_batch(self, frames: Sequence[FrameRecord]) -> tuple[EmbeddingResult, ...]:
        if not frames:
            return ()
        images = tuple(self._image_loader(frame) for frame in frames)
        raw_vectors = self.backend.encode_batch(images)
        if len(raw_vectors) != len(frames):
            raise EmbeddingOutputError("encoder output count does not match input frame count")

        expected_dimension = self.backend.metadata.expected_dimension
        inferred_dimension: int | None = None
        results: list[EmbeddingResult] = []
        for frame, raw_vector in zip(frames, raw_vectors, strict=True):
            vector = self._normalize(raw_vector)
            if expected_dimension is not None and len(vector) != expected_dimension:
                raise EmbeddingOutputError(
                    f"encoder output dimension {len(vector)} does not match expected {expected_dimension}"
                )
            if inferred_dimension is None:
                inferred_dimension = len(vector)
            elif len(vector) != inferred_dimension:
                raise EmbeddingOutputError("encoder outputs have inconsistent dimensions")
            results.append(
                EmbeddingResult(
                    dataset_id=frame.dataset_id,
                    frame_id=frame.frame_id,
                    vector=vector,
                    metadata=self.backend.metadata,
                )
            )
        return tuple(results)

    @staticmethod
    def _normalize(raw_vector: Sequence[float]) -> tuple[float, ...]:
        if not raw_vector:
            raise EmbeddingOutputError("embedding vector must not be empty")
        try:
            vector = tuple(float(value) for value in raw_vector)
        except (TypeError, ValueError) as exc:
            raise EmbeddingOutputError("embedding vector must contain numeric values") from exc
        if not all(math.isfinite(value) for value in vector):
            raise EmbeddingOutputError("embedding vector contains NaN or Inf")
        norm = math.sqrt(sum(value * value for value in vector))
        if norm <= ZERO_NORM_TOLERANCE:
            raise EmbeddingOutputError("embedding vector norm is zero or near zero")
        normalized = tuple(value / norm for value in vector)
        if not all(math.isfinite(value) for value in normalized):
            raise EmbeddingOutputError("normalized embedding contains NaN or Inf")
        normalized_norm = math.sqrt(sum(value * value for value in normalized))
        if not math.isclose(normalized_norm, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise EmbeddingOutputError("embedding could not be L2-normalized")
        return normalized


class OpenCLIPViTB32Encoder:
    """Optional local OpenCLIP ViT-B/32 reference implementation."""

    model_name = "ViT-B-32"
    output_dimension = 512

    def __init__(
        self,
        *,
        pretrained_tag: str,
        encoder_version: str,
        device: str = "cpu",
        config_hash: str | None = None,
        checkpoint_ref: str | None = None,
    ) -> None:
        for field_name, value in (
            ("pretrained_tag", pretrained_tag),
            ("encoder_version", encoder_version),
            ("device", device),
        ):
            if field_name == "pretrained_tag" and checkpoint_ref is not None:
                continue
            if not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        self._pretrained_tag = pretrained_tag or "local-checkpoint"
        self._checkpoint_ref = str(Path(normalize_user_path_input(checkpoint_ref)).expanduser().resolve()) if checkpoint_ref else None
        checkpoint_identity = openclip_checkpoint_identity(self._checkpoint_ref) if self._checkpoint_ref else None
        self._device = device
        generated_hash = (
            openclip_encoder_config_hash(
                encoder_name=PRODUCTION_ENCODER_NAME,
                encoder_version=encoder_version,
                checkpoint_identity=checkpoint_identity,
                pretrained_tag=self._pretrained_tag,
            )
            if checkpoint_identity is not None
            else _config_hash(
                {
                    "identity_version": OPENCLIP_IDENTITY_VERSION,
                    "encoder_name": PRODUCTION_ENCODER_NAME,
                    "encoder_version": encoder_version,
                    "model_name": self.model_name,
                    "pretrained_tag": self._pretrained_tag,
                    "checkpoint_identity": None,
                }
            )
        )
        self._metadata = EncoderMetadata(
            encoder_name=PRODUCTION_ENCODER_NAME,
            encoder_version=encoder_version,
            config_hash=config_hash or generated_hash,
            expected_dimension=self.output_dimension,
        )
        self._model: Any | None = None
        self._preprocess: Any | None = None
        self._torch: Any | None = None

    @property
    def metadata(self) -> EncoderMetadata:
        return self._metadata

    def _load(self) -> None:
        if self._model is not None:
            return
        torch, open_clip = load_openclip_runtime()
        try:
            if self._checkpoint_ref is None:
                model, _, preprocess = open_clip.create_model_and_transforms(
                    self.model_name,
                    pretrained=self._pretrained_tag,
                    device=self._device,
                )
            else:
                checkpoint = Path(self._checkpoint_ref)
                if not checkpoint.is_file():
                    raise EncoderModelLoadError("OpenCLIP checkpoint_ref must be a local file")
                checkpoint_format = classify_openclip_checkpoint(checkpoint)
                if checkpoint_format is not OpenCLIPCheckpointFormat.SUPPORTED_STATE_DICT:
                    raise EncoderModelLoadError(
                        f"unsupported OpenCLIP local checkpoint format: {checkpoint_format.value}"
                    )
                model, _, preprocess = open_clip.create_model_and_transforms(
                    self.model_name,
                    pretrained=None,
                    device=self._device,
                )
                try:
                    state = torch.load(checkpoint, map_location=self._device, weights_only=True)
                except TypeError as exc:
                    raise EncoderModelLoadError("OpenCLIP safe checkpoint loading requires torch weights_only support") from exc
                if isinstance(state, Mapping) and isinstance(state.get("state_dict"), Mapping):
                    state = state["state_dict"]
                if not isinstance(state, Mapping):
                    raise EncoderModelLoadError("OpenCLIP checkpoint does not contain a state_dict mapping")
                state = {str(key).removeprefix("module."): value for key, value in state.items()}
                model.load_state_dict(state, strict=True)
            model.eval()
        except EncoderModelLoadError:
            raise
        except Exception as exc:
            raise EncoderModelLoadError("failed to load OpenCLIP ViT-B/32 encoder") from exc
        self._model = model
        self._preprocess = preprocess
        self._torch = torch

    def prepare(self) -> None:
        """Load the encoder once before the first inference batch."""

        self._load()

    def encode_batch(self, images: Sequence[Image.Image]) -> Sequence[Sequence[float]]:
        if not images:
            return ()
        self._load()
        try:
            batch = self._torch.stack([self._preprocess(image) for image in images]).to(self._device)
            with self._torch.no_grad():
                encoded = self._model.encode_image(batch)
            return encoded.detach().float().cpu().tolist()
        except Exception as exc:
            raise EmbeddingOutputError("OpenCLIP image encoding failed") from exc


def resolve_production_image_encoder(
    *,
    encoder_name: str,
    pretrained_tag: str,
    encoder_version: str,
    device: str = "cpu",
    config_hash: str | None = None,
    checkpoint_ref: str | None = None,
) -> OpenCLIPViTB32Encoder:
    """Resolve the mandatory production OpenCLIP ViT-B/32 encoder without loading it."""

    normalized_name = _required_configuration_text(encoder_name, "encoder_name")
    if normalized_name != PRODUCTION_ENCODER_NAME:
        raise UnsupportedEncoderConfigurationError(
            f"unsupported production encoder '{normalized_name}'; expected '{PRODUCTION_ENCODER_NAME}'"
        )
    normalized_tag = (
        _required_configuration_text(pretrained_tag, "pretrained_tag")
        if checkpoint_ref is None
        else (pretrained_tag.strip() if isinstance(pretrained_tag, str) else "") or "local-checkpoint"
    )
    normalized_version = _required_configuration_text(encoder_version, "encoder_version")
    normalized_device = _required_configuration_text(device, "device")
    normalized_checkpoint = None
    if checkpoint_ref is not None:
        normalized_checkpoint = _required_local_checkpoint(checkpoint_ref)
    return OpenCLIPViTB32Encoder(
        pretrained_tag=normalized_tag,
        encoder_version=normalized_version,
        device=normalized_device,
        config_hash=config_hash,
        checkpoint_ref=normalized_checkpoint,
    )


def _required_configuration_text(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise UnsupportedEncoderConfigurationError(
            f"production encoder configuration requires non-empty {field_name}"
        )
    return value.strip()


def _required_local_checkpoint(value: str) -> str:
    try:
        value = normalize_user_path_input(value)
    except LocalURIError as exc:
        raise UnsupportedEncoderConfigurationError(str(exc)) from exc
    if not value:
        raise UnsupportedEncoderConfigurationError("production encoder requires checkpoint_ref")
    path = Path(value).expanduser()
    if not path.is_file():
        raise UnsupportedEncoderConfigurationError(
            f"OpenCLIP checkpoint_ref must be an existing local file: {value}"
        )
    return str(path.resolve())
