"""L-calibrated frozen normalizers for the task-agnostic N/R signals."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from fleet_miner.domain.models import FrameRecord
from fleet_miner.inference.embedding import EmbeddingResult
from fleet_miner.scoring.memory import NoveltyScorer, RarityScorer
from fleet_miner.scoring.memory_manifest import KnownMemoryManifest
from fleet_miner.scoring.normalization import FrozenPercentileNormalizer

SELECTION_NORMALIZER_SCHEMA = "fleet-miner/selection-normalizer/1"
SELECTION_NORMALIZER_CONFIG = "clip-knn-k20-frozen-percentile-lcal-v2"
_K = 20
_Q_LOW = 0.01
_Q_HIGH = 0.99
_Signal = Literal["novelty", "rarity"]


class SelectionNormalizationLifecycleError(ValueError):
    """A deterministic N/R frozen-normalization lifecycle failure."""


@dataclass(frozen=True, slots=True)
class SelectionNormalizerIdentity:
    signal: _Signal
    artifact_id: str
    encoder_name: str
    encoder_version: str
    encoder_config_hash: str
    partition_id: str
    partition_hash: str
    known_memory_hash: str | None = None


@dataclass(frozen=True, slots=True)
class SelectionNormalizerResolution:
    signal: _Signal
    status: Literal["not_required", "ready", "pending_build", "blocked"]
    identity: SelectionNormalizerIdentity | None = None
    normalizer: FrozenPercentileNormalizer | None = None
    blocker_reason: str | None = None


@dataclass(frozen=True, slots=True)
class SelectionNormalizationInspection:
    novelty: SelectionNormalizerResolution
    rarity: SelectionNormalizerResolution


class SelectionNormalizationLifecycleService:
    """Inspect or bind immutable percentile normalizers fitted only from L."""

    def __init__(self, *, datasets, partitions, repository: Path, embedding_extractor=None, encoder_config_hash: str | None = None) -> None:
        self._datasets = datasets
        self._partitions = partitions
        self._repository = Path(repository)
        self._embedding_extractor = embedding_extractor
        self._encoder_config_hash = encoder_config_hash

    def inspect(self, command, *, known_memory: KnownMemoryManifest | None = None) -> SelectionNormalizationInspection:
        return SelectionNormalizationInspection(
            novelty=self._inspect_signal("novelty", command, known_memory),
            rarity=self._inspect_signal("rarity", command, known_memory),
        )

    def bind_for_run(self, *, command, known_memory: KnownMemoryManifest | None = None, progress_callback=None) -> SelectionNormalizationInspection:
        inspected = self.inspect(command, known_memory=known_memory)
        resolutions: dict[_Signal, SelectionNormalizerResolution] = {}
        for signal, resolution in (("novelty", inspected.novelty), ("rarity", inspected.rarity)):
            if resolution.status in {"not_required", "ready"}:
                resolutions[signal] = resolution
                continue
            if resolution.status == "blocked" or resolution.identity is None:
                raise SelectionNormalizationLifecycleError(resolution.blocker_reason or f"{signal} normalizer is blocked")
            if progress_callback is not None:
                progress_callback(substage=f"scoring_prepare_{signal}_scale")
            normalizer = self._build_and_save(signal, command, resolution.identity, known_memory)
            resolutions[signal] = SelectionNormalizerResolution(signal, "ready", resolution.identity, normalizer)
        return SelectionNormalizationInspection(resolutions["novelty"], resolutions["rarity"])

    def _inspect_signal(self, signal: _Signal, command, known_memory: KnownMemoryManifest | None) -> SelectionNormalizerResolution:
        if getattr(command.selection.weights, signal) <= 0:
            return SelectionNormalizerResolution(signal, "not_required")
        if signal == "novelty" and known_memory is None:
            return SelectionNormalizerResolution(signal, "blocked", blocker_reason="KNOWN_MEMORY_REQUIRED")
        try:
            partition, frames = self._labeled_frames(command)
            if len(frames) < 2:
                code = f"{signal.upper()}_NORMALIZATION_CALIBRATION_TOO_SMALL"
                message = (
                    "Rarity cần ít nhất 2 frame trong tập L để tạo chuẩn hóa. Hãy bổ sung dữ liệu đã gán nhãn hoặc đặt trọng số Rarity về 0."
                    if signal == "rarity"
                    else "Novelty cần ít nhất 2 frame trong tập L để tạo chuẩn hóa. Hãy bổ sung dữ liệu đã gán nhãn hoặc đặt trọng số Novelty về 0."
                )
                return SelectionNormalizerResolution(signal, "blocked", blocker_reason=f"{code}: {message}")
            if signal == "novelty":
                overlap = sorted(set(partition.labeled_frame_ids).intersection(item.frame_id for item in known_memory.entries))
                if overlap:
                    return SelectionNormalizerResolution(
                        signal, "blocked", blocker_reason=f"KNOWN_MEMORY_LABELED_OVERLAP: Known Memory overlaps L ({len(overlap)} frames)"
                    )
            identity = self._identity(signal, command, partition, known_memory)
            normalizer = self._load(identity)
        except SelectionNormalizationLifecycleError as error:
            return SelectionNormalizerResolution(signal, "blocked", blocker_reason=str(error))
        return SelectionNormalizerResolution(signal, "ready", identity, normalizer) if normalizer else SelectionNormalizerResolution(signal, "pending_build", identity)

    def _identity(self, signal: _Signal, command, partition, known_memory: KnownMemoryManifest | None) -> SelectionNormalizerIdentity:
        config_hash = self._encoder_config_hash
        if not config_hash:
            raise SelectionNormalizationLifecycleError("ENCODER_IDENTITY_UNAVAILABLE")
        payload: dict[str, object] = {
            "schema_version": SELECTION_NORMALIZER_SCHEMA,
            "signal": signal,
            "config_version": SELECTION_NORMALIZER_CONFIG,
            "encoder_name": command.encoder.encoder_name,
            "encoder_version": command.encoder.encoder_version,
            "encoder_config_hash": config_hash,
            "partition_id": partition.partition_id,
            "partition_hash": partition.partition_hash,
            "k": _K,
            "q_low": _Q_LOW,
            "q_high": _Q_HIGH,
        }
        if signal == "novelty":
            if known_memory is None:
                raise SelectionNormalizationLifecycleError("KNOWN_MEMORY_REQUIRED")
            payload["known_memory_hash"] = known_memory.manifest_hash
        artifact_id = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
        return SelectionNormalizerIdentity(
            signal, artifact_id, command.encoder.encoder_name, command.encoder.encoder_version,
            config_hash, partition.partition_id, partition.partition_hash,
            None if signal == "rarity" else str(payload["known_memory_hash"]),
        )

    def _labeled_frames(self, command) -> tuple[Any, tuple[FrameRecord, ...]]:
        if not command.partition_id:
            raise SelectionNormalizationLifecycleError("DatasetPartition is required")
        partition = self._partitions.get(command.partition_id)
        if partition is None:
            raise SelectionNormalizationLifecycleError("DatasetPartition is unavailable")
        dataset_id = partition.labeled_source_dataset_id or partition.current_dataset_id
        available = {frame.frame_id: frame for frame in self._datasets.list_frame_records(dataset_id)}
        try:
            frames = tuple(available[frame_id] for frame_id in partition.labeled_frame_ids)
        except KeyError as error:
            raise SelectionNormalizationLifecycleError("DatasetPartition references an unavailable L frame") from error
        return partition, frames

    def _build_and_save(self, signal: _Signal, command, identity: SelectionNormalizerIdentity, known_memory: KnownMemoryManifest | None) -> FrozenPercentileNormalizer:
        if self._embedding_extractor is None:
            raise SelectionNormalizationLifecycleError("ENCODER_NOT_CONFIGURED: unable to build selection normalizer")
        existing = self._load(identity)
        if existing is not None:
            return existing
        _, frames = self._labeled_frames(command)
        embeddings = tuple(self._embedding_extractor.encode_batch(self._runtime_frames(frames)))
        self._validate_embeddings(embeddings, identity)
        raw_scorer = (
            NoveltyScorer(k=_K, config_version=SELECTION_NORMALIZER_CONFIG, normalizer=None)
            if signal == "novelty"
            else RarityScorer(k=_K, config_version=SELECTION_NORMALIZER_CONFIG, normalizer=None)
        )
        references = tuple(known_memory.entries) if signal == "novelty" and known_memory is not None else embeddings
        raw_scores = []
        for result in raw_scorer.score_many(embeddings, references):
            if result.raw_score is None:
                raise SelectionNormalizationLifecycleError(f"{signal.upper()}_NORMALIZATION_CALIBRATION_UNAVAILABLE")
            raw_scores.append(result.raw_score)
        low, high = (float(value) for value in np.quantile(np.asarray(raw_scores), (_Q_LOW, _Q_HIGH), method="linear"))
        if high <= low:
            raise SelectionNormalizationLifecycleError(
                "SELECTION_NORMALIZER_DEGENERATE: Các frame calibration quá giống nhau để tạo thang chuẩn hóa ổn định. Hãy bổ sung dữ liệu L đa dạng hơn hoặc tắt tín hiệu tương ứng."
            )
        normalizer = FrozenPercentileNormalizer(
            calibration_id=identity.artifact_id,
            config_version=SELECTION_NORMALIZER_CONFIG,
            reference_type="known_memory" if signal == "novelty" else "current_pool",
            encoder_name=identity.encoder_name,
            encoder_version=identity.encoder_version,
            encoder_config_hash=identity.encoder_config_hash,
            q_low_value=low,
            q_high_value=high,
            q_low=_Q_LOW,
            q_high=_Q_HIGH,
        )
        self._save(identity, normalizer, calibration_frame_count=len(embeddings), effective_k=min(_K, len(references) if signal == "novelty" else len(embeddings) - 1))
        return normalizer

    def _runtime_frames(self, frames: tuple[FrameRecord, ...]) -> tuple[FrameRecord, ...]:
        roots: dict[str, Path] = {}
        resolved = []
        for frame in frames:
            path = Path(frame.image_uri).expanduser()
            if not path.is_absolute():
                root = roots.get(frame.dataset_id)
                if root is None:
                    dataset = self._datasets.get_dataset(frame.dataset_id)
                    if dataset is None:
                        raise SelectionNormalizationLifecycleError("labeled dataset is unavailable")
                    root = Path(str(dataset["source_uri"])).expanduser().resolve()
                    roots[frame.dataset_id] = root
                path = (root / path).resolve()
                try:
                    path.relative_to(root)
                except ValueError as error:
                    raise SelectionNormalizationLifecycleError("labeled image escapes dataset root") from error
            resolved.append(frame.model_copy(update={"image_uri": str(path)}))
        return tuple(resolved)

    @staticmethod
    def _validate_embeddings(embeddings: tuple[EmbeddingResult, ...], identity: SelectionNormalizerIdentity) -> None:
        if len(embeddings) < 2:
            raise SelectionNormalizationLifecycleError("selection normalizer requires at least two L embeddings")
        for item in embeddings:
            metadata = item.metadata
            if (metadata.encoder_name, metadata.encoder_version, metadata.config_hash) != (
                identity.encoder_name, identity.encoder_version, identity.encoder_config_hash,
            ):
                raise SelectionNormalizationLifecycleError("ENCODER_IDENTITY_MISMATCH: L embedding encoder differs from production encoder")

    def _path(self, identity: SelectionNormalizerIdentity) -> Path:
        return self._repository / f"{identity.artifact_id}.json"

    def _load(self, identity: SelectionNormalizerIdentity) -> FrozenPercentileNormalizer | None:
        path = self._path(identity)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            expected = {
                "schema_version": SELECTION_NORMALIZER_SCHEMA, "artifact_id": identity.artifact_id,
                "signal": identity.signal, "config_version": SELECTION_NORMALIZER_CONFIG,
                "encoder_name": identity.encoder_name, "encoder_version": identity.encoder_version,
                "encoder_config_hash": identity.encoder_config_hash, "partition_id": identity.partition_id,
                "partition_hash": identity.partition_hash, "known_memory_hash": identity.known_memory_hash,
            }
            if any(payload.get(key) != value for key, value in expected.items()):
                raise ValueError("identity payload mismatch")
            normalizer = FrozenPercentileNormalizer(**{key: payload[key] for key in _NORMALIZER_FIELDS})
            if normalizer.calibration_id != identity.artifact_id:
                raise ValueError("normalizer calibration id mismatch")
            return normalizer
        except Exception as error:
            raise SelectionNormalizationLifecycleError("SELECTION_NORMALIZER_ARTIFACT_INVALID") from error

    def _save(self, identity: SelectionNormalizerIdentity, normalizer: FrozenPercentileNormalizer, *, calibration_frame_count: int, effective_k: int) -> None:
        self._repository.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": SELECTION_NORMALIZER_SCHEMA, "artifact_id": identity.artifact_id,
            "calibration_id": identity.artifact_id,
            "signal": identity.signal, "config_version": normalizer.config_version,
            "reference_type": normalizer.reference_type, "fit_source": "labeled_calibration_pool",
            "encoder_name": normalizer.encoder_name, "encoder_version": normalizer.encoder_version,
            "encoder_config_hash": normalizer.encoder_config_hash, "k": _K, "q_low": normalizer.q_low,
            "q_high": normalizer.q_high, "q_low_value": normalizer.q_low_value,
            "q_high_value": normalizer.q_high_value, "calibration_frame_count": calibration_frame_count,
            "effective_k": effective_k, "partition_id": identity.partition_id,
            "partition_hash": identity.partition_hash, "known_memory_hash": identity.known_memory_hash,
        }
        target = self._path(identity)
        fd, temporary = tempfile.mkstemp(prefix=f".{identity.artifact_id}.", suffix=".tmp", dir=self._repository)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(_canonical_json(payload))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


_NORMALIZER_FIELDS = (
    "calibration_id", "config_version", "reference_type", "encoder_name", "encoder_version",
    "encoder_config_hash", "q_low_value", "q_high_value", "q_low", "q_high",
)


def _canonical_json(value: object) -> str:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
