"""Version-aware in-memory embedding cache for repeatable AI signals."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from fleet_miner.domain.errors import SchemaValidationError
from fleet_miner.domain.models import FrameRecord
from fleet_miner.inference.embedding import EmbeddingExtractor, EmbeddingResult


@dataclass(frozen=True, slots=True)
class EmbeddingCacheKey:
    dataset_id: str
    frame_id: str
    encoder_name: str
    encoder_version: str
    config_hash: str

    def __post_init__(self) -> None:
        for field_name in (
            "dataset_id",
            "frame_id",
            "encoder_name",
            "encoder_version",
            "config_hash",
        ):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must be a non-empty string")


class VersionedEmbeddingCache:
    """Cache that treats encoder identity, version, and config as key material."""

    def __init__(self) -> None:
        self._values: dict[EmbeddingCacheKey, EmbeddingResult] = {}

    def get(self, key: EmbeddingCacheKey) -> EmbeddingResult | None:
        return self._values.get(key)

    def put(self, key: EmbeddingCacheKey, result: EmbeddingResult) -> None:
        metadata = result.metadata
        if (result.dataset_id, result.frame_id) != (key.dataset_id, key.frame_id):
            raise SchemaValidationError("cache key does not match embedding frame identity")
        if (metadata.encoder_name, metadata.encoder_version, metadata.config_hash) != (
            key.encoder_name,
            key.encoder_version,
            key.config_hash,
        ):
            raise SchemaValidationError("cache key does not match embedding encoder metadata")
        if not result.vector:
            raise SchemaValidationError("cached embedding must be non-empty and finite")
        try:
            vector = tuple(float(value) for value in result.vector)
        except (TypeError, ValueError) as exc:
            raise SchemaValidationError("cached embedding must contain numeric values") from exc
        if not all(math.isfinite(value) for value in vector):
            raise SchemaValidationError("cached embedding must be non-empty and finite")
        if metadata.expected_dimension is not None and len(result.vector) != metadata.expected_dimension:
            raise SchemaValidationError("cached embedding dimension does not match encoder metadata")
        norm = math.sqrt(sum(value * value for value in vector))
        if not math.isclose(norm, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise SchemaValidationError("cached embedding must be L2-normalized")
        self._values[key] = result


@dataclass(frozen=True, slots=True)
class EmbeddingBatchProgress:
    processed_frames: int
    total_frames: int
    current_frame_id: str | None
    batch_index: int
    total_batches: int
    computed_frames: int
    total_compute_frames: int
    batch_start_index: int | None = None
    batch_end_index: int | None = None


class CachedEmbeddingService:
    """Compose one configured extractor with the versioned embedding cache."""

    def __init__(
        self,
        *,
        extractor: EmbeddingExtractor,
        cache: VersionedEmbeddingCache,
        batch_size: int = 16,
    ) -> None:
        if not 1 <= batch_size <= 256:
            raise ValueError("batch_size must be between 1 and 256")
        self._extractor = extractor
        self._cache = cache
        self._batch_size = batch_size

    def get_or_compute(self, frame: FrameRecord) -> EmbeddingResult:
        key = self._key(frame)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        result = self._extractor.encode(frame)
        self._cache.put(key, result)
        return result

    @property
    def backend(self):
        return self._extractor.backend

    def encode_batch(self, frames: tuple[FrameRecord, ...] | list[FrameRecord]) -> tuple[EmbeddingResult, ...]:
        """Stage-compatible cached batch boundary preserving input order."""
        return self.encode_batch_with_detailed_progress(frames, lambda _progress: None)

    def prepare(self) -> None:
        self._extractor.prepare()

    def uncached_count(self, frames: tuple[FrameRecord, ...] | list[FrameRecord]) -> int:
        return sum(self._cache.get(self._key(frame)) is None for frame in frames)

    def scan_cache(
        self,
        frames: tuple[FrameRecord, ...] | list[FrameRecord],
        on_progress: Callable[[int, int, str, int], None] | None = None,
    ) -> int:
        """Inspect cache availability per frame without loading the encoder."""

        frame_list = tuple(frames)
        cached_count = 0
        for processed, frame in enumerate(frame_list, start=1):
            if self._cache.get(self._key(frame)) is not None:
                cached_count += 1
            if on_progress is not None:
                on_progress(processed, len(frame_list), frame.frame_id, cached_count)
        return len(frame_list) - cached_count

    def encode_batch_with_detailed_progress(
        self,
        frames: tuple[FrameRecord, ...] | list[FrameRecord],
        on_progress: Callable[[EmbeddingBatchProgress], None],
        on_batch_start: Callable[[EmbeddingBatchProgress], None] | None = None,
    ) -> tuple[EmbeddingResult, ...]:
        """Encode cache misses in real batches while preserving input order."""

        frame_list = tuple(frames)
        total = len(frame_list)
        results: list[EmbeddingResult | None] = [None] * total
        missing: list[int] = []
        for index, frame in enumerate(frame_list):
            cached = self._cache.get(self._key(frame))
            if cached is None:
                missing.append(index)
            else:
                results[index] = cached
        if not missing:
            if total:
                on_progress(EmbeddingBatchProgress(total, total, frame_list[-1].frame_id, 0, 0, 0, 0))
            return tuple(result for result in results if result is not None)

        total_batches = (len(missing) + self._batch_size - 1) // self._batch_size
        computed_frames = 0
        for batch_index, start in enumerate(range(0, len(missing), self._batch_size), start=1):
            positions = missing[start:start + self._batch_size]
            if on_batch_start is not None:
                on_batch_start(EmbeddingBatchProgress(
                    processed_frames=sum(result is not None for result in results),
                    total_frames=total,
                    current_frame_id=None,
                    batch_index=batch_index,
                    total_batches=total_batches,
                    computed_frames=computed_frames,
                    total_compute_frames=len(missing),
                    batch_start_index=positions[0] + 1,
                    batch_end_index=positions[-1] + 1,
                ))
            encoded = self._extractor.encode_batch(tuple(frame_list[position] for position in positions))
            for position, result in zip(positions, encoded, strict=True):
                self._cache.put(self._key(frame_list[position]), result)
                results[position] = result
            computed_frames += len(positions)
            on_progress(EmbeddingBatchProgress(
                processed_frames=sum(result is not None for result in results),
                total_frames=total,
                current_frame_id=frame_list[positions[-1]].frame_id,
                batch_index=batch_index,
                total_batches=total_batches,
                computed_frames=computed_frames,
                total_compute_frames=len(missing),
                batch_start_index=positions[0] + 1,
                batch_end_index=positions[-1] + 1,
            ))
        return tuple(result for result in results if result is not None)

    def encode_batch_with_progress(
        self,
        frames: tuple[FrameRecord, ...] | list[FrameRecord],
        on_progress: Callable[[int, int, str], None],
    ) -> tuple[EmbeddingResult, ...]:
        """Legacy progress callback retained for existing callers."""
        return self.encode_batch_with_detailed_progress(
            frames,
            lambda progress: on_progress(
                progress.processed_frames,
                progress.total_frames,
                progress.current_frame_id or "",
            ),
        )

    def _key(self, frame: FrameRecord) -> EmbeddingCacheKey:
        metadata = self._extractor.backend.metadata
        return EmbeddingCacheKey(
            dataset_id=frame.dataset_id,
            frame_id=frame.frame_id,
            encoder_name=metadata.encoder_name,
            encoder_version=metadata.encoder_version,
            config_hash=metadata.config_hash,
        )
