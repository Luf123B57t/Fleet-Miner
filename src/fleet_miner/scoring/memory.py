"""Deterministic kNN novelty and rarity scoring over canonical embeddings."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from fleet_miner.domain.enums import MemoryScoreStatus
from fleet_miner.domain.errors import FleetMinerError
from fleet_miner.domain.models import MemoryScoreResult
from fleet_miner.inference.embedding import EmbeddingResult
from fleet_miner.scoring.normalization import FrozenPercentileNormalizer

_NORMALIZATION_TOLERANCE = 1e-6
_BULK_QUERY_CHUNK_SIZE = 256


class MemoryScoringError(FleetMinerError):
    """Base error for novelty and rarity input violations."""


class MemoryScoreInputError(MemoryScoringError):
    """Raised when embeddings do not belong to one compatible vector space."""


@dataclass(frozen=True, slots=True)
class KNNDistanceResult:
    raw_distance: float
    effective_k: int


@dataclass(frozen=True, slots=True)
class BulkKNNProgress:
    start_index: int
    end_index: int
    total: int
    batch_index: int
    total_batches: int


def mean_knn_cosine_distance(
    *,
    query: EmbeddingResult,
    references: Sequence[EmbeddingResult],
    k: int,
    exclude_frame_id: str | None,
) -> KNNDistanceResult | None:
    """Return mean nearest-neighbor cosine distance in one embedding space."""

    _validate_k(k)
    _validate_embedding(query, "query")
    seen_ids: set[str] = set()
    eligible: list[EmbeddingResult] = []
    for reference in references:
        if not isinstance(reference, EmbeddingResult):
            raise MemoryScoreInputError("references must use EmbeddingResult")
        if reference.frame_id in seen_ids:
            raise MemoryScoreInputError(f"duplicate reference frame_id '{reference.frame_id}'")
        seen_ids.add(reference.frame_id)
        if exclude_frame_id is not None and reference.frame_id == exclude_frame_id:
            continue
        _validate_compatible(query, reference)
        eligible.append(reference)
    if not eligible:
        return None
    effective_k = min(k, len(eligible))
    distances = sorted(
        (
            _cosine_distance(query.vector, reference.vector),
            reference.frame_id,
        )
        for reference in eligible
    )
    return KNNDistanceResult(
        raw_distance=math.fsum(distance for distance, _ in distances[:effective_k]) / effective_k,
        effective_k=effective_k,
    )


def bulk_mean_knn_cosine_distance(
    *,
    queries: Sequence[EmbeddingResult],
    references: Sequence[EmbeddingResult],
    k: int,
    exclude_self: bool,
    progress_callback: Callable[[BulkKNNProgress], None] | None = None,
) -> tuple[KNNDistanceResult | None, ...]:
    """Score compatible embeddings in bounded query chunks using exact cosine kNN."""

    import numpy as np

    _validate_k(k)
    query_items = tuple(queries)
    reference_items = tuple(references)
    _validate_unique_embeddings(query_items, "queries")
    _validate_unique_embeddings(reference_items, "references")
    if not query_items:
        return ()
    if not reference_items:
        return tuple(None for _ in query_items)

    reference_ids = tuple(item.frame_id for item in reference_items)
    reference_index = {frame_id: index for index, frame_id in enumerate(reference_ids)}
    for reference in reference_items:
        _validate_compatible_metadata(query_items[0], reference)
    for query in query_items:
        _validate_compatible_metadata(query, reference_items[0])
    query_matrix = np.asarray([item.vector for item in query_items], dtype=np.float64)
    reference_matrix = np.asarray([item.vector for item in reference_items], dtype=np.float64)
    results: list[KNNDistanceResult | None] = []
    total_batches = math.ceil(len(query_items) / _BULK_QUERY_CHUNK_SIZE)
    for start in range(0, len(query_items), _BULK_QUERY_CHUNK_SIZE):
        chunk = query_items[start:start + _BULK_QUERY_CHUNK_SIZE]
        distances = 1.0 - np.clip(query_matrix[start:start + len(chunk)] @ reference_matrix.T, -1.0, 1.0)
        for row_index, query in enumerate(chunk):
            excluded = 1 if exclude_self and query.frame_id in reference_ids else 0
            available = len(reference_items) - excluded
            if not available:
                results.append(None)
                continue
            row = distances[row_index]
            if excluded:
                row = row.copy()
                row[reference_index[query.frame_id]] = np.inf
            effective_k = min(k, available)
            nearest = np.partition(row, effective_k - 1)[:effective_k]
            results.append(KNNDistanceResult(
                raw_distance=math.fsum(sorted(float(value) for value in nearest)) / effective_k,
                effective_k=effective_k,
            ))
        if progress_callback is not None:
            progress_callback(BulkKNNProgress(
                start_index=start + 1,
                end_index=start + len(chunk),
                total=len(query_items),
                batch_index=start // _BULK_QUERY_CHUNK_SIZE + 1,
                total_batches=total_batches,
            ))
    return tuple(results)


class NoveltyScorer:
    method = "known_memory_knn_cosine_distance"

    def __init__(
        self,
        *,
        k: int = 20,
        config_version: str,
        normalizer: FrozenPercentileNormalizer | None,
    ) -> None:
        _validate_k(k)
        _validate_text(config_version, "config_version")
        if normalizer is not None and normalizer.reference_type != "known_memory":
            raise MemoryScoreInputError("novelty requires a known_memory calibration")
        self._k = k
        self._config_version = config_version
        self._normalizer = normalizer

    def score(
        self,
        query: EmbeddingResult,
        known_memory: Sequence[EmbeddingResult],
    ) -> MemoryScoreResult:
        for item in known_memory:
            if not isinstance(item, EmbeddingResult):
                raise MemoryScoreInputError("known_memory must use EmbeddingResult")
            if item.frame_id == query.frame_id:
                raise MemoryScoreInputError("known_memory must not contain the query frame_id")
        result = mean_knn_cosine_distance(
            query=query,
            references=known_memory,
            k=self._k,
            exclude_frame_id=None,
        )
        return self._result(query, result, "known_memory", "empty_known_memory")

    def score_many(
        self,
        queries: Sequence[EmbeddingResult],
        known_memory: Sequence[EmbeddingResult],
        *,
        progress_callback: Callable[[BulkKNNProgress], None] | None = None,
    ) -> tuple[MemoryScoreResult, ...]:
        for query in queries:
            for item in known_memory:
                if not isinstance(item, EmbeddingResult):
                    raise MemoryScoreInputError("known_memory must use EmbeddingResult")
                if item.frame_id == query.frame_id:
                    raise MemoryScoreInputError("known_memory must not contain the query frame_id")
        results = bulk_mean_knn_cosine_distance(
            queries=queries,
            references=known_memory,
            k=self._k,
            exclude_self=False,
            progress_callback=progress_callback,
        )
        return tuple(
            self._result(query, result, "known_memory", "empty_known_memory")
            for query, result in zip(queries, results, strict=True)
        )

    def _result(
        self,
        query: EmbeddingResult,
        result: KNNDistanceResult | None,
        reference_type: str,
        unavailable_code: str,
    ) -> MemoryScoreResult:
        components: dict[str, str | int | float | bool | None] = {
            "distance": "cosine",
            "requested_k": self._k,
            "reference_type": reference_type,
        }
        if result is None:
            components["diagnostic_code"] = unavailable_code
            return MemoryScoreResult(
                status=MemoryScoreStatus.UNAVAILABLE,
                method=self.method,
                config_version=self._config_version,
                components=components,
            )
        components["effective_k"] = result.effective_k
        normalizer = self._normalizer
        if normalizer is None:
            components["diagnostic_code"] = "calibration_unavailable"
            return MemoryScoreResult(
                status=MemoryScoreStatus.UNCALIBRATED,
                raw_score=result.raw_distance,
                method=self.method,
                config_version=self._config_version,
                components=components,
            )
        _validate_normalizer(query, normalizer, reference_type)
        normalized = normalizer.normalize(result.raw_distance)
        components["normalization_id"] = normalizer.calibration_id
        components["normalization_version"] = normalizer.config_version
        return MemoryScoreResult(
            status=MemoryScoreStatus.OK,
            raw_score=normalized.raw,
            normalized_score=normalized.normalized,
            method=self.method,
            config_version=self._config_version,
            components=components,
        )


class RarityScorer(NoveltyScorer):
    method = "current_pool_knn_cosine_distance"

    def __init__(
        self,
        *,
        k: int = 20,
        config_version: str,
        normalizer: FrozenPercentileNormalizer | None,
    ) -> None:
        _validate_k(k)
        _validate_text(config_version, "config_version")
        if normalizer is not None and normalizer.reference_type != "current_pool":
            raise MemoryScoreInputError("rarity requires a current_pool calibration")
        self._k = k
        self._config_version = config_version
        self._normalizer = normalizer

    def score(
        self,
        query: EmbeddingResult,
        current_pool: Sequence[EmbeddingResult],
    ) -> MemoryScoreResult:
        result = mean_knn_cosine_distance(
            query=query,
            references=current_pool,
            k=self._k,
            exclude_frame_id=query.frame_id,
        )
        return self._result(query, result, "current_pool", "insufficient_pool_neighbors")

    def score_many(
        self,
        queries: Sequence[EmbeddingResult],
        current_pool: Sequence[EmbeddingResult],
        *,
        progress_callback: Callable[[BulkKNNProgress], None] | None = None,
    ) -> tuple[MemoryScoreResult, ...]:
        results = bulk_mean_knn_cosine_distance(
            queries=queries,
            references=current_pool,
            k=self._k,
            exclude_self=True,
            progress_callback=progress_callback,
        )
        return tuple(
            self._result(query, result, "current_pool", "insufficient_pool_neighbors")
            for query, result in zip(queries, results, strict=True)
        )


def _validate_compatible(query: EmbeddingResult, reference: EmbeddingResult) -> None:
    _validate_embedding(reference, f"reference '{reference.frame_id}'")
    _validate_compatible_metadata(query, reference)


def _validate_compatible_metadata(query: EmbeddingResult, reference: EmbeddingResult) -> None:
    query_metadata = query.metadata
    reference_metadata = reference.metadata
    if len(query.vector) != len(reference.vector):
        raise MemoryScoreInputError("embedding dimensions must match")
    if query_metadata.encoder_name != reference_metadata.encoder_name:
        raise MemoryScoreInputError("embedding encoder_name must match")
    if query_metadata.encoder_version != reference_metadata.encoder_version:
        raise MemoryScoreInputError("embedding encoder_version must match")
    if query_metadata.config_hash != reference_metadata.config_hash:
        raise MemoryScoreInputError("embedding encoder config_hash must match")


def _validate_unique_embeddings(values: Sequence[EmbeddingResult], field_name: str) -> None:
    seen_ids: set[str] = set()
    singular = "query" if field_name == "queries" else "reference"
    for value in values:
        if not isinstance(value, EmbeddingResult):
            raise MemoryScoreInputError(f"{field_name} must use EmbeddingResult")
        if value.frame_id in seen_ids:
            raise MemoryScoreInputError(f"duplicate {singular} frame_id '{value.frame_id}'")
        seen_ids.add(value.frame_id)
        _validate_embedding(value, singular)


def _validate_normalizer(
    query: EmbeddingResult,
    normalizer: FrozenPercentileNormalizer,
    reference_type: str,
) -> None:
    if normalizer.reference_type != reference_type:
        raise MemoryScoreInputError("normalizer reference type does not match scorer")
    metadata = query.metadata
    if (
        normalizer.encoder_name != metadata.encoder_name
        or normalizer.encoder_version != metadata.encoder_version
        or normalizer.encoder_config_hash != metadata.config_hash
    ):
        raise MemoryScoreInputError("normalizer encoder identity does not match query")


def _validate_embedding(value: EmbeddingResult, field_name: str) -> None:
    if not isinstance(value, EmbeddingResult):
        raise MemoryScoreInputError(f"{field_name} must use EmbeddingResult")
    if not value.vector:
        raise MemoryScoreInputError(f"{field_name} vector must not be empty")
    if not all(math.isfinite(component) for component in value.vector):
        raise MemoryScoreInputError(f"{field_name} vector must be finite")
    norm = math.sqrt(math.fsum(component * component for component in value.vector))
    if not math.isclose(norm, 1.0, rel_tol=_NORMALIZATION_TOLERANCE, abs_tol=_NORMALIZATION_TOLERANCE):
        raise MemoryScoreInputError(f"{field_name} vector must be L2-normalized")


def _validate_k(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise MemoryScoreInputError("k must be a positive integer")


def _validate_text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise MemoryScoreInputError(f"{name} must be a non-empty string")


def _cosine_distance(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    dot = math.fsum(a * b for a, b in zip(left, right, strict=True))
    return 1.0 - max(-1.0, min(1.0, dot))
