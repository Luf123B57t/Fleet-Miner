"""Canonical SegFormer entropy features and frozen dense-artifact loading."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from fleet_miner.domain.models import ArtifactReference
from fleet_miner.local_uri import LocalURIError, local_path_from_uri
from fleet_miner.scoring.model_risk.contracts import DenseArray
from fleet_miner.scoring.uncertainty import ModelRiskExecutionError
from fleet_miner.storage.hashing import sha256_file

SEG_GMM_ALL_SCHEMA_V1 = "SEG_GMM_ALL_SCHEMA_V1"
SEG_GMM_ALL_FEATURE_NAMES = (
    "AVG", "PLM_10", "PLM_20", "PLM_50", "ATA_0_3", "ATA_0_5", "ATA_0_7",
    "AQA_0.60", "AQA_0.75", "AQA_0.90", "BCA", "ICA", "QFR", "MOR", "EDS", "ENT",
)


class NpyDenseArtifactReader:
    """Read immutable NumPy artifacts referenced by canonical output."""

    def __init__(self, *, verification_cache_size: int = 256) -> None:
        self._verification_cache_size = verification_cache_size
        self._verified: dict[tuple[str, str, int, int], None] = {}

    def read_numpy(self, reference: ArtifactReference):
        """Return a validated immutable native array."""
        if not isinstance(reference, ArtifactReference) or reference.format != "npy":
            raise ModelRiskExecutionError("dense artifact must be an npy ArtifactReference")
        try:
            path = local_path_from_uri(reference.uri)
        except LocalURIError as exc:
            raise ModelRiskExecutionError("dense artifact URI must be local") from exc
        path = path.expanduser()
        if not path.is_file():
            raise ModelRiskExecutionError(f"dense artifact is unavailable: {reference.uri}")
        stat = path.stat()
        cache_key = (str(path.resolve()), reference.checksum or "", stat.st_size, stat.st_mtime_ns)
        if reference.checksum and cache_key not in self._verified:
            if sha256_file(path) != reference.checksum:
                raise ModelRiskExecutionError("dense artifact checksum mismatch")
            if len(self._verified) >= self._verification_cache_size:
                self._verified.pop(next(iter(self._verified)))
            self._verified[cache_key] = None
        try:
            import numpy as np

            array = np.load(path, allow_pickle=False)
            if not isinstance(array, np.ndarray) or array.dtype.kind not in "fiu":
                raise ValueError("dense artifact must contain numeric data")
        except Exception as exc:
            raise ModelRiskExecutionError("invalid dense npy artifact") from exc
        if reference.shape is not None and tuple(reference.shape) != tuple(array.shape):
            raise ModelRiskExecutionError("dense artifact shape mismatch")
        if reference.dtype is not None and reference.dtype != str(array.dtype):
            raise ModelRiskExecutionError("dense artifact dtype mismatch")
        array.setflags(write=False)
        return array

    def read(self, reference: ArtifactReference) -> DenseArray:
        """Compatibility boundary for scorers that still consume DenseArray."""
        array = self.read_numpy(reference)
        return DenseArray(
            shape=tuple(int(size) for size in array.shape),
            values=tuple(float(value) for value in array.reshape(-1)),
        )


@dataclass(frozen=True, slots=True)
class SegmentationFeatureConfig:
    ignore_class_ids: frozenset[int] = frozenset()
    background_class_ids: frozenset[int] = frozenset()
    schema_version: str = SEG_GMM_ALL_SCHEMA_V1


def _matrix(array: DenseArray) -> list[list[float]]:
    if len(array.shape) != 2:
        raise ValueError("segmentation feature maps must be two-dimensional")
    height, width = array.shape
    return [list(array.values[row * width:(row + 1) * width]) for row in range(height)]


def _valid_values(values: Iterable[float], valid: Iterable[bool]) -> list[float]:
    return [float(value) for value, usable in zip(values, valid, strict=True) if usable and math.isfinite(value)]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _patch_values(matrix: list[list[float]], valid: list[list[bool]], row: int, col: int, size: int) -> list[float]:
    values: list[float] = []
    for y in range(row, row + size):
        for x in range(col, col + size):
            if valid[y][x]:
                values.append(matrix[y][x])
    return values


def _quantile_tail(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    start = min(len(ordered) - 1, math.floor(quantile * len(ordered)))
    return _mean(ordered[start:])


def _fast_morans_i(window: object) -> float:
    """Match aggrigator.fast_morans_I for a 3x3 rook lattice."""
    import numpy as np

    values = np.asarray(window, dtype=np.float64).reshape(-1)
    centered = values - values.mean()
    denominator = float(np.sum(centered ** 2))
    if denominator == 0.0:
        return 1.0
    numerator = 0.0
    # libpysal.weights.lat2W uses binary rook adjacency and stores both
    # directions.  For a 3x3 lattice this gives S0 = 24.
    for row in range(3):
        for col in range(3):
            index = row * 3 + col
            if row > 0:
                numerator += centered[index] * centered[index - 3]
            if row < 2:
                numerator += centered[index] * centered[index + 3]
            if col > 0:
                numerator += centered[index] * centered[index - 1]
            if col < 2:
                numerator += centered[index] * centered[index + 1]
    return (9.0 / 24.0) * (numerator / denominator)


def _spatial_map(matrix: list[list[float]], kind: str) -> list[list[float]]:
    import numpy as np
    from scipy.ndimage import sobel

    values = np.asarray(matrix, dtype=np.float64)
    padded = np.pad(values, 1, mode="reflect")
    height, width = values.shape
    result = np.zeros((height, width), dtype=np.float64)
    for row in range(height):
        for col in range(width):
            window = padded[row:row + 3, col:col + 3]
            if kind == "moran":
                value = max(0.0, _fast_morans_i(window))
            elif kind == "eds":
                gx = sobel(window, axis=0, mode="reflect")
                gy = sobel(window, axis=1, mode="reflect")
                value = float(np.mean(np.hypot(gx, gy) > 0.2))
            else:
                histogram, _ = np.histogram(window, bins=4, range=(0.0, 1.0))
                total = int(histogram.sum())
                if total == 0:
                    value = 0.0
                else:
                    probabilities = histogram[histogram > 0] / total
                    value = float(-np.sum(probabilities * np.log2(probabilities)) / np.log2(4.0))
            result[row, col] = max(0.0, min(1.0, value))
    return result.tolist()


def _smr(matrix: list[list[float]], weights: list[list[float]], valid: list[list[bool]]) -> float:
    numerator = denominator = 0.0
    for row in range(len(matrix)):
        for col in range(len(matrix[0])):
            if valid[row][col]:
                denominator += matrix[row][col]
                numerator += matrix[row][col] * weights[row][col]
    return numerator / denominator if denominator else 0.0


def _numpy_quantile_tail(values, quantile: float) -> float:
    import numpy as np

    if values.size == 0:
        return 0.0
    ordered = np.sort(values)
    start = min(ordered.size - 1, math.floor(quantile * ordered.size))
    return float(np.mean(ordered[start:]))


def _numpy_patch_maximum(matrix, usable, size: int) -> float:
    import numpy as np

    weighted = np.where(usable, matrix, 0.0)
    counts = usable.astype(np.int64, copy=False)
    weighted_integral = np.pad(weighted, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    count_integral = np.pad(counts, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    sums = (
        weighted_integral[size:, size:]
        - weighted_integral[:-size, size:]
        - weighted_integral[size:, :-size]
        + weighted_integral[:-size, :-size]
    )
    patch_counts = (
        count_integral[size:, size:]
        - count_integral[:-size, size:]
        - count_integral[size:, :-size]
        + count_integral[:-size, :-size]
    )
    means = np.divide(sums, patch_counts, out=np.zeros_like(sums), where=patch_counts != 0)
    return float(np.max(means)) if means.size else 0.0


def _numpy_spatial_maps(matrix):
    import numpy as np
    from numpy.lib.stride_tricks import sliding_window_view

    windows = sliding_window_view(np.pad(matrix, 1, mode="reflect"), (3, 3))
    centered = windows - windows.mean(axis=(-2, -1), keepdims=True)
    denominator = np.sum(centered * centered, axis=(-2, -1))
    adjacency = 2.0 * (
        np.sum(centered[..., :-1, :] * centered[..., 1:, :], axis=(-2, -1))
        + np.sum(centered[..., :, :-1] * centered[..., :, 1:], axis=(-2, -1))
    )
    moran = np.ones_like(denominator)
    np.divide((9.0 / 24.0) * adjacency, denominator, out=moran, where=denominator != 0.0)
    moran = np.clip(moran, 0.0, 1.0)

    expanded = sliding_window_view(
        np.pad(windows, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="symmetric"),
        (3, 3),
        axis=(-2, -1),
    )
    derivative = np.asarray((-1.0, 0.0, 1.0))
    smoothing = np.asarray((1.0, 2.0, 1.0))
    gx = np.einsum("...ij,ij->...", expanded, derivative[:, None] * smoothing[None, :])
    gy = np.einsum("...ij,ij->...", expanded, smoothing[:, None] * derivative[None, :])
    eds = np.mean(np.hypot(gx, gy) > 0.2, axis=(-2, -1))

    counts = np.stack(
        (
            np.sum((windows >= 0.0) & (windows < 0.25), axis=(-2, -1)),
            np.sum((windows >= 0.25) & (windows < 0.5), axis=(-2, -1)),
            np.sum((windows >= 0.5) & (windows < 0.75), axis=(-2, -1)),
            np.sum((windows >= 0.75) & (windows <= 1.0), axis=(-2, -1)),
        ),
        axis=-1,
    )
    totals = counts.sum(axis=-1, keepdims=True)
    probabilities = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals != 0)
    logarithms = np.zeros_like(probabilities)
    np.log2(probabilities, out=logarithms, where=probabilities > 0)
    ent = -np.sum(probabilities * logarithms, axis=-1) / np.log2(4.0)
    return moran, np.clip(eds, 0.0, 1.0), np.clip(ent, 0.0, 1.0)


class SegmentationGMMAllFeatureExtractor:
    """Extract the locked sixteen-dimensional SEG_GMM_ALL feature vector."""

    feature_names = SEG_GMM_ALL_FEATURE_NAMES
    schema_version = SEG_GMM_ALL_SCHEMA_V1
    requires_context = True

    def __init__(self, config: SegmentationFeatureConfig | None = None) -> None:
        self.config = config or SegmentationFeatureConfig()

    def extract_with_context(
        self,
        entropy_map: DenseArray,
        mask: DenseArray,
        valid_mask: DenseArray | None = None,
    ) -> tuple[float, ...]:
        import numpy as np

        matrix = np.asarray(entropy_map.values, dtype=np.float64).reshape(entropy_map.shape)
        predicted = np.asarray(mask.values, dtype=np.float64).reshape(mask.shape)
        valid = None if valid_mask is None else np.asarray(
            valid_mask.values, dtype=np.float64
        ).reshape(valid_mask.shape)
        return self.extract_numpy_with_context(matrix, predicted, valid)

    def extract_numpy_with_context(self, entropy_map, mask, valid_mask=None) -> tuple[float, ...]:
        import numpy as np

        matrix = np.asarray(entropy_map, dtype=np.float64)
        predicted = np.asarray(mask)
        if matrix.ndim != 2 or predicted.ndim != 2:
            raise ValueError("segmentation feature maps must be two-dimensional")
        if predicted.shape != matrix.shape:
            raise ValueError("segmentation mask shape mismatch")
        if valid_mask is None:
            valid = np.ones(matrix.shape, dtype=bool)
        else:
            valid_array = np.asarray(valid_mask)
            if valid_array.shape != matrix.shape:
                raise ValueError("segmentation valid-mask shape mismatch")
            valid = valid_array != 0
        integer_mask = predicted.astype(np.int64)
        usable = valid & ~np.isin(integer_mask, tuple(self.config.ignore_class_ids))
        values = matrix[usable & np.isfinite(matrix)]
        if values.size == 0:
            return (0.0,) * 16
        height, width = matrix.shape
        plm: list[float] = []
        for size in (10, 20, 50):
            if height < size or width < size:
                raise ValueError("SEG_GMM_ALL_SCHEMA_V1 requires a compatible entropy grid")
            plm.append(_numpy_patch_maximum(matrix, usable, size))
        ata = [float(np.mean(values[values > threshold])) if np.any(values > threshold) else 0.0 for threshold in (0.3, 0.5, 0.7)]
        aqa = [_numpy_quantile_tail(values, quantile) for quantile in (0.60, 0.75, 0.90)]
        foreground = usable & ~np.isin(integer_mask, tuple(self.config.background_class_ids))
        class_ids = np.unique(integer_mask[foreground])
        class_means = [float(np.mean(matrix[foreground & (integer_mask == class_id)])) for class_id in class_ids]
        bca = float(np.mean(class_means)) if class_means else 0.0
        total = int(np.count_nonzero(foreground))
        ica = float(np.mean(matrix[foreground])) if total else 0.0
        qfg = total / values.size
        qfr = _numpy_quantile_tail(values, 1.0 - qfg) if qfg else 0.0
        spatial_maps = _numpy_spatial_maps(matrix)
        denominator = float(np.sum(matrix[usable]))
        spatial = [float(np.sum(matrix[usable] * feature[usable]) / denominator) if denominator else 0.0 for feature in spatial_maps]
        return tuple(float(value) for value in ([float(np.mean(values)), *plm, *ata, *aqa, bca, ica, qfr, *spatial]))

    def extract(self, entropy_map: DenseArray) -> tuple[float, ...]:
        raise ValueError("SEG_GMM_ALL requires the canonical segmentation mask")
