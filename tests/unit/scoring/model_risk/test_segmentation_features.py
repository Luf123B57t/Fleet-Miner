import numpy as np
import pytest

from fleet_miner.scoring.model_risk.contracts import DenseArray
from fleet_miner.scoring.model_risk.segmentation_features import (
    SEG_GMM_ALL_FEATURE_NAMES,
    SegmentationFeatureConfig,
    SegmentationGMMAllFeatureExtractor,
    _mean,
    _patch_values,
    _quantile_tail,
    _smr,
    _spatial_map,
    _valid_values,
)


def test_segmentation_schema_has_exact_locked_order() -> None:
    assert len(SEG_GMM_ALL_FEATURE_NAMES) == 16
    assert SEG_GMM_ALL_FEATURE_NAMES[:4] == ("AVG", "PLM_10", "PLM_20", "PLM_50")
    assert SEG_GMM_ALL_FEATURE_NAMES[-4:] == ("QFR", "MOR", "EDS", "ENT")


def test_class_zero_is_not_implicitly_background() -> None:
    entropy = DenseArray((50, 50), (0.5,) * 2500)
    mask = DenseArray((50, 50), (0.0,) * 2500)
    values = SegmentationGMMAllFeatureExtractor().extract_with_context(entropy, mask)
    assert values[10] == pytest.approx(0.5)
    assert values[11] == pytest.approx(0.5)
    assert values[12] == pytest.approx(0.5)


def test_explicit_background_excludes_class_from_class_features() -> None:
    entropy = DenseArray((50, 50), (0.5,) * 2500)
    mask = DenseArray((50, 50), (0.0,) * 2500)
    values = SegmentationGMMAllFeatureExtractor(
        SegmentationFeatureConfig(background_class_ids=frozenset({0}))
    ).extract_with_context(entropy, mask)
    assert values[10:13] == (0.0, 0.0, 0.0)


def test_plm_grid_below_fifty_fails_explicitly() -> None:
    entropy = DenseArray((20, 20), (0.5,) * 400)
    mask = DenseArray((20, 20), (1.0,) * 400)
    with pytest.raises(ValueError, match="compatible entropy grid"):
        SegmentationGMMAllFeatureExtractor().extract_with_context(entropy, mask)


def test_spatial_reference_fixture_constant_patch_semantics() -> None:
    entropy = DenseArray((50, 50), (0.5,) * 2500)
    mask = DenseArray((50, 50), (1.0,) * 2500)
    values = SegmentationGMMAllFeatureExtractor().extract_with_context(entropy, mask)

    # aggrigator.fast_morans_I returns 1.0 for a constant patch; reflected
    # Sobel and four-bin local entropy are both zero for this fixture.
    assert values[13:] == pytest.approx((1.0, 0.0, 0.0))


def test_spatial_reference_fixture_uses_reflected_sobel_and_histogram() -> None:
    import numpy as np
    from scipy.ndimage import sobel

    rows, cols = np.indices((50, 50))
    matrix = ((rows + 2 * cols) % 4) / 3.0
    entropy = DenseArray((50, 50), tuple(float(value) for value in matrix.reshape(-1)))
    mask = DenseArray((50, 50), (1.0,) * 2500)
    values = SegmentationGMMAllFeatureExtractor().extract_with_context(entropy, mask)

    padded = np.pad(matrix, 1, mode="reflect")
    moran_values = []
    eds_values = []
    ent_values = []
    for row in range(50):
        for col in range(50):
            window = padded[row:row + 3, col:col + 3]
            centered = window.reshape(-1) - window.mean()
            denominator = float(np.sum(centered ** 2))
            if denominator == 0.0:
                moran = 1.0
            else:
                numerator = 0.0
                for y in range(3):
                    for x in range(3):
                        index = y * 3 + x
                        if y:
                            numerator += centered[index] * centered[index - 3]
                        if y < 2:
                            numerator += centered[index] * centered[index + 3]
                        if x:
                            numerator += centered[index] * centered[index - 1]
                        if x < 2:
                            numerator += centered[index] * centered[index + 1]
                moran = max(0.0, (9.0 / 24.0) * numerator / denominator)
            gx = sobel(window, axis=0, mode="reflect")
            gy = sobel(window, axis=1, mode="reflect")
            eds = float(np.mean(np.hypot(gx, gy) > 0.2))
            histogram, _ = np.histogram(window, bins=4, range=(0.0, 1.0))
            probabilities = histogram[histogram > 0] / histogram.sum()
            ent = float(-np.sum(probabilities * np.log2(probabilities)) / np.log2(4.0))
            moran_values.append(moran)
            eds_values.append(eds)
            ent_values.append(ent)
    expected = (
        float(np.mean(matrix * np.asarray(moran_values).reshape(50, 50)) / matrix.mean()),
        float(np.mean(matrix * np.asarray(eds_values).reshape(50, 50)) / matrix.mean()),
        float(np.mean(matrix * np.asarray(ent_values).reshape(50, 50)) / matrix.mean()),
    )
    assert values[13:] == pytest.approx(expected)


def test_numpy_extractor_matches_locked_scalar_algorithm() -> None:
    rng = np.random.default_rng(221)
    matrix_array = rng.random((50, 50))
    predicted_array = rng.integers(0, 5, size=(50, 50))
    valid_array = rng.random((50, 50)) > 0.08
    config = SegmentationFeatureConfig(
        ignore_class_ids=frozenset({4}), background_class_ids=frozenset({0})
    )
    actual = SegmentationGMMAllFeatureExtractor(config).extract_numpy_with_context(
        matrix_array, predicted_array, valid_array
    )

    matrix = matrix_array.tolist()
    predicted = predicted_array.tolist()
    valid = valid_array.tolist()
    usable = [
        [valid[row][col] and int(predicted[row][col]) not in config.ignore_class_ids for col in range(50)]
        for row in range(50)
    ]
    flat = [matrix[row][col] for row in range(50) for col in range(50)]
    flat_valid = [usable[row][col] for row in range(50) for col in range(50)]
    values = _valid_values(flat, flat_valid)
    plm = []
    for size in (10, 20, 50):
        patch_means = []
        for row in range(50 - size + 1):
            for col in range(50 - size + 1):
                patch = _patch_values(matrix, usable, row, col, size)
                if patch:
                    patch_means.append(_mean(patch))
        plm.append(max(patch_means) if patch_means else 0.0)
    ata = [_mean([value for value in values if value > threshold]) for threshold in (0.3, 0.5, 0.7)]
    aqa = [_quantile_tail(values, quantile) for quantile in (0.60, 0.75, 0.90)]
    classes: dict[int, list[float]] = {}
    for row in range(50):
        for col in range(50):
            class_id = int(predicted[row][col])
            if usable[row][col] and class_id not in config.background_class_ids:
                classes.setdefault(class_id, []).append(matrix[row][col])
    eligible = list(classes.values())
    total = sum(len(item) for item in eligible)
    qfg = total / len(values)
    expected = (
        _mean(values),
        *plm,
        *ata,
        *aqa,
        _mean([_mean(item) for item in eligible]),
        sum(len(item) * _mean(item) for item in eligible) / total,
        _quantile_tail(values, 1.0 - qfg),
        _smr(matrix, _spatial_map(matrix, "moran"), usable),
        _smr(matrix, _spatial_map(matrix, "eds"), usable),
        _smr(matrix, _spatial_map(matrix, "ent"), usable),
    )

    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)
