"""Deterministic CPU benchmarks for Gate 3.1 fixed-K and Gate 4 depth math."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from fleet_miner.selection.diversity import (  # noqa: E402, I001
    DiversityCandidate,
    KCenterItem,
    _nearest_center,
    fill_fixed_k_from_cosine_suppressed,
)


def _measure(operation):
    started = time.perf_counter()
    result = operation()
    return time.perf_counter() - started, result


def _fixed_reference(selected, suppressed, top_k, ranks):
    by_id = {item.frame_id: item for item in (*selected, *suppressed)}
    selected_ids, remaining, result = [item.frame_id for item in selected], {item.frame_id for item in suppressed}, []
    while len(selected_ids) < top_k and remaining:
        if not selected_ids:
            choice = KCenterItem(min(remaining, key=lambda item: (ranks[item], item)), 0.0, None)
        else:
            choices = [
                KCenterItem(frame_id, (1.0 - similarity) / 2.0, nearest_id)
                for frame_id in remaining
                for nearest_id, similarity in (_nearest_center(by_id[frame_id], selected_ids, by_id),)
            ]
            choice = min(choices, key=lambda item: (-item.diversity_score, ranks[item.frame_id], item.frame_id))
        result.append(choice)
        selected_ids.append(choice.frame_id)
        remaining.remove(choice.frame_id)
    return tuple(result)


def _depth_reference(arrays, valid_indices, epsilon):
    return [
        math.sqrt(sum((value - sum(values) / len(values)) ** 2 for value in values) / len(values))
        / (abs(sum(values) / len(values)) + epsilon)
        for values in ([array[index] for array in arrays] for index in valid_indices)
    ]


def _depth_current(arrays, valid_indices, epsilon):
    values = np.asarray(arrays, dtype=np.float64)[:, valid_indices]
    mean = np.sum(values, axis=0) / len(arrays)
    return np.sqrt(np.sum((values - mean) ** 2, axis=0) / len(arrays)) / (np.abs(mean) + epsilon)


def main() -> None:
    generator = np.random.default_rng(20260829)
    vectors = generator.normal(size=(120, 64))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    candidates = tuple(DiversityCandidate(f"frame-{index:03d}", tuple(row)) for index, row in enumerate(vectors))
    selected, suppressed = candidates[:10], candidates[10:]
    ranks = {item.frame_id: (index % 10) + 1 for index, item in enumerate(suppressed)}
    reference_seconds, reference = _measure(lambda: _fixed_reference(selected, suppressed, 70, ranks))
    current_seconds, current = _measure(lambda: fill_fixed_k_from_cosine_suppressed(selected=selected, suppressed=suppressed, top_k=70, upstream_rank_by_id=ranks).rescued)

    height, width = 384, 512
    depth = generator.normal(size=(4, height * width)).astype(np.float64)
    arrays = [tuple(row) for row in depth]
    valid_indices = list(range(height * width))
    depth_reference_seconds, depth_reference = _measure(lambda: _depth_reference(arrays, valid_indices, 1e-6))
    depth_current_seconds, depth_current = _measure(lambda: _depth_current(arrays, valid_indices, 1e-6))
    print(json.dumps({
        "fixed_k": {"reference_seconds": reference_seconds, "current_seconds": current_seconds,
                    "speedup": reference_seconds / current_seconds, "parity": reference == current,
                    "digest": hashlib.sha256(repr(current).encode()).hexdigest()},
        "depth_pixel_risk": {"shape": [height, width], "views": 4, "valid_pixels": len(valid_indices),
                             "reference_seconds": depth_reference_seconds, "current_seconds": depth_current_seconds,
                             "speedup": depth_reference_seconds / depth_current_seconds,
                             "max_raw_delta": max(abs(left - right) for left, right in zip(depth_reference, depth_current)),
                             "digest": hashlib.sha256(np.asarray(depth_current).tobytes()).hexdigest()},
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
