"""Micro-benchmark exact CPU hot paths without accessing dataset labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

_SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from fleet_miner.inference.embedding import EmbeddingResult, EncoderMetadata  # noqa: E402
from fleet_miner.scoring.memory import RarityScorer  # noqa: E402
from fleet_miner.selection.diversity import (  # noqa: E402
    DiversityCandidate,
    KCenterItem,
    _nearest_center,
    deterministic_k_center,
)


def _embeddings(size: int, dimension: int) -> tuple[EmbeddingResult, ...]:
    values = np.random.default_rng(20260829).normal(size=(size, dimension))
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    metadata = EncoderMetadata("benchmark", "v1", "synthetic", expected_dimension=dimension)
    return tuple(EmbeddingResult("benchmark", f"frame-{index:06d}", tuple(row), metadata) for index, row in enumerate(values))


def _digest(results) -> str:
    payload = [(result.status.value, result.raw_score, result.normalized_score, dict(result.components)) for result in results]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _measure(name: str, operation, repeats: int) -> dict[str, object]:
    values = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = operation()
        values.append(time.perf_counter() - started)
    checksum = _digest(result) if name.startswith("rarity") else hashlib.sha256(repr(result).encode()).hexdigest()
    return {"stage": name, "wall_seconds": min(values), "repeat_count": repeats, "checksum": checksum}


def _reference_k_center(candidates: tuple[DiversityCandidate, ...]) -> tuple[KCenterItem, ...]:
    by_id = {candidate.frame_id: candidate for candidate in candidates}
    remaining = set(by_id)
    first_id = min(remaining)
    order = [KCenterItem(first_id, 0.0, None)]
    center_ids = [first_id]
    remaining.remove(first_id)
    while remaining:
        choices = [
            KCenterItem(frame_id, (1.0 - similarity) / 2.0, nearest_id)
            for frame_id in sorted(remaining)
            for nearest_id, similarity in (_nearest_center(by_id[frame_id], center_ids, by_id),)
        ]
        choice = min(choices, key=lambda item: (-item.diversity_score, item.frame_id))
        order.append(choice)
        center_ids.append(choice.frame_id)
        remaining.remove(choice.frame_id)
    return tuple(order)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="100,500")
    parser.add_argument("--dimension", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--include-reference", action="store_true")
    parser.add_argument("--skip-k-center", action="store_true")
    args = parser.parse_args()
    scorer = RarityScorer(k=20, config_version="benchmark", normalizer=None)
    report = []
    for size in (int(value) for value in args.sizes.split(",")):
        embeddings = _embeddings(size, args.dimension)
        if args.include_reference:
            report.append({"input_size": size, "dimension": args.dimension, **_measure(
                "rarity_reference", lambda: tuple(scorer.score(item, embeddings) for item in embeddings), args.repeats,
            )})
        report.append({"input_size": size, "dimension": args.dimension, **_measure(
            "rarity_bulk", lambda: scorer.score_many(embeddings, embeddings), args.repeats,
        )})
        if not args.skip_k_center:
            candidates = tuple(DiversityCandidate(item.frame_id, item.vector) for item in embeddings)
            if args.include_reference:
                report.append({"input_size": size, "dimension": args.dimension, **_measure(
                    "k_center_reference", lambda: _reference_k_center(candidates), args.repeats,
                )})
            report.append({"input_size": size, "dimension": args.dimension, **_measure(
                "k_center_incremental", lambda: deterministic_k_center(candidates), args.repeats,
            )})
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
