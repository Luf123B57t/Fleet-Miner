"""Checkpointed 1500x512/K500 semantic-parity and current-runtime benchmark.

The semantic reference is Git-HEAD selection behavior with benchmark-local
cosine memoization and incremental nearest-center reuse. It is deliberately
not a historical performance baseline.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fleet_miner.selection.diversity as diversity  # noqa: E402
import fleet_miner.selection.hybrid as hybrid  # noqa: E402
from fleet_miner.application.ports import (  # noqa: E402
    SelectionConfigCommand,
    SelectionConstraintsCommand,
    SelectionWeightsCommand,
    SoftQuotaConfigCommand,
    SoftQuotaContextCommand,
)
from fleet_miner.data.models import FrameRecord  # noqa: E402
from fleet_miner.domain.enums import PerceptionTask, SelectionStrategy, UncertaintyStatus  # noqa: E402
from fleet_miner.domain.models import ScoreComponent, UncertaintyResult  # noqa: E402
from fleet_miner.inference.embedding import EmbeddingResult, EncoderMetadata  # noqa: E402
from tests.reference.retained_selection_reference import retained_selection_modules  # noqa: E402

CANDIDATE_COUNT = 1500
EMBEDDING_DIM = 512
TOP_K = 500
REFERENCE_TYPE = "RETAINED_SEMANTICS_ACCELERATED_FOR_PARITY_ONLY"
WORKLOADS = ("mostly_unique", "duplicate_heavy", "fallback_heavy")
OUTPUT_PATH = ROOT / "runtime" / "benchmarks" / "selection_1500_k500.json"


def make_candidates(workload: str) -> tuple[hybrid.SelectionCandidate, ...]:
    randomizer = random.Random({"mostly_unique": 1, "duplicate_heavy": 2, "fallback_heavy": 3}[workload])
    candidates: list[hybrid.SelectionCandidate] = []
    for index in range(CANDIDATE_COUNT):
        raw = tuple(randomizer.uniform(-1, 1) for _ in range(EMBEDDING_DIM))
        norm = math.sqrt(math.fsum(value * value for value in raw))
        vector = tuple(value / norm for value in raw)
        if workload == "duplicate_heavy" and index % 4:
            vector = candidates[index - index % 4].embedding.vector  # type: ignore[union-attr]
        if workload == "fallback_heavy" and index >= TOP_K:
            vector = candidates[index % TOP_K].embedding.vector  # type: ignore[union-attr]
        frame_id = f"{workload}-{index:04d}"
        frame = FrameRecord(
            dataset_id="benchmark",
            frame_id=frame_id,
            native_id=frame_id,
            image_uri=frame_id,
            scene=f"scene-{index % 5}",
            timestamp=index,
        )
        embedding = EmbeddingResult(
            dataset_id="benchmark",
            frame_id=frame_id,
            vector=vector,
            metadata=EncoderMetadata(
                encoder_name="benchmark",
                encoder_version="1",
                config_hash="benchmark",
                expected_dimension=EMBEDDING_DIM,
            ),
        )
        uncertainty = UncertaintyResult(
            task_type=PerceptionTask.DETECTION,
            method="lius",
            status=UncertaintyStatus.OK,
            frame_score_raw=index / CANDIDATE_COUNT,
            frame_score_normalized=index / CANDIDATE_COUNT,
            method_config_version="benchmark",
            model_id="benchmark",
            model_version="1",
            config_hash="benchmark",
        )
        candidates.append(
            hybrid.SelectionCandidate(
                frame=frame,
                embedding=embedding,
                uncertainty=uncertainty,
                rarity=ScoreComponent(raw=index / CANDIDATE_COUNT, normalized=index / CANDIDATE_COUNT, method="rarity"),
            )
        )
    return tuple(candidates)


def config_for(candidates: Sequence[hybrid.SelectionCandidate]) -> SelectionConfigCommand:
    frame_ids = tuple(candidate.frame.frame_id for candidate in candidates)
    class_ids = {frame_id: ("rare" if index % 11 == 0 else "common",) for index, frame_id in enumerate(frame_ids)}
    clusters = {frame_id: f"cluster-{index % 12}" for index, frame_id in enumerate(frame_ids)}
    return SelectionConfigCommand(
        strategy=SelectionStrategy.HYBRID,
        top_k=TOP_K,
        seed=42,
        config_version="selection-1500-k500",
        weights=SelectionWeightsCommand(uncertainty=0.7, novelty=0, rarity=0.3, quality=0),
        constraints=SelectionConstraintsCommand(
            candidate_multiplier=3,
            cosine_duplicate_threshold=0.98,
            min_temporal_gap_seconds=None,
            soft_quota=SoftQuotaConfigCommand(),
            soft_quota_context=SoftQuotaContextCommand(
                perception_task=PerceptionTask.DETECTION,
                class_ids_by_frame=class_ids,
                known_class_frame_counts={"rare": 100, "common": 900},
                known_class_frame_total=1000,
                cluster_id_by_frame=clusters,
            ),
            deterministic_fallback=True,
        ),
    )


def observable(batch: Any) -> tuple[tuple[str, ...], tuple[tuple[str, tuple[Any, ...], bool, int | None], ...]]:
    return (
        batch.selected_frame_ids,
        tuple(
            (decision.frame_id, tuple(decision.selection.reason_codes), decision.selection.selected, decision.selection.rank)
            for decision in batch.decisions
        ),
    )


class _ReferenceCosines:
    """Memoize only values obtained from the retained canonical cosine routine."""

    def __init__(
        self,
        canonical: Callable[[Sequence[float], Sequence[float]], float],
        values: dict[tuple[str, str], float],
    ) -> None:
        self._canonical = canonical
        self._values = dict(values)

    def similarity(self, left: Any, right: Any) -> float:
        key = tuple(sorted((left.frame_id, right.frame_id)))
        if key not in self._values:
            self._values[key] = self._canonical(left.vector, right.vector)
        return self._values[key]


def _install_accelerated_reference(reference: Any, memoized_values: dict[tuple[str, str], float]) -> None:
    """Replace retained recomputation with semantically identical cached traversals."""
    reference_diversity = sys.modules["fleet_miner.selection.diversity"]
    reference_dedup = sys.modules["fleet_miner.selection.dedup"]
    cosines = _ReferenceCosines(reference_diversity.cosine_similarity, memoized_values)

    def dedup_similarity(_: Any, candidate: Any, representative: Any) -> float:
        return cosines.similarity(candidate, representative)

    def k_center(
        candidates: Sequence[Any], *, initial_frame_id: str | None = None, cosine_cache: Any = None
    ) -> tuple[Any, ...]:
        validated = reference_diversity.validate_diversity_candidates(candidates)
        if not validated:
            if initial_frame_id is not None:
                raise reference_diversity.InvalidDiversityCandidateError("initial_frame_id cannot be provided for an empty candidate pool")
            return ()
        by_id = {candidate.frame_id: candidate for candidate in validated}
        first_id = min(by_id) if initial_frame_id is None else initial_frame_id
        if first_id not in by_id:
            raise reference_diversity.InvalidDiversityCandidateError("initial_frame_id is not present in candidates")
        remaining = set(by_id)
        remaining.remove(first_id)
        order = [reference_diversity.KCenterItem(first_id, 0.0, None)]
        nearest = {frame_id: (first_id, cosines.similarity(by_id[frame_id], by_id[first_id])) for frame_id in remaining}
        while remaining:
            frame_id = min(remaining, key=lambda item: (-(1.0 - nearest[item][1]) / 2.0, item))
            nearest_id, similarity = nearest[frame_id]
            order.append(reference_diversity.KCenterItem(frame_id, (1.0 - similarity) / 2.0, nearest_id))
            remaining.remove(frame_id)
            for other_id in remaining:
                old_center, old_similarity = nearest[other_id]
                new_similarity = cosines.similarity(by_id[other_id], by_id[frame_id])
                if new_similarity > old_similarity or (new_similarity == old_similarity and frame_id < old_center):
                    nearest[other_id] = frame_id, new_similarity
        return tuple(order)

    def fixed_k_fill(
        *, selected: Sequence[Any], suppressed: Sequence[Any], top_k: int, upstream_rank_by_id: Any,
        cosine_cache: Any = None,
    ) -> Any:
        validated = reference_diversity.validate_diversity_candidates((*selected, *suppressed))
        by_id = {candidate.frame_id: candidate for candidate in validated}
        selected_ids = [candidate.frame_id for candidate in selected]
        remaining = {candidate.frame_id for candidate in suppressed}
        ordered_ids = tuple(sorted(remaining, key=lambda frame_id: (upstream_rank_by_id[frame_id], frame_id)))
        nearest = {
            frame_id: min(
                ((center_id, cosines.similarity(by_id[frame_id], by_id[center_id])) for center_id in selected_ids),
                key=lambda item: (-item[1], item[0]),
            )
            for frame_id in remaining
        } if selected_ids else {}
        rescued = []
        while len(selected_ids) < top_k and remaining:
            if not selected_ids:
                frame_id = next(frame_id for frame_id in ordered_ids if frame_id in remaining)
                choice = reference_diversity.KCenterItem(frame_id, 0.0, None)
            else:
                frame_id = min(
                    (frame_id for frame_id in ordered_ids if frame_id in remaining),
                    key=lambda item: (-(1.0 - nearest[item][1]) / 2.0, upstream_rank_by_id[item], item),
                )
                center_id, similarity = nearest[frame_id]
                choice = reference_diversity.KCenterItem(frame_id, (1.0 - similarity) / 2.0, center_id)
            rescued.append(choice)
            selected_ids.append(choice.frame_id)
            remaining.remove(choice.frame_id)
            for other_id in remaining:
                old_center, old_similarity = nearest[other_id]
                new_similarity = cosines.similarity(by_id[other_id], by_id[choice.frame_id])
                if new_similarity > old_similarity or (new_similarity == old_similarity and choice.frame_id < old_center):
                    nearest[other_id] = choice.frame_id, new_similarity
        return reference_diversity.FixedKFillResult(rescued=tuple(rescued))

    reference_diversity.deterministic_k_center = k_center
    reference_diversity.fill_fixed_k_from_cosine_suppressed = fixed_k_fill
    reference_dedup.CosineDuplicateGuard._similarity = dedup_similarity
    reference.deterministic_k_center = k_center
    reference.fill_fixed_k_from_cosine_suppressed = fixed_k_fill


def run_reference(
    candidates: Sequence[hybrid.SelectionCandidate],
    config: SelectionConfigCommand,
    memoized_values: dict[tuple[str, str], float],
) -> Any:
    with retained_selection_modules() as reference:
        _install_accelerated_reference(reference, memoized_values)
        reference_candidates = tuple(
            reference.SelectionCandidate(
                frame=candidate.frame,
                embedding=candidate.embedding,
                uncertainty=candidate.uncertainty,
                novelty=candidate.novelty,
                rarity=candidate.rarity,
            )
            for candidate in candidates
        )
        return reference.HybridSelectionEngine().select(reference_candidates, config)


@contextmanager
def timed_current_path(timings: dict[str, float]) -> Iterator[dict[str, diversity.ExactCosineCache]]:
    originals = {
        "prepare": hybrid.HybridSelectionEngine.__dict__["_prepare_candidates"],
        "temporal": hybrid.TemporalGuard.evaluate,
        "dedup": hybrid.CosineDuplicateGuard.evaluate,
        "k_center": hybrid.deterministic_k_center,
        "quota": hybrid.HybridSelectionEngine._apply_soft_quota,
        "fixed_k": hybrid.fill_fixed_k_from_cosine_suppressed,
        "cache": hybrid.ExactCosineCache,
    }
    created: dict[str, diversity.ExactCosineCache] = {}

    def wrap(name: str, function: Callable[..., Any]) -> Callable[..., Any]:
        def measured(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                timings[name] += time.perf_counter() - start
        return measured

    class TrackingCache(diversity.ExactCosineCache):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            created["cache"] = self

    hybrid.HybridSelectionEngine._prepare_candidates = classmethod(
        wrap("base_ranking", originals["prepare"].__func__)
    )
    hybrid.TemporalGuard.evaluate = wrap("temporal", originals["temporal"])
    hybrid.CosineDuplicateGuard.evaluate = wrap("dedup", originals["dedup"])
    hybrid.deterministic_k_center = wrap("k_center", originals["k_center"])
    hybrid.HybridSelectionEngine._apply_soft_quota = wrap("soft_quota", originals["quota"])
    hybrid.fill_fixed_k_from_cosine_suppressed = wrap("fixed_k", originals["fixed_k"])
    hybrid.ExactCosineCache = TrackingCache
    try:
        yield created
    finally:
        hybrid.HybridSelectionEngine._prepare_candidates = originals["prepare"]
        hybrid.TemporalGuard.evaluate = originals["temporal"]
        hybrid.CosineDuplicateGuard.evaluate = originals["dedup"]
        hybrid.deterministic_k_center = originals["k_center"]
        hybrid.HybridSelectionEngine._apply_soft_quota = originals["quota"]
        hybrid.fill_fixed_k_from_cosine_suppressed = originals["fixed_k"]
        hybrid.ExactCosineCache = originals["cache"]


def run_current(candidates: Sequence[hybrid.SelectionCandidate], config: SelectionConfigCommand) -> tuple[Any, dict[str, float], diversity.ExactCosineCache]:
    timings = {name: 0.0 for name in ("base_ranking", "temporal", "dedup", "k_center", "soft_quota", "fixed_k")}
    with timed_current_path(timings) as created:
        started = time.perf_counter()
        batch = hybrid.HybridSelectionEngine().select(candidates, config)
        timings["total_selection"] = time.perf_counter() - started
    return batch, timings, created["cache"]


def save_atomic(payload: dict[str, Any]) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, OUTPUT_PATH)


def main() -> None:
    result: dict[str, Any] = {
        "status": "running",
        "reference_type": REFERENCE_TYPE,
        "candidate_count": CANDIDATE_COUNT,
        "embedding_dim": EMBEDDING_DIM,
        "top_k": TOP_K,
        "completed_workloads": [],
        "workloads": {},
    }
    save_atomic(result)
    for index, workload in enumerate(WORKLOADS, start=1):
        print(f"[{index}/3] {workload.upper()} START", flush=True)
        candidates = make_candidates(workload)
        config = config_for(candidates)
        current, timings, cache = run_current(candidates, config)
        reference = run_reference(candidates, config, cache.snapshot_values())
        reference_ids, reference_decisions = observable(reference)
        current_ids, current_decisions = observable(current)
        parity = {
            "FINAL_SELECTED_IDS_EQUAL": reference_ids == current_ids,
            "FINAL_SELECTED_ORDER_EQUAL": reference_ids == current_ids,
            "REASON_CODES_EQUAL": reference_decisions == current_decisions,
        }
        if not all(parity.values()):
            raise AssertionError(f"{workload} parity failed: {parity}")
        result["workloads"][workload] = {
            "parity": parity,
            "timings_sec": {key.upper() + "_SEC": value for key, value in timings.items()},
            "cache": {
                "CACHE_REQUESTS": cache.requests,
                "CACHE_HITS": cache.hits,
                "CACHE_MISSES": cache.misses,
                "CACHE_HIT_RATE": cache.hits / cache.requests if cache.requests else 0.0,
                "CACHE_ENTRIES": cache.entry_count,
                "CACHE_MEMORY_MB": cache.estimated_memory_bytes / (1024 * 1024),
            },
            "selected_digest": hashlib.sha256(",".join(current_ids).encode()).hexdigest(),
        }
        result["completed_workloads"].append(workload)
        save_atomic(result)
        print(f"[{index}/3] {workload.upper()} DONE total={timings['total_selection']:.3f}s", flush=True)
    result["status"] = "completed"
    save_atomic(result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
