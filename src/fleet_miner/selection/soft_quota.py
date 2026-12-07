"""Deterministic, post-diversity soft coverage correction for hybrid selection."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING

from fleet_miner.application.ports import SoftQuotaConfigCommand, SoftQuotaContextCommand
from fleet_miner.domain.enums import PerceptionTask
from fleet_miner.domain.errors import ConfigurationError

if TYPE_CHECKING:
    from fleet_miner.selection.hybrid import SelectionCandidate


POLICY_NAME = "deficit_aware_class_cluster_v1"


class SoftQuotaConfigurationError(ConfigurationError):
    """Raised when a concrete soft-quota configuration is invalid."""


@dataclass(frozen=True, slots=True)
class SoftQuotaTrace:
    """Auditable outcome of a soft quota correction pass."""

    policy: str
    config_version: str
    class_budget: int
    cluster_budget: int
    class_targets: Mapping[str, int]
    class_satisfied: Mapping[str, int]
    class_unmet: Mapping[str, int]
    cluster_targets: Mapping[str, int]
    cluster_satisfied: Mapping[str, int]
    cluster_unmet: Mapping[str, int]
    selected_by_class_quota: tuple[str, ...]
    selected_by_cluster_quota: tuple[str, ...]
    unused_class_budget: int
    unused_cluster_budget: int
    diagnostics: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SoftQuotaOutcome:
    """A full input permutation plus deterministic coverage diagnostics."""

    ordered_frame_ids: tuple[str, ...]
    trace: SoftQuotaTrace


class DeficitAwareClassClusterQuotaPolicy:
    """Correct class and cluster coverage without changing base/diversity scores."""

    def prioritize(
        self,
        candidates: Sequence[SelectionCandidate],
        config: SoftQuotaConfigCommand,
        context: SoftQuotaContextCommand,
        target_k: int,
    ) -> SoftQuotaOutcome:
        _validate_policy_inputs(candidates, config, context, target_k)
        ordered_ids = tuple(candidate.frame.frame_id for candidate in candidates)
        class_budget = _budget(target_k, config.class_max_fraction) if _class_enabled(config, context) else 0
        cluster_budget = _budget(target_k, config.cluster_max_fraction) if config.cluster_enabled else 0

        selected: list[str] = []
        diagnostics: list[str] = []
        class_targets: dict[str, int] = {}
        class_satisfied: dict[str, int] = {}
        class_unmet: dict[str, int] = {}
        cluster_targets: dict[str, int] = {}
        cluster_satisfied: dict[str, int] = {}
        cluster_unmet: dict[str, int] = {}

        class_selected: tuple[str, ...] = ()
        if class_budget:
            class_result = _apply_class_correction(
                ordered_ids=ordered_ids,
                context=context,
                budget=class_budget,
            )
            selected.extend(class_result.selected_ids)
            class_selected = class_result.selected_ids
            class_targets = class_result.targets
            class_satisfied = class_result.satisfied
            class_unmet = class_result.unmet
            diagnostics.extend(class_result.diagnostics)

        cluster_selected: tuple[str, ...] = ()
        if cluster_budget:
            cluster_result = _apply_cluster_correction(
                ordered_ids=ordered_ids,
                context=context,
                already_selected=set(selected),
                budget=cluster_budget,
                minimum=config.cluster_min_per_target_cluster,
            )
            selected.extend(cluster_result.selected_ids)
            cluster_selected = cluster_result.selected_ids
            cluster_targets = cluster_result.targets
            cluster_satisfied = cluster_result.satisfied
            cluster_unmet = cluster_result.unmet
            diagnostics.extend(cluster_result.diagnostics)

        quota_ids = set(selected)
        final_order = tuple(selected) + tuple(frame_id for frame_id in ordered_ids if frame_id not in quota_ids)
        return SoftQuotaOutcome(
            ordered_frame_ids=final_order,
            trace=SoftQuotaTrace(
                policy=config.policy,
                config_version=config.config_version,
                class_budget=class_budget,
                cluster_budget=cluster_budget,
                class_targets=class_targets,
                class_satisfied=class_satisfied,
                class_unmet=class_unmet,
                cluster_targets=cluster_targets,
                cluster_satisfied=cluster_satisfied,
                cluster_unmet=cluster_unmet,
                selected_by_class_quota=class_selected,
                selected_by_cluster_quota=cluster_selected,
                unused_class_budget=max(0, class_budget - len(class_selected)),
                unused_cluster_budget=max(0, cluster_budget - len(cluster_selected)),
                diagnostics=tuple(diagnostics),
            ),
        )


@dataclass(frozen=True, slots=True)
class _CorrectionResult:
    selected_ids: tuple[str, ...]
    targets: dict[str, int]
    satisfied: dict[str, int]
    unmet: dict[str, int]
    diagnostics: tuple[str, ...] = ()


def _apply_class_correction(
    *,
    ordered_ids: Sequence[str],
    context: SoftQuotaContextCommand,
    budget: int,
) -> _CorrectionResult:
    class_ids_by_frame = context.class_ids_by_frame
    known_counts = context.known_class_frame_counts
    known_total = context.known_class_frame_total
    if not class_ids_by_frame or known_counts is None or not known_total:
        return _CorrectionResult((), {}, {}, {}, ("CLASS_QUOTA_UNAVAILABLE:missing_known_class_context",))
    if any(frame_id not in class_ids_by_frame for frame_id in ordered_ids):
        return _CorrectionResult((), {}, {}, {}, ("CLASS_QUOTA_UNAVAILABLE:incomplete_class_context",))

    pool_classes = {class_id for frame_id in ordered_ids for class_id in class_ids_by_frame[frame_id]}
    if not pool_classes:
        return _CorrectionResult((), {}, {}, {}, ())
    pool_counts = Counter(
        class_id for frame_id in ordered_ids for class_id in set(class_ids_by_frame[frame_id])
    )
    scarcity = {
        class_id: _class_scarcity(
            known_count=known_counts.get(class_id, 0),
            known_total=known_total,
            pool_count=pool_counts[class_id],
            pool_total=len(ordered_ids),
        )
        for class_id in sorted(pool_classes)
    }
    targets = _largest_remainder_targets(scarcity, budget)
    deficits = dict(targets)
    selected: list[str] = []

    while len(selected) < budget and any(deficits.values()):
        choices: list[tuple[int, int, str, str]] = []
        for rank, frame_id in enumerate(ordered_ids):
            if frame_id in selected:
                continue
            covered = set(class_ids_by_frame[frame_id])
            benefit = sum(deficits.get(class_id, 0) for class_id in covered)
            if benefit:
                choices.append((-benefit, rank, frame_id, frame_id))
        if not choices:
            break
        _, _, _, selected_id = min(choices)
        selected.append(selected_id)
        for class_id in set(class_ids_by_frame[selected_id]):
            if deficits.get(class_id, 0) > 0:
                deficits[class_id] -= 1

    satisfied = {class_id: targets[class_id] - deficits[class_id] for class_id in sorted(targets)}
    unmet = {class_id: deficit for class_id, deficit in sorted(deficits.items()) if deficit}
    diagnostics = tuple(
        f"QUOTA_UNMET:class:{class_id}:requested={targets[class_id]}:satisfied={satisfied[class_id]}"
        for class_id in sorted(unmet)
    )
    return _CorrectionResult(tuple(selected), targets, satisfied, unmet, diagnostics)


def _apply_cluster_correction(
    *,
    ordered_ids: Sequence[str],
    context: SoftQuotaContextCommand,
    already_selected: set[str],
    budget: int,
    minimum: int,
) -> _CorrectionResult:
    clusters = context.cluster_id_by_frame
    if clusters is None:
        return _CorrectionResult((), {}, {}, {}, ("CLUSTER_QUOTA_UNAVAILABLE:missing_cluster_context",))
    available_ids = tuple(frame_id for frame_id in ordered_ids if frame_id in clusters)
    if not available_ids:
        return _CorrectionResult((), {}, {}, {}, ("CLUSTER_QUOTA_UNAVAILABLE:missing_cluster_context",))
    counts = Counter(clusters[frame_id] for frame_id in available_ids)
    target_order = sorted(counts, key=lambda cluster_id: (counts[cluster_id], cluster_id))
    targets = {cluster_id: minimum for cluster_id in target_order}
    represented = Counter(
        clusters[frame_id] for frame_id in already_selected if frame_id in clusters
    )
    selected: list[str] = []
    for cluster_id in target_order:
        while represented[cluster_id] < minimum and len(selected) < budget:
            selected_id = next(
                (
                    frame_id
                    for frame_id in available_ids
                    if frame_id not in already_selected
                    and frame_id not in selected
                    and clusters[frame_id] == cluster_id
                ),
                None,
            )
            if selected_id is None:
                break
            selected.append(selected_id)
            represented[cluster_id] += 1
    satisfied = {cluster_id: min(targets[cluster_id], represented[cluster_id]) for cluster_id in target_order}
    unmet = {
        cluster_id: targets[cluster_id] - satisfied[cluster_id]
        for cluster_id in target_order
        if targets[cluster_id] > satisfied[cluster_id]
    }
    diagnostics = [
        f"QUOTA_UNMET:cluster:{cluster_id}:requested={targets[cluster_id]}:satisfied={satisfied[cluster_id]}"
        for cluster_id in sorted(unmet)
    ]
    if len(available_ids) != len(ordered_ids):
        diagnostics.append("CLUSTER_QUOTA_PARTIAL_CONTEXT")
    return _CorrectionResult(tuple(selected), targets, satisfied, unmet, tuple(diagnostics))


def _largest_remainder_targets(scarcity: Mapping[str, float], budget: int) -> dict[str, int]:
    total = math.fsum(scarcity.values())
    if total <= 0:
        return {class_id: 0 for class_id in sorted(scarcity)}
    ideals = {class_id: budget * value / total for class_id, value in scarcity.items()}
    targets = {class_id: math.floor(value) for class_id, value in ideals.items()}
    remainder = budget - sum(targets.values())
    for class_id in sorted(scarcity, key=lambda key: (-(ideals[key] - targets[key]), key))[:remainder]:
        targets[class_id] += 1
    return {class_id: targets[class_id] for class_id in sorted(targets)}


def _class_scarcity(*, known_count: int, known_total: int, pool_count: int, pool_total: int) -> float:
    return min(1.0, max(0.0, 1.0 - 0.5 * ((known_count / known_total) + (pool_count / pool_total))))


def _class_enabled(config: SoftQuotaConfigCommand, context: SoftQuotaContextCommand) -> bool:
    return config.class_enabled and context.perception_task is not PerceptionTask.DEPTH


def _budget(target_k: int, fraction: float) -> int:
    return math.floor(target_k * fraction)


def _validate_policy_inputs(
    candidates: Sequence[SelectionCandidate],
    config: SoftQuotaConfigCommand,
    context: SoftQuotaContextCommand,
    target_k: int,
) -> None:
    if config.policy != POLICY_NAME:
        raise SoftQuotaConfigurationError(f"unsupported soft quota policy '{config.policy}'")
    if not isinstance(config.config_version, str) or not config.config_version.strip():
        raise SoftQuotaConfigurationError("soft quota config_version must be non-empty")
    for name, fraction in (("class_max_fraction", config.class_max_fraction), ("cluster_max_fraction", config.cluster_max_fraction)):
        if isinstance(fraction, bool) or not isinstance(fraction, Real) or not math.isfinite(float(fraction)) or not 0 <= float(fraction) <= 1:
            raise SoftQuotaConfigurationError(f"{name} must be a finite fraction in [0, 1]")
    if isinstance(config.cluster_min_per_target_cluster, bool) or not isinstance(config.cluster_min_per_target_cluster, int) or config.cluster_min_per_target_cluster < 1:
        raise SoftQuotaConfigurationError("cluster_min_per_target_cluster must be a positive integer")
    for name, enabled in (
        ("class_enabled", config.class_enabled),
        ("cluster_enabled", config.cluster_enabled),
        ("condition_enabled", config.condition_enabled),
        ("business_priority_enabled", config.business_priority_enabled),
    ):
        if not isinstance(enabled, bool):
            raise SoftQuotaConfigurationError(f"{name} must be boolean")
    if config.condition_enabled or config.business_priority_enabled:
        raise SoftQuotaConfigurationError("condition and business-priority soft quotas are unsupported")
    if not isinstance(target_k, int) or isinstance(target_k, bool) or target_k <= 0:
        raise SoftQuotaConfigurationError("target_k must be a positive integer")
    frame_ids = [candidate.frame.frame_id for candidate in candidates]
    if len(frame_ids) != len(set(frame_ids)):
        raise SoftQuotaConfigurationError("soft quota candidates must have unique frame ids")
    if not isinstance(context.perception_task, PerceptionTask):
        raise SoftQuotaConfigurationError("soft quota perception_task must use PerceptionTask")
    if context.class_ids_by_frame is not None:
        for frame_id, class_ids in context.class_ids_by_frame.items():
            if not isinstance(frame_id, str) or not frame_id.strip():
                raise SoftQuotaConfigurationError("class context frame ids must be non-empty strings")
            if isinstance(class_ids, (str, bytes)) or not isinstance(class_ids, Sequence):
                raise SoftQuotaConfigurationError("class context values must be sequences of class ids")
            if any(not isinstance(class_id, str) or not class_id.strip() for class_id in class_ids):
                raise SoftQuotaConfigurationError("class ids must be non-empty strings")
    if context.known_class_frame_total is not None and (
        isinstance(context.known_class_frame_total, bool) or context.known_class_frame_total < 0
    ):
        raise SoftQuotaConfigurationError("known_class_frame_total must be non-negative")
    if context.known_class_frame_counts is not None and any(
        isinstance(count, bool) or not isinstance(count, int) or count < 0
        for count in context.known_class_frame_counts.values()
    ):
        raise SoftQuotaConfigurationError("known class frame counts must be non-negative integers")
    if context.known_class_frame_counts is not None and any(
        not isinstance(class_id, str) or not class_id.strip()
        for class_id in context.known_class_frame_counts
    ):
        raise SoftQuotaConfigurationError("known class count keys must be non-empty strings")
    if context.cluster_id_by_frame is not None and any(
        not isinstance(frame_id, str)
        or not frame_id.strip()
        or not isinstance(cluster_id, str)
        or not cluster_id.strip()
        for frame_id, cluster_id in context.cluster_id_by_frame.items()
    ):
        raise SoftQuotaConfigurationError("cluster context keys and ids must be non-empty strings")
