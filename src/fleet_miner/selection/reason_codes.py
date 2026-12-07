"""Canonical and deterministic reason-code attribution for hybrid selection."""

from __future__ import annotations

import math

from fleet_miner.domain.enums import SelectionReasonCode


def selected_reason_codes(
    *,
    diversity_score: float,
    temporal_enabled: bool,
    temporal_applicable: bool,
    temporal_passed: bool,
    selected_by_class_quota: bool = False,
    selected_by_cluster_quota: bool = False,
) -> tuple[SelectionReasonCode, ...]:
    """Return truthful canonical reasons in one stable order."""

    if not math.isfinite(diversity_score) or diversity_score < 0:
        raise ValueError("diversity_score must be finite and non-negative")
    reasons = [SelectionReasonCode.HYBRID_SCORE]
    if diversity_score > 0:
        reasons.append(SelectionReasonCode.DIVERSITY_GAIN)
    if temporal_enabled and temporal_applicable and temporal_passed:
        reasons.append(SelectionReasonCode.TEMPORAL_REPRESENTATIVE)
    if selected_by_class_quota:
        reasons.append(SelectionReasonCode.SOFT_QUOTA_CLASS)
    if selected_by_cluster_quota:
        reasons.append(SelectionReasonCode.SOFT_QUOTA_CLUSTER)
    return tuple(reasons)
