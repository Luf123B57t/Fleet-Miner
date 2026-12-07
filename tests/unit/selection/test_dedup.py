import pytest

from fleet_miner.data.models import FrameRecord
from fleet_miner.selection.dedup import (
    CosineDuplicateGuard,
    DeduplicationError,
    DuplicateStatus,
    suppress_near_duplicates,
)
from fleet_miner.selection.diversity import DiversityCandidate
from fleet_miner.selection.temporal import TemporalGuard, TemporalGuardError, TemporalStatus


def _vector(frame_id: str, vector: tuple[float, ...]) -> DiversityCandidate:
    return DiversityCandidate(frame_id=frame_id, vector=vector)


def _frame(
    frame_id: str,
    *,
    scene: str | None = "scene-a",
    timestamp: int | None = 0,
) -> FrameRecord:
    return FrameRecord(
        dataset_id="dataset-a",
        frame_id=frame_id,
        native_id=frame_id,
        image_uri=f"{frame_id}.jpg",
        scene=scene,
        timestamp=timestamp,
    )


def test_dedup_suppresses_similarity_equal_to_threshold() -> None:
    guard = CosineDuplicateGuard(0.8)

    decision = guard.evaluate(_vector("b", (0.8, 0.6)), (_vector("a", (1.0, 0.0)),))

    assert decision.status is DuplicateStatus.SUPPRESSED
    assert decision.similarity == pytest.approx(0.8)
    assert decision.representative_frame_id == "a"
    assert decision.duplicate_group == "a"


def test_dedup_uses_only_kept_representatives_and_stable_ties() -> None:
    result = suppress_near_duplicates(
        (
            _vector("a", (1.0, 0.0)),
            _vector("b", (1.0, 0.0)),
            _vector("c", (0.0, 1.0)),
        ),
        threshold=0.98,
    )

    assert result.kept_frame_ids == ("a", "c")
    assert tuple(item.status for item in result.decisions) == (
        DuplicateStatus.UNIQUE,
        DuplicateStatus.SUPPRESSED,
        DuplicateStatus.UNIQUE,
    )
    assert result.decisions[1].representative_frame_id == "a"


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), True])
def test_dedup_rejects_invalid_threshold(threshold: float) -> None:
    with pytest.raises(DeduplicationError):
        CosineDuplicateGuard(threshold)


def test_temporal_gap_uses_microseconds_and_passes_at_equality() -> None:
    guard = TemporalGuard(min_gap_seconds=1.0, scene_cap=None)
    representative = _frame("a", timestamp=1_000_000)

    suppressed = guard.evaluate(_frame("b", timestamp=1_999_999), (representative,))
    equal = guard.evaluate(_frame("c", timestamp=2_000_000), (representative,))

    assert suppressed.status is TemporalStatus.SUPPRESSED
    assert suppressed.reason == "temporal_gap_below_threshold"
    assert suppressed.representative_frame_id == "a"
    assert equal.status is TemporalStatus.PASSED
    assert equal.applicable is True


def test_fractional_temporal_gap_converts_exactly_to_integer_microseconds() -> None:
    guard = TemporalGuard(min_gap_seconds=0.25, scene_cap=None)
    representative = _frame("a", timestamp=1_000_000)

    suppressed = guard.evaluate(_frame("b", timestamp=1_249_999), (representative,))
    equal = guard.evaluate(_frame("c", timestamp=1_250_000), (representative,))

    assert guard.min_gap_microseconds == 250_000
    assert isinstance(guard.min_gap_microseconds, int)
    assert suppressed.status is TemporalStatus.SUPPRESSED
    assert equal.status is TemporalStatus.PASSED


def test_fractional_temporal_gap_rejects_sub_microsecond_precision() -> None:
    with pytest.raises(TemporalGuardError, match="integer microseconds"):
        TemporalGuard(min_gap_seconds=0.0000005, scene_cap=None)


def test_temporal_guard_reports_unavailable_when_disabled_or_metadata_is_missing() -> None:
    disabled = TemporalGuard(min_gap_seconds=None, scene_cap=None)
    enabled = TemporalGuard(min_gap_seconds=1.0, scene_cap=None)

    assert disabled.evaluate(_frame("a"), ()).status is TemporalStatus.UNAVAILABLE
    missing = enabled.evaluate(_frame("b", scene=None, timestamp=None), ())
    assert missing.status is TemporalStatus.UNAVAILABLE
    assert missing.applicable is False


def test_temporal_guard_treats_different_scenes_independently() -> None:
    guard = TemporalGuard(min_gap_seconds=1.0, scene_cap=None)

    decision = guard.evaluate(
        _frame("b", scene="scene-b", timestamp=0),
        (_frame("a", scene="scene-a", timestamp=0),),
    )

    assert decision.status is TemporalStatus.PASSED
    assert decision.applicable is True


def test_scene_cap_suppresses_after_the_configured_number_of_representatives() -> None:
    guard = TemporalGuard(min_gap_seconds=None, scene_cap=1)

    decision = guard.evaluate(_frame("b"), (_frame("a"),))

    assert decision.status is TemporalStatus.SUPPRESSED
    assert decision.reason == "scene_cap_reached"
    assert decision.representative_frame_id == "a"


@pytest.mark.parametrize(
    ("gap", "cap"),
    [(-1.0, None), (float("inf"), None), (None, 0), (None, True)],
)
def test_temporal_guard_rejects_invalid_configuration(
    gap: float | None,
    cap: int | None,
) -> None:
    with pytest.raises(TemporalGuardError):
        TemporalGuard(min_gap_seconds=gap, scene_cap=cap)
