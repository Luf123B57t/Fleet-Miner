"""Processing state transitions."""

import pytest

from fleet_miner.application.state_machine import InvalidRunTransitionError, can_transition, retry, transition
from fleet_miner.domain.enums import RunStatus


def test_minimal_processing_lifecycle_is_legal() -> None:
    assert transition(RunStatus.CREATED, RunStatus.QUEUED) is RunStatus.QUEUED
    assert transition(RunStatus.QUEUED, RunStatus.RUNNING) is RunStatus.RUNNING
    assert transition(RunStatus.RUNNING, RunStatus.COMPLETED) is RunStatus.COMPLETED
    assert transition(RunStatus.RUNNING, RunStatus.FAILED) is RunStatus.FAILED
    assert retry(RunStatus.FAILED) is RunStatus.QUEUED


@pytest.mark.parametrize(
    ("current", "target"),
    ((RunStatus.CREATED, RunStatus.RUNNING), (RunStatus.COMPLETED, RunStatus.QUEUED), (RunStatus.FAILED, RunStatus.COMPLETED)),
)
def test_illegal_processing_transition_is_deterministic(current: RunStatus, target: RunStatus) -> None:
    assert not can_transition(current, target)
    with pytest.raises(InvalidRunTransitionError, match=f"{current}.*{target}"):
        transition(current, target)
