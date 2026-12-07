"""Pure processing lifecycle rules for a selection run."""

from __future__ import annotations

from fleet_miner.domain.enums import RunStatus


class InvalidRunTransitionError(ValueError):
    """Raised when a processing lifecycle transition is not permitted."""


_TRANSITIONS: dict[RunStatus, frozenset[RunStatus]] = {
    RunStatus.CREATED: frozenset({RunStatus.QUEUED}),
    RunStatus.QUEUED: frozenset({RunStatus.RUNNING, RunStatus.FAILED}),
    RunStatus.RUNNING: frozenset({RunStatus.COMPLETED, RunStatus.FAILED}),
    RunStatus.FAILED: frozenset({RunStatus.QUEUED}),
    RunStatus.COMPLETED: frozenset(),
}


def can_transition(current: RunStatus, target: RunStatus) -> bool:
    """Return whether ``current`` may become ``target``."""

    return isinstance(current, RunStatus) and isinstance(target, RunStatus) and target in _TRANSITIONS[current]


def transition(current: RunStatus, target: RunStatus) -> RunStatus:
    """Validate and return a lifecycle transition without side effects."""

    if not can_transition(current, target):
        raise InvalidRunTransitionError(f"cannot transition run from '{current}' to '{target}'")
    return target


def retry(current: RunStatus) -> RunStatus:
    """Validate the only retry transition: failed to queued."""

    return transition(current, RunStatus.QUEUED)
