"""Local execution dispatcher for queued Fleet Miner runs."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

from fleet_miner.application.ports import PipelineStage, RunStatusSnapshot

logger = logging.getLogger(__name__)

RunExecutor = Callable[[str, PipelineStage | None], RunStatusSnapshot]


class LocalRunDispatcher:
    """Run one queued pipeline at a time outside the HTTP request thread."""

    def __init__(self, execute: RunExecutor) -> None:
        self._execute = execute
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fleet-miner-run")
        self._active: dict[str, Future[None]] = {}
        self._lock = threading.Lock()
        self._closed = False

    def submit(self, run_id: str, from_stage: PipelineStage | None = None) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("run dispatcher is shut down")
            active = self._active.get(run_id)
            if active is not None and not active.done():
                return
            self._active[run_id] = self._executor.submit(self._execute_safely, run_id, from_stage)

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _execute_safely(self, run_id: str, from_stage: PipelineStage | None) -> None:
        try:
            self._execute(run_id, from_stage)
        except Exception:
            logger.exception("queued run execution failed", extra={"run_id": run_id})
        finally:
            with self._lock:
                self._active.pop(run_id, None)
