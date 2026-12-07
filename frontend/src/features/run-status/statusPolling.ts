import type { RunStatus, RunStatusResponse } from "../../types/api";

const ACTIVE_STATUSES: RunStatus[] = ["created", "queued", "running"];

export function isActiveRunStatus(status: RunStatus): boolean {
  return ACTIVE_STATUSES.includes(status);
}

export interface StatusPollingCoordinator {
  start(initialStatus: RunStatusResponse): void;
  refresh(): Promise<RunStatusResponse>;
  stop(): void;
}

export interface StatusPollingOptions {
  fetchStatus: () => Promise<RunStatusResponse>;
  onStatus: (status: RunStatusResponse) => void;
  onError: (error: unknown) => void;
  intervalMs?: number;
}

/** Coordinates one status request at a time and never mutates run state locally. */
export function createStatusPollingCoordinator({
  fetchStatus,
  onStatus,
  onError,
  intervalMs = 2000,
}: StatusPollingOptions): StatusPollingCoordinator {
  let generation = 0;
  let running = false;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let inFlight: Promise<RunStatusResponse> | null = null;
  let lastStatus: RunStatusResponse | null = null;

  const clearTimer = () => {
    if (timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
  };

  const schedule = () => {
    clearTimer();
    if (!running || !lastStatus || !isActiveRunStatus(lastStatus.status)) return;
    timer = setTimeout(() => {
      timer = null;
      void requestNow().catch(() => undefined);
    }, intervalMs);
  };

  const requestNow = (): Promise<RunStatusResponse> => {
    if (inFlight) return inFlight;
    const requestGeneration = generation;
    const request = fetchStatus();
    inFlight = request;
    request.then(
      (status) => {
        if (inFlight === request) inFlight = null;
        if (requestGeneration !== generation) return;
        lastStatus = status;
        onStatus(status);
        if (isActiveRunStatus(status.status)) {
          running = true;
          schedule();
        } else {
          running = false;
          clearTimer();
        }
      },
      (error) => {
        if (inFlight === request) inFlight = null;
        if (requestGeneration !== generation) return;
        onError(error);
        if (running) schedule();
      },
    );
    return request;
  };

  return {
    start(initialStatus) {
      if (!running) generation += 1;
      running = true;
      lastStatus = initialStatus;
      schedule();
    },
    refresh() {
      clearTimer();
      return requestNow();
    },
    stop() {
      running = false;
      generation += 1;
      clearTimer();
    },
  };
}
