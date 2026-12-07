import { afterEach, describe, expect, it, vi } from "vitest";
import { createStatusPollingCoordinator } from "./statusPolling";
import type { RunStatusResponse } from "../../types/api";

const status = (runStatus: RunStatusResponse["status"]): RunStatusResponse => ({
  run_id: "run-1",
  status: runStatus,
  current_stage: runStatus === "running" ? "PERCEPTION" : null,
  processed: 4,
  total: 10,
  failed: 0,
  percent: 40,
  error: null,
  failed_stage: null,
  retryable: null,
  completed_stages: [],
  stages: [],
  revision: 1,
  updated_at: "2026-01-01T00:00:00Z",
  stage_progress: null,
  overall_percent: null,
  failure: null,
});

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

afterEach(() => vi.useRealTimers());

describe("status polling coordinator", () => {
  it("polls active states after approximately two seconds", async () => {
    vi.useFakeTimers();
    const fetchStatus = vi.fn().mockResolvedValue(status("queued"));
    const coordinator = createStatusPollingCoordinator({ fetchStatus, onStatus: vi.fn(), onError: vi.fn() });
    coordinator.start(status("queued"));

    await vi.advanceTimersByTimeAsync(1999);
    expect(fetchStatus).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(1);
    expect(fetchStatus).toHaveBeenCalledTimes(1);
  });

  it("stops after a terminal response", async () => {
    vi.useFakeTimers();
    const fetchStatus = vi.fn().mockResolvedValue(status("completed"));
    const coordinator = createStatusPollingCoordinator({ fetchStatus, onStatus: vi.fn(), onError: vi.fn() });
    coordinator.start(status("running"));
    await coordinator.refresh();
    await vi.advanceTimersByTimeAsync(5000);
    expect(fetchStatus).toHaveBeenCalledTimes(1);
  });

  it("does not overlap a slow request and shares it with Refresh", async () => {
    vi.useFakeTimers();
    const pending = deferred<RunStatusResponse>();
    const fetchStatus = vi.fn().mockReturnValue(pending.promise);
    const coordinator = createStatusPollingCoordinator({ fetchStatus, onStatus: vi.fn(), onError: vi.fn() });
    coordinator.start(status("running"));
    await vi.advanceTimersByTimeAsync(2000);
    expect(fetchStatus).toHaveBeenCalledTimes(1);
    const refreshPromise = coordinator.refresh();
    expect(fetchStatus).toHaveBeenCalledTimes(1);
    pending.resolve(status("running"));
    await refreshPromise;
    await vi.advanceTimersByTimeAsync(1999);
    expect(fetchStatus).toHaveBeenCalledTimes(1);
  });

  it("ignores late callbacks after stop", async () => {
    const pending = deferred<RunStatusResponse>();
    const onStatus = vi.fn();
    const coordinator = createStatusPollingCoordinator({ fetchStatus: () => pending.promise, onStatus, onError: vi.fn() });
    coordinator.start(status("running"));
    const request = coordinator.refresh();
    coordinator.stop();
    pending.resolve(status("completed"));
    await request;
    expect(onStatus).not.toHaveBeenCalled();
  });
});
