import type { RunStatusResponse } from "../../types/api";

export function isRetryEligible(status: RunStatusResponse | null, stale: boolean): boolean {
  return Boolean(
    status &&
      !stale &&
      status.status === "failed" &&
      status.retryable === true &&
      status.failed_stage,
  );
}
