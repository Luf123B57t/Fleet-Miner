import { describe, expect, it } from "vitest";
import { isRetryEligible } from "./statusPresentation";
import type { RunStatusResponse } from "../../types/api";

const failedStatus = (overrides: Partial<RunStatusResponse> = {}): RunStatusResponse => ({
  run_id: "run-1",
  status: "failed",
  current_stage: "SCORING",
  processed: 1,
  total: 2,
  failed: 1,
  percent: 50,
  error: "failed",
  failed_stage: "SCORING",
  retryable: true,
  completed_stages: ["INGESTION"],
  stages: [],
  revision: 1,
  updated_at: "2026-01-01T00:00:00Z",
  stage_progress: null,
  overall_percent: null,
  failure: null,
  ...overrides,
});

describe("run status presentation policy", () => {
  it("requires failed, retryable, staged and fresh backend truth", () => {
    expect(isRetryEligible(failedStatus(), false)).toBe(true);
    expect(isRetryEligible(failedStatus({ status: "running" }), false)).toBe(false);
    expect(isRetryEligible(failedStatus({ retryable: false }), false)).toBe(false);
    expect(isRetryEligible(failedStatus({ failed_stage: null }), false)).toBe(false);
    expect(isRetryEligible(failedStatus(), true)).toBe(false);
  });

  it("does not expose retry for frozen LIUS coverage failures", () => {
    expect(isRetryEligible(failedStatus({
      retryable: false,
      failure: {
        code: "LIUS_CLASS_CALIBRATION_UNAVAILABLE",
        message: "missing class coverage",
        stage: "SCORING",
        retryable: false,
      },
    }), false)).toBe(false);
  });
});
