import { afterEach, describe, expect, it, vi } from "vitest";
import { createRun, getRun, getRunStatus, preflightRun, retryRun, startRun } from "./runs";
import type { CreateRunRequest } from "../types/api";

const createRequest: CreateRunRequest = {
  name: "demo", dataset_id: "dataset", model: { model_version: "v1", device: "AUTO", batch_size: 1, perception_task: "detection", model_id: "model", model_family: "configured", confidence_threshold: .25 },
  encoder: { encoder_name: "encoder", encoder_version: "v1", dimension: 512, normalized: true }, quality: { skip_unreadable: true }, privacy: { mode: "PUBLIC_DATA", fail_closed: true },
  selection: { strategy: "hybrid", top_k: 4, seed: 7, config_version: "hybrid-v1", weights: { uncertainty: .5, novelty: .3, rarity: .2, quality: 0 }, constraints: { deterministic_fallback: true } },
};

afterEach(() => vi.unstubAllGlobals());

describe("run API boundary", () => {
  it("creates and starts exactly once with idempotency keys", async () => {
    const fetch = vi.fn().mockResolvedValueOnce(new Response(JSON.stringify({ run_id: "run-1", strategy: "hybrid", status: "queued", seed: 7, created_at: "2026-01-01T00:00:00Z" }), { status: 200 })).mockResolvedValueOnce(new Response(JSON.stringify({ job_id: "job-1", run_id: "run-1", state: "PENDING", stage: "INGESTION", created_at: "2026-01-01T00:00:00Z" }), { status: 200 }));
    vi.stubGlobal("fetch", fetch);
    await createRun(createRequest, "create-key"); await startRun("run-1", "start-key");
    expect(fetch).toHaveBeenCalledTimes(2);
    expect(fetch.mock.calls[0][0]).toBe("/api/runs");
    expect(fetch.mock.calls[0][1]).toMatchObject({ method: "POST", headers: expect.objectContaining({ "Idempotency-Key": "create-key" }) });
    expect(fetch.mock.calls[1][0]).toBe("/api/runs/run-1/start");
  });

  it("loads fresh run state and retries only through the API", async () => {
    const payload = { run_id: "run-1", strategy: "hybrid", status: "failed", seed: 7, created_at: "2026-01-01T00:00:00Z", current_stage: "SCORING", processed: 1, total: 2, failed: 1, percent: 50, error: "scoring failed", revision: 1, updated_at: "2026-01-01T00:00:00Z", failed_stage: "SCORING", retryable: true, completed_stages: ["INGESTION"], stages: [{ code: "INGESTION", status: "completed" }, { code: "SCORING", status: "failed" }], stage_progress: null, overall_percent: null, failure: { code: "PIPELINE_STAGE_FAILED", message: "scoring failed", stage: "SCORING", retryable: true } };
    const fetch = vi.fn().mockImplementation(() => Promise.resolve(new Response(JSON.stringify(payload), { status: 200 })));
    vi.stubGlobal("fetch", fetch);
    await getRun("run-1"); await getRunStatus("run-1"); await retryRun("run-1", "SCORING", "retry-key");
    expect(fetch.mock.calls.map(([path]) => path)).toEqual(["/api/runs/run-1", "/api/runs/run-1/status", "/api/runs/run-1/retry"]);
    expect(fetch.mock.calls[2][1]).toMatchObject({ method: "POST", headers: expect.objectContaining({ "Idempotency-Key": "retry-key" }) });
  });

  it("sends preflight through the read-only readiness endpoint", async () => {
    const fetch = vi.fn().mockResolvedValue(new Response(JSON.stringify({ ready: false, checks: [], blocking_reasons: [], dataset: { dataset_id: "dataset", valid_frame_count: 0 }, model: { task: "detection", family: "YOLO", version: "v11", label: "YOLOv11", available: true, model_id: "yolo11s", uncertainty_method: "lius", calibration_required: true }, model_risk: { method: "lius", calibration_required: true, calibration_status: "blocked" }, novelty: { status: "disabled", reason: "KNOWN_REFERENCE_ABSENT" }, selection: { top_k: 4, strategy: "hybrid", seed: 7, requested_weights: { uncertainty: .5, novelty: .3, rarity: .2, quality: 0 }, effective_weights: { uncertainty: 5 / 7, novelty: null, rarity: 2 / 7, quality: 0 } } }), { status: 200 }));
    vi.stubGlobal("fetch", fetch);
    await preflightRun(createRequest);
    expect(fetch).toHaveBeenCalledWith("/api/runs/preflight", expect.objectContaining({ method: "POST" }));
  });

  it("passes cancellation through to preflight", async () => {
    const fetch = vi.fn().mockResolvedValue(new Response(JSON.stringify({}), { status: 200 }));
    vi.stubGlobal("fetch", fetch);
    const controller = new AbortController();
    await preflightRun(createRequest, controller.signal);
    expect(fetch).toHaveBeenCalledWith("/api/runs/preflight", expect.objectContaining({ signal: controller.signal }));
  });
});
