import { describe, expect, it, vi } from "vitest";
import { createThenStart, retryExistingStart } from "./runLifecycle";
import type { CreateRunRequest, JobReceipt, RunResponse } from "../../types/api";

const request = { name: "run", dataset_id: "dataset", model: { model_version: "v11", device: "AUTO", batch_size: 1, perception_task: "detection", model_id: "yolo11s", model_family: "YOLO", confidence_threshold: .25 }, encoder: { encoder_name: "OpenCLIP-ViT-B-32", encoder_version: "v1", dimension: 512, normalized: true }, quality: { skip_unreadable: true }, privacy: { mode: "PUBLIC_DATA", fail_closed: true }, selection: { strategy: "hybrid", top_k: 4, seed: 42, config_version: "hybrid-v1", weights: { uncertainty: .5, novelty: .3, rarity: .2, quality: 0 }, constraints: { deterministic_fallback: true } } } satisfies CreateRunRequest;
const run = { run_id: "run-1", dataset_id: "dataset", model_id: "yolo11s", model_version: "v11", top_k: 4, strategy: "hybrid", status: "created", seed: 42, created_at: "2026-01-01T00:00:00Z" } satisfies RunResponse;
const receipt = { job_id: "job-1", run_id: "run-1", state: "PENDING", stage: "INGESTION", created_at: "2026-01-01T00:00:00Z" } satisfies JobReceipt;

describe("Create Run lifecycle", () => {
  it("retains the created run and calls create exactly once when start fails", async () => {
    const client = { create: vi.fn().mockResolvedValue(run), start: vi.fn().mockRejectedValue(new Error("dispatcher unavailable")) };
    const created = vi.fn();
    const starting = vi.fn();
    const result = await createThenStart(client, request, "create", "start", created, starting);
    expect(client.create).toHaveBeenCalledTimes(1);
    expect(client.start).toHaveBeenCalledWith("run-1", "start");
    expect(created).toHaveBeenCalledWith(run);
    expect(starting).toHaveBeenCalledTimes(1);
    expect("startError" in result).toBe(true);
  });

  it("retries only the existing run start", async () => {
    const client = { create: vi.fn(), start: vi.fn().mockResolvedValue(receipt) };
    await retryExistingStart(client, "run-1", "retry-start");
    expect(client.create).not.toHaveBeenCalled();
    expect(client.start).toHaveBeenCalledWith("run-1", "retry-start");
  });

  it("runs the post-start cleanup only after Create and Start both succeed", async () => {
    const client = { create: vi.fn().mockResolvedValue(run), start: vi.fn().mockResolvedValue(receipt) };
    const cleared = vi.fn();
    await createThenStart(client, request, "create", "start", vi.fn(), vi.fn(), cleared);
    expect(cleared).toHaveBeenCalledTimes(1);
  });
});
