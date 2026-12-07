import { request } from "./client";
import type { CreateRunRequest, JobReceipt, PipelineStage, RunPreflightRequest, RunPreflightResponse, RunResponse, RunStatusResponse } from "../types/api";

function idempotencyHeaders(key: string): HeadersInit {
  return { "Content-Type": "application/json", "Idempotency-Key": key };
}

export function createRun(payload: CreateRunRequest, idempotencyKey: string): Promise<RunResponse> {
  return request<RunResponse>("/api/runs", { method: "POST", headers: idempotencyHeaders(idempotencyKey), body: JSON.stringify(payload) });
}

export function preflightRun(payload: RunPreflightRequest, signal?: AbortSignal): Promise<RunPreflightResponse> {
  return request<RunPreflightResponse>("/api/runs/preflight", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
}

export function startRun(runId: string, idempotencyKey: string): Promise<JobReceipt> {
  return request<JobReceipt>(`/api/runs/${encodeURIComponent(runId)}/start`, { method: "POST", headers: idempotencyHeaders(idempotencyKey) });
}

export function getRun(runId: string): Promise<RunResponse> {
  return request<RunResponse>(`/api/runs/${encodeURIComponent(runId)}`);
}

export function getRunStatus(runId: string): Promise<RunStatusResponse> {
  return request<RunStatusResponse>(`/api/runs/${encodeURIComponent(runId)}/status`);
}

export function retryRun(runId: string, fromStage: PipelineStage, idempotencyKey: string): Promise<JobReceipt> {
  return request<JobReceipt>(`/api/runs/${encodeURIComponent(runId)}/retry`, {
    method: "POST",
    headers: idempotencyHeaders(idempotencyKey),
    body: JSON.stringify({ from_stage: fromStage, invalidate_stale_cache: true }),
  });
}
