import { request } from "./client";
import type { PerceptionTask, RunHistoryResponse, RunStatus } from "../types/api";

export interface HistoryFilters {
  offset?: number;
  limit?: number;
  status?: RunStatus;
  datasetId?: string;
  task?: PerceptionTask;
}

export function listHistory(filters: HistoryFilters = {}): Promise<RunHistoryResponse> {
  const params = new URLSearchParams({
    offset: String(filters.offset ?? 0),
    limit: String(filters.limit ?? 25),
  });
  if (filters.status) params.set("status", filters.status);
  if (filters.datasetId) params.set("dataset_id", filters.datasetId);
  if (filters.task) params.set("task", filters.task);
  return request<RunHistoryResponse>(`/api/runs?${params.toString()}`);
}
