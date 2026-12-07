import { request, requestBlob } from "./client";
import type { BatchSummaryResponse, ExportDeleteResponse, ExportFormat, ExportPreviewResponse, ExportResponse, LocalImageExportJobResponse, LocalImageExportResponse } from "../types/api";
import { normalizeUserPathInput } from "../pathInput";

const batchPath = (batchId: string) => `/api/batches/${encodeURIComponent(batchId)}`;
const imageExportDestination = (destinationRoot: string) => destinationRoot.trim() ? normalizeUserPathInput(destinationRoot) : "";

export function ensureRunBatch(runId: string): Promise<BatchSummaryResponse> {
  return request<BatchSummaryResponse>(`/api/runs/${encodeURIComponent(runId)}/batch`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
}

export function getBatchSummary(batchId: string): Promise<BatchSummaryResponse> {
  return request<BatchSummaryResponse>(`${batchPath(batchId)}/summary`);
}

export function lockBatch(batchId: string, expectedRevision: number, idempotencyKey: string): Promise<BatchSummaryResponse> {
  return request<BatchSummaryResponse>(`${batchPath(batchId)}/lock`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "Idempotency-Key": idempotencyKey },
    body: JSON.stringify({ confirmed: true, expected_revision: expectedRevision }),
  });
}

export function listBatchExports(batchId: string): Promise<ExportResponse[]> {
  return request<ExportResponse[]>(`${batchPath(batchId)}/exports`);
}

export function previewBatchExport(batchId: string, format: ExportFormat): Promise<ExportPreviewResponse> {
  return request<ExportPreviewResponse>(`${batchPath(batchId)}/exports/preview`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ format }),
  });
}

export function createBatchExport(batchId: string, format: ExportFormat, idempotencyKey: string): Promise<ExportResponse> {
  return request<ExportResponse>(`${batchPath(batchId)}/exports`, {
    method: "POST", headers: { "Content-Type": "application/json", "Idempotency-Key": idempotencyKey }, body: JSON.stringify({ format }),
  });
}

export function exportBatchImagesLocal(batchId: string, destinationRoot: string, folderName: string): Promise<LocalImageExportResponse> {
  return request<LocalImageExportResponse>(`${batchPath(batchId)}/exports/images/local`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ destination_root: imageExportDestination(destinationRoot), folder_name: folderName }) });
}

export function startBatchImageExportLocal(batchId: string, destinationRoot: string, folderName: string): Promise<LocalImageExportJobResponse> {
  return request<LocalImageExportJobResponse>(`${batchPath(batchId)}/exports/images/local/jobs`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ destination_root: imageExportDestination(destinationRoot), folder_name: folderName }) });
}

export function getBatchImageExportLocalJob(batchId: string, jobId: string): Promise<LocalImageExportJobResponse> {
  return request<LocalImageExportJobResponse>(`${batchPath(batchId)}/exports/images/local/jobs/${encodeURIComponent(jobId)}`);
}

export function getBatchExport(batchId: string, exportId: string): Promise<ExportResponse> {
  return request<ExportResponse>(`${batchPath(batchId)}/exports/${encodeURIComponent(exportId)}`);
}

export function deleteBatchExport(batchId: string, exportId: string): Promise<ExportDeleteResponse> {
  return request<ExportDeleteResponse>(`${batchPath(batchId)}/exports/${encodeURIComponent(exportId)}`, { method: "DELETE" });
}

export function downloadBatchExport(batchId: string, exportId: string): Promise<Blob> {
  return requestBlob(`${batchPath(batchId)}/exports/${encodeURIComponent(exportId)}/download`, { headers: { Accept: "application/octet-stream" } });
}
