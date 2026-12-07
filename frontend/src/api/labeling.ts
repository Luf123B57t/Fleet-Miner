import { request } from "./client";
import type { LabelingBatchResponse, LabelingConnectionResponse, LabelingJobRequest, LabelingJobResponse, LabelingMappingResponse, LabelingPreflightResponse, LabelingProjectResponse, LabelingProvider, LabelingProviderConfigurationResponse, LabelingProviderConfigureRequest, LabelingProviderResponse, LabelingSyncResponse } from "../types/api";

const jobBody = (body: LabelingJobRequest) => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
export function listLabelingProviders() { return request<LabelingProviderResponse[]>("/api/labeling/providers"); }
export function configureLabelingProvider(provider: LabelingProvider, body: LabelingProviderConfigureRequest) { return request<LabelingProviderConfigurationResponse>(`/api/labeling/providers/${provider}/configuration`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); }
export function listLabelingBatches() { return request<LabelingBatchResponse[]>("/api/labeling/batches"); }
export function testLabelingConnection(provider: LabelingProvider) { return request<LabelingConnectionResponse>(`/api/labeling/providers/${provider}/connection-test`, { method: "POST" }); }
export function listLabelingProjects(provider: LabelingProvider) { return request<LabelingProjectResponse[]>(`/api/labeling/providers/${provider}/projects`); }
export function preflightLabelingJob(batchId: string, body: LabelingJobRequest) { return request<LabelingPreflightResponse>(`/api/batches/${encodeURIComponent(batchId)}/labeling-jobs/preflight`, jobBody(body)); }
export function createLabelingJob(batchId: string, body: LabelingJobRequest, key: string) { return request<LabelingJobResponse>(`/api/batches/${encodeURIComponent(batchId)}/labeling-jobs`, { ...jobBody(body), headers: { ...jobBody(body).headers, "Idempotency-Key": key } }); }
export function listLabelingJobs(batchId: string) { return request<LabelingJobResponse[]>(`/api/batches/${encodeURIComponent(batchId)}/labeling-jobs`); }
export function getLabelingJob(jobId: string) { return request<LabelingJobResponse>(`/api/labeling-jobs/${encodeURIComponent(jobId)}`); }
export function listLabelingMappings(jobId: string) { return request<LabelingMappingResponse[]>(`/api/labeling-jobs/${encodeURIComponent(jobId)}/mappings`); }
export function refreshLabelingJob(jobId: string) { return request<LabelingJobResponse>(`/api/labeling-jobs/${encodeURIComponent(jobId)}/refresh`, { method: "POST" }); }
export function syncLabelingJob(jobId: string, key: string, failedOnly = false) { return request<LabelingSyncResponse>(`/api/labeling-jobs/${encodeURIComponent(jobId)}/sync`, { method: "POST", headers: { "Content-Type": "application/json", "Idempotency-Key": key }, body: JSON.stringify({ failed_only: failedOnly }) }); }
export function listLabelingSyncHistory(jobId: string) { return request<LabelingSyncResponse[]>(`/api/labeling-jobs/${encodeURIComponent(jobId)}/sync-history`); }
