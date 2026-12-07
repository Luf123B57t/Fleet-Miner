import { request } from "./client";
import type { AnnotationSourceRequest, AnnotationValidationResponse, CalibrationBuildResponse, CalibrationSplitResponse, CreateRunRequest, DatasetDeleteResponse, DatasetIndexRequest, DatasetIndexResponse, DatasetPageResponse, DatasetPartitionResponse, DatasetRecordResponse, DatasetReuseConfigResponse, KnownReferenceBuildResponse, KnownReferenceResponse, PrepareDatasetPartitionRequest } from "../types/api";

export function indexDataset(payload: DatasetIndexRequest): Promise<DatasetIndexResponse> {
  return request<DatasetIndexResponse>("/api/datasets/index", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function listDatasets(offset = 0, limit = 25): Promise<DatasetPageResponse> {
  return request<DatasetPageResponse>(`/api/datasets?offset=${offset}&limit=${limit}`);
}

export function getDataset(datasetId: string): Promise<DatasetRecordResponse> {
  return request<DatasetRecordResponse>(`/api/datasets/${encodeURIComponent(datasetId)}`);
}
export function deleteDataset(datasetId: string): Promise<DatasetDeleteResponse> { return request<DatasetDeleteResponse>(`/api/datasets/${encodeURIComponent(datasetId)}`, { method: "DELETE" }); }
export function getDatasetReuseConfig(datasetId: string): Promise<DatasetReuseConfigResponse> { return request<DatasetReuseConfigResponse>(`/api/datasets/${encodeURIComponent(datasetId)}/reuse-config`); }
export function materializeKnownReference(referenceDatasetId: string, currentDatasetId: string): Promise<KnownReferenceResponse> {
  return request<KnownReferenceResponse>(`/api/datasets/${encodeURIComponent(referenceDatasetId)}/known-reference`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ current_dataset_id: currentDatasetId }) });
}
export function startKnownReferenceBuild(referenceDatasetId: string, currentDatasetId: string): Promise<KnownReferenceBuildResponse> {
  return request<KnownReferenceBuildResponse>(`/api/datasets/${encodeURIComponent(referenceDatasetId)}/known-reference/builds`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ current_dataset_id: currentDatasetId }) });
}
export function getKnownReferenceBuild(referenceDatasetId: string, buildId: string): Promise<KnownReferenceBuildResponse> {
  return request<KnownReferenceBuildResponse>(`/api/datasets/${encodeURIComponent(referenceDatasetId)}/known-reference/builds/${encodeURIComponent(buildId)}`);
}

export function prepareDatasetPartition(datasetId: string, payload: PrepareDatasetPartitionRequest): Promise<DatasetPartitionResponse> {
  return request<DatasetPartitionResponse>(`/api/datasets/${encodeURIComponent(datasetId)}/partitions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function validateAnnotationSource(datasetId: string, payload: AnnotationSourceRequest): Promise<AnnotationValidationResponse> {
  return request(`/api/datasets/${encodeURIComponent(datasetId)}/annotation-source/validate`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
}
export function saveAnnotationSource(datasetId: string, payload: AnnotationSourceRequest): Promise<AnnotationValidationResponse> {
  return request(`/api/datasets/${encodeURIComponent(datasetId)}/annotation-source`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
}
export function planCalibrationSplit(datasetId: string, seed: number, topK: number): Promise<CalibrationSplitResponse> {
  return request(`/api/datasets/${encodeURIComponent(datasetId)}/calibration-splits/plan`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ seed, top_k: topK }) });
}
export function buildCalibration(datasetId: string, splitId: string, model: CreateRunRequest["model"]): Promise<CalibrationBuildResponse> {
  return request(`/api/datasets/${encodeURIComponent(datasetId)}/calibration-builds`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ split_id: splitId, model }) });
}
