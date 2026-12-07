import { request, requestBlob } from "./client";
import type {
  ReviewArtifactType,
  ReviewCandidateDetailResponse,
  ReviewCandidatePageResponse,
  ReviewDecisionRequest,
  ReviewDecisionResponse,
  ReviewDecisionState,
  ReviewSummaryResponse,
  ComparisonTargetStrategy,
  SelectionComparisonResponse,
} from "../types/api";

function candidatePath(runId: string, frameId: string): string {
  return `/api/runs/${encodeURIComponent(runId)}/review/candidates/${encodeURIComponent(frameId)}`;
}

function withDataset(path: string, datasetId: string): string {
  return `${path}?dataset_id=${encodeURIComponent(datasetId)}`;
}

export function getReviewSummary(runId: string): Promise<ReviewSummaryResponse> {
  return request<ReviewSummaryResponse>(`/api/runs/${encodeURIComponent(runId)}/review`);
}

export function compareRandomSelection(
  runId: string,
  strategy: ComparisonTargetStrategy,
): Promise<SelectionComparisonResponse> {
  return request<SelectionComparisonResponse>(`/api/runs/${encodeURIComponent(runId)}/review/comparisons`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ strategy }),
  });
}

export function listReviewCandidates(runId: string, offset = 0, limit = 50, decision?: ReviewDecisionState): Promise<ReviewCandidatePageResponse> {
  return request<ReviewCandidatePageResponse>(
    `/api/runs/${encodeURIComponent(runId)}/review/candidates?offset=${offset}&limit=${limit}${decision ? `&decision=${decision}` : ""}`,
    undefined,
  );
}

export function getReviewCandidate(runId: string, frameId: string, datasetId: string): Promise<ReviewCandidateDetailResponse> {
  return request<ReviewCandidateDetailResponse>(withDataset(candidatePath(runId, frameId), datasetId));
}

export function fetchReviewArtifact(runId: string, frameId: string, datasetId: string, artifactType: ReviewArtifactType): Promise<Blob> {
  return requestBlob(withDataset(`${candidatePath(runId, frameId)}/artifacts/${artifactType}`, datasetId));
}

export function saveReviewDecision(
  runId: string,
  frameId: string,
  datasetId: string,
  payload: ReviewDecisionRequest,
  idempotencyKey: string,
): Promise<ReviewDecisionResponse> {
  return request<ReviewDecisionResponse>(withDataset(`${candidatePath(runId, frameId)}/decision`, datasetId), {
    method: "PUT",
    headers: { "Content-Type": "application/json", "Idempotency-Key": idempotencyKey },
    body: JSON.stringify(payload),
  });
}
