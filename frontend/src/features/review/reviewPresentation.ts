import type { ReviewCandidateDetailResponse, ReviewDecisionState, ReviewSummaryResponse } from "../../types/api";

export const decisionLabel: Record<ReviewDecisionState, string> = {
  PENDING: "Chưa duyệt",
  APPROVE: "Chấp nhận",
  REJECT: "Từ chối",
};

export const REJECT_REASON_OPTIONS = [
  { value: "DUPLICATE", label: "Ảnh trùng hoặc gần trùng" },
  { value: "LOW_QUALITY", label: "Chất lượng ảnh không đủ để gán nhãn" },
  { value: "CORRUPTED", label: "Ảnh/file bị lỗi hoặc không đọc được" },
  { value: "OUT_OF_SCOPE", label: "Không thuộc phạm vi dữ liệu cần thu thập" },
  { value: "INVALID_METADATA", label: "Thông tin nguồn / metadata không phù hợp" },
  { value: "DATA_POLICY", label: "Không phù hợp chính sách sử dụng dữ liệu" },
  { value: "OTHER", label: "Khác" },
] as const;

export type RejectReasonValue = "" | (typeof REJECT_REASON_OPTIONS)[number]["value"];

export function rejectReasonValueFromPersisted(reason: string | null): { code: RejectReasonValue; custom: string } {
  const persisted = reason?.trim() ?? "";
  if (!persisted) return { code: "", custom: "" };
  const preset = REJECT_REASON_OPTIONS.find((option) => option.label === persisted);
  return preset ? { code: preset.value, custom: "" } : { code: "OTHER", custom: persisted };
}

export function rejectReasonForRequest(code: RejectReasonValue, custom: string): string | null {
  if (!code) return null;
  if (code === "OTHER") return custom.trim() || null;
  return REJECT_REASON_OPTIONS.find((option) => option.value === code)?.label ?? null;
}

export function numberValue(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function nestedNumber(source: Record<string, unknown>, key: string, nested = "normalized"): number | null {
  const value = source[key];
  if (typeof value === "number") return numberValue(value);
  if (typeof value === "object" && value !== null && nested in value) {
    return numberValue((value as Record<string, unknown>)[nested]);
  }
  return null;
}

export function scoreTo100(value: number | null): number | null {
  return value === null || !Number.isFinite(value) ? null : Math.round(Math.min(1, Math.max(0, value)) * 100);
}

export function scoreLevel(value: number | null): string {
  const score = scoreTo100(value);
  if (score === null) return "";
  if (score <= 32) return "Thấp";
  if (score <= 66) return "Trung bình";
  if (score <= 84) return "Cao";
  return "Rất cao";
}

export const PRESELECTION_RANK_HELPER = "Thứ hạng của frame trước các bước loại ảnh gần trùng, temporal, đa dạng và quota. Các lượt chạy cũ tạo trước khi Fleet Miner lưu thông tin này sẽ không có giá trị.";

export function preselectionRankLabel(rank: number | null, poolSize: number | null): string {
  if (rank === null) return "Run cũ · chưa lưu thứ hạng";
  return poolSize === null ? `#${rank}` : `#${rank} / ${poolSize}`;
}

export function selectionRouteLabel(route: string | null): string {
  switch (route) {
    case "HYBRID_RARE_CASE_RESCUE": return "Rare-case";
    case "UNCERTAINTY_RARE_CASE_RESCUE": return "Rare-case";
    case "UNCERTAINTY_MODEL_RISK_PLUS_RARE_CASE": return "Model Risk + Rare-case";
    case "UNCERTAINTY_MODEL_RISK": return "Model Risk";
    case "HYBRID_CANONICAL": return "Hybrid U/N/R";
    case "RANDOM_UNIFORM": return "Random";
    default: return "Tín hiệu đã lưu";
  }
}

export function quotaLabel(classQuota: boolean, clusterQuota: boolean): string {
  if (classQuota && clusterQuota) return "Class + nhóm";
  if (classQuota) return "Ưu tiên theo class";
  if (clusterQuota) return "Ưu tiên theo nhóm";
  return "Không boost";
}

export function temporalLabel(status: string | null): string {
  if (status === "PASSED") return "✓ Qua";
  if (status === null) return "Không áp dụng";
  return status === "SUPPRESSED" ? "Không qua" : "Không áp dụng";
}

export function duplicateLabel(status: string | null, fallbackReason: string | null = null): string {
  if (fallbackReason === "FIXED_K_RELAXED_COSINE_DEDUP") return "⚠ Được giữ để đủ K";
  return status === "UNIQUE" ? "✓ Qua" : status === null ? "Không có dữ liệu" : status;
}

export function predictionInstances(detail: ReviewCandidateDetailResponse): Record<string, unknown>[] {
  const value = detail.prediction.instances;
  return Array.isArray(value) ? value.filter((item): item is Record<string, unknown> => typeof item === "object" && item !== null) : [];
}

export function canEdit(summary: ReviewSummaryResponse | null, stale: boolean, saving: boolean): boolean {
  return Boolean(summary?.editable && !summary.locked && !stale && !saving);
}

export function nextCandidateIndex<T extends { decision: ReviewDecisionState }>(items: T[], current: number, direction: -1 | 1): number | null {
  const next = current + direction;
  return next >= 0 && next < items.length ? next : null;
}
