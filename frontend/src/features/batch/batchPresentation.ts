import type { BatchSummaryResponse, ExportFormat, ExportResponse } from "../../types/api";

export function batchState(summary: BatchSummaryResponse | null): "loading" | "blocked" | "ready" | "locked" {
  if (!summary) return "loading";
  if (summary.status === "LOCKED") return "locked";
  return summary.lockable ? "ready" : "blocked";
}

export function canLock(summary: BatchSummaryResponse | null, stale: boolean, locking: boolean): boolean {
  return Boolean(summary?.status === "DRAFT" && summary.lockable && !stale && !locking);
}

export const formatLabel: Record<string, string> = { CSV: "CSV", JSON: "JSON", JSONL: "JSONL" };

export function exportPreviewNote(format: ExportFormat, visible: boolean): string | null {
  return format === "JSONL" && visible
    ? "Bản xem mẫu được định dạng để dễ đọc. File JSONL tải xuống vẫn giữ chuẩn 1 record trên mỗi dòng."
    : null;
}

export function filterExportsByFormat(exports: readonly ExportResponse[], format: ExportFormat): ExportResponse[] {
  const timestamp = (value: string) => Number.isNaN(Date.parse(value)) ? Number.NEGATIVE_INFINITY : Date.parse(value);
  return [...exports]
    .filter((item) => item.format === format)
    .sort((left, right) => timestamp(right.created_at) - timestamp(left.created_at) || right.export_id.localeCompare(left.export_id));
}

export function formatExportCreatedAt(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "Không rõ thời gian";
  return new Intl.DateTimeFormat("vi-VN", { dateStyle: "short", timeStyle: "medium" }).format(date);
}
