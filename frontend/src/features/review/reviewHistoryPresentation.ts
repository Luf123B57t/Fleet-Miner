import type { PerceptionTask, RunHistoryItem } from "../../types/api";

export type ReviewHistoryStatus = "not_started" | "in_progress" | "complete" | "locked";

export function reviewHistoryStatus(row: RunHistoryItem): ReviewHistoryStatus {
  if (row.review.batch_status === "LOCKED") return "locked";
  if (row.review.reviewed_count === 0) return "not_started";
  return row.review.reviewed_count === row.review.selected_count ? "complete" : "in_progress";
}

export function reviewStatusLabel(status: ReviewHistoryStatus): string {
  return { not_started: "Chưa bắt đầu", in_progress: "Đang duyệt", complete: "Hoàn tất", locked: "Đã khóa" }[status];
}

export function reviewActionLabel(row: RunHistoryItem): string {
  if (row.review.batch_status === "LOCKED") return "Xem lại →";
  return row.review.reviewed_count === 0 ? "Bắt đầu duyệt →" : "Tiếp tục duyệt →";
}

export function reviewableRuns(rows: readonly RunHistoryItem[], task: PerceptionTask | "", status: ReviewHistoryStatus | ""): RunHistoryItem[] {
  return rows.filter((row) => row.review.available && (!task || row.task === task) && (!status || reviewHistoryStatus(row) === status));
}
