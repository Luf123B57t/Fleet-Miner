import type { RunStatus } from "../types/api";

const labels: Record<RunStatus, string> = {
  created: "Đã tạo",
  queued: "Đang chờ",
  running: "Đang xử lý",
  completed: "Hoàn thành",
  failed: "Thất bại",
};

export function StatusBadge({ status }: { status: RunStatus }) {
  return <span className={`status-badge ${status}`}><span aria-hidden="true">●</span>{labels[status]}</span>;
}
