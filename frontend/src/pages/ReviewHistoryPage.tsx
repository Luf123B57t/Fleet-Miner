import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { listHistory } from "../api/history";
import { formatRunDisplayName } from "../features/presentation/displayNames";
import { reviewActionLabel, reviewableRuns, reviewHistoryStatus, reviewStatusLabel, type ReviewHistoryStatus } from "../features/review/reviewHistoryPresentation";
import type { PerceptionTask, RunHistoryItem } from "../types/api";

const tasks: PerceptionTask[] = ["detection", "segmentation", "depth"];

export function ReviewHistoryPage() {
  const navigate = useNavigate();
  const [runs, setRuns] = useState<RunHistoryItem[]>([]);
  const [task, setTask] = useState<PerceptionTask | "">("");
  const [status, setStatus] = useState<ReviewHistoryStatus | "">("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    listHistory({ limit: 100 }).then((page) => { if (active) { setRuns(page.runs); setError(null); } })
      .catch((reason: unknown) => active && setError(reason instanceof Error ? reason.message : "Không thể tải lịch sử duyệt."))
      .finally(() => active && setLoading(false));
    return () => { active = false; };
  }, []);

  const rows = reviewableRuns(runs, task, status);
  return <section className="shell-page history-page">
    <div className="page-header"><div><p className="eyebrow">Fleet Miner</p><h1>Duyệt dữ liệu</h1><p className="page-subtitle">Theo dõi các lượt duyệt và tiếp tục xử lý những dữ liệu đang chờ.</p></div><button className="primary history-create-button" onClick={() => navigate("/runs/new")}>+ Tạo lượt chạy mới</button></div>
    <div className="filter-bar"><label>Task<select value={task} onChange={(event) => setTask(event.target.value as PerceptionTask | "")}><option value="">Tất cả</option>{tasks.map((item) => <option key={item} value={item}>{item}</option>)}</select></label><label>Trạng thái duyệt<select value={status} onChange={(event) => setStatus(event.target.value as ReviewHistoryStatus | "")}><option value="">Tất cả</option><option value="not_started">Chưa bắt đầu</option><option value="in_progress">Đang duyệt</option><option value="complete">Hoàn tất</option><option value="locked">Đã khóa</option></select></label></div>
    {loading && <div className="empty-card">Đang tải lịch sử duyệt…</div>}
    {error && <div className="error-card"><p>{error}</p></div>}
    {!loading && !error && rows.length === 0 && <div className="empty-card"><h2>Chưa có dữ liệu để duyệt</h2><p>Các lượt chạy hoàn tất và có frame được chọn sẽ xuất hiện tại đây.</p><button className="secondary" onClick={() => navigate("/runs/new")}>Tạo lượt chạy mới</button></div>}
    {!loading && !error && rows.length > 0 && <div className="history-table-wrap"><table className="history-table"><thead><tr><th>Lượt chạy</th><th>Dataset / Model</th><th>Tiến độ duyệt</th><th>Kết quả</th><th>Batch</th><th>Cập nhật</th><th>Action</th></tr></thead><tbody>{rows.map((row) => <tr key={row.run_id}><td><strong>{formatRunDisplayName({ datasetName: row.dataset_name, datasetId: row.dataset_id, modelId: row.model_id, modelVersion: row.model_version, strategy: row.strategy, topK: row.top_k, createdAt: row.created_at })}</strong></td><td>{row.dataset_name || row.dataset_id}<small>{row.model_id || row.model_family || "—"}</small></td><td>{row.review.reviewed_count} / {row.review.selected_count} đã duyệt<small>{reviewStatusLabel(reviewHistoryStatus(row))}</small></td><td>{row.review.approved_count} duyệt · {row.review.rejected_count} loại<small>{row.review.pending_count} chờ</small></td><td><span className={`status-pill status-${row.review.batch_status?.toLowerCase() || "draft"}`}>{row.review.batch_status || "DRAFT"}</span></td><td>{row.review.review_updated_at ? new Date(row.review.review_updated_at).toLocaleString() : "Chưa có hoạt động"}</td><td className="history-action"><button className="secondary history-open-button" onClick={() => navigate(`/runs/${encodeURIComponent(row.run_id)}/review`)}>{reviewActionLabel(row)}</button></td></tr>)}</tbody></table></div>}
  </section>;
}
