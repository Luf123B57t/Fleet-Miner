import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { listHistory } from "../api/history";
import type { PerceptionTask, RunHistoryItem, RunStatus } from "../types/api";
import { formatRunDisplayName, shortCanonicalId } from "../features/presentation/displayNames";

const statuses: RunStatus[] = ["created", "queued", "running", "completed", "failed"];
const tasks: PerceptionTask[] = ["detection", "segmentation", "depth"];

export function HistoryPage() {
  const navigate = useNavigate();
  const [rows, setRows] = useState<RunHistoryItem[]>([]);
  const [offset, setOffset] = useState(0);
  const [total, setTotal] = useState(0);
  const [status, setStatus] = useState<RunStatus | "">("");
  const [task, setTask] = useState<PerceptionTask | "">("");
  const [loading, setLoading] = useState(true);
  const [stale, setStale] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [reloadNonce, setReloadNonce] = useState(0);
  const limit = 25;

  useEffect(() => {
    let active = true;
    setLoading(true);
    listHistory({ offset, limit, status: status || undefined, task: task || undefined })
      .then((response) => {
        if (!active) return;
        setRows(response.runs);
        setTotal(response.total);
        setStale(false);
        setError(null);
      })
      .catch((reason: unknown) => {
        if (!active) return;
        setError(reason instanceof Error ? reason.message : "Không thể tải lịch sử lượt chạy.");
        setStale(rows.length > 0);
      })
      .finally(() => active && setLoading(false));
    return () => { active = false; };
  }, [offset, status, task, reloadNonce]);

  const changeStatus = (value: RunStatus | "") => { setOffset(0); setStatus(value); };
  const changeTask = (value: PerceptionTask | "") => { setOffset(0); setTask(value); };

  return <section className="shell-page history-page">
    <div className="page-header"><div><p className="eyebrow">Fleet Miner</p><h1>Lịch sử lượt chạy</h1><p className="page-subtitle">Mở lại các lượt chạy đã được lưu trên máy chủ.</p></div><button className="primary history-create-button" onClick={() => navigate("/runs/new")}>+ Tạo lượt chạy mới</button></div>
    <div className="filter-bar">
      <label>Trạng thái<select value={status} onChange={(event) => changeStatus(event.target.value as RunStatus | "")}><option value="">Tất cả</option>{statuses.map((item) => <option key={item} value={item}>{item}</option>)}</select></label>
      <label>Task<select value={task} onChange={(event) => changeTask(event.target.value as PerceptionTask | "")}><option value="">Tất cả</option>{tasks.map((item) => <option key={item} value={item}>{item}</option>)}</select></label>
    </div>
    {loading && rows.length === 0 && <div className="empty-card">Đang tải lịch sử…</div>}
    {error && <div className="error-card"><p>{error}</p>{stale && <small>Dữ liệu có thể đã cũ.</small>}<button className="secondary" onClick={() => setReloadNonce((value) => value + 1)}>Thử lại</button></div>}
    {!loading && !error && rows.length === 0 && <div className="empty-card"><h2>Chưa có lượt chạy</h2><p>Fleet Miner chưa lưu lượt chạy nào.</p><button className="secondary" onClick={() => navigate("/runs/new")}>Tạo lượt chạy mới</button></div>}
    {rows.length > 0 && <>
      <div className="history-table-wrap"><table className="history-table"><thead><tr><th>Lượt chạy</th><th>Dataset</th><th>Model</th><th>Trạng thái</th><th>Review / Batch</th><th>Action</th></tr></thead><tbody>{rows.map((row) => <tr key={row.run_id}><td><strong className="run-display-name" title={formatRunDisplayName({ datasetName: row.dataset_name, datasetId: row.dataset_id, modelId: row.model_id, modelFamily: row.model_family, modelVersion: row.model_version, strategy: row.strategy, topK: row.top_k, createdAt: row.created_at })}>{formatRunDisplayName({ datasetName: row.dataset_name, datasetId: row.dataset_id, modelId: row.model_id, modelFamily: row.model_family, modelVersion: row.model_version, strategy: row.strategy, topK: row.top_k, createdAt: row.created_at }) || shortCanonicalId(row.run_id)}</strong><small className="canonical-id" title={row.run_id}>ID: {shortCanonicalId(row.run_id)}</small></td><td>{row.dataset_name || row.dataset_id}<small>{row.dataset_id}</small></td><td>{row.model_id || row.model_family || "—"}<small>{row.model_version || "—"}{row.top_k == null ? "" : ` · K=${row.top_k}`}</small></td><td><span className={`status-pill status-${row.status}`}>{row.status}</span><small>{row.current_stage || "terminal / chưa bắt đầu"}</small></td><td><small>{row.review.available ? (row.review.ready ? "Review sẵn sàng" : "Review chưa sẵn sàng") : "Review chưa khả dụng"}</small><small>{row.review.batch_id ? `Batch ${row.review.batch_status}` : "Chưa có batch"}</small></td><td className="history-action"><button className="secondary history-open-button" onClick={() => navigate(`/runs/${encodeURIComponent(row.run_id)}`)}>Mở <span aria-hidden="true">→</span></button></td></tr>)}</tbody></table></div>
      <div className="pagination"><button className="secondary" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - limit))}>Trước</button><span>{offset + 1}–{Math.min(offset + limit, total)} / {total}</span><button className="secondary" disabled={offset + limit >= total} onClick={() => setOffset(offset + limit)}>Sau</button></div>
    </>}
  </section>;
}
