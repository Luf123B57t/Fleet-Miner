import { useEffect, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { deleteDataset, getDataset, listDatasets } from "../api/datasets";
import { useRole } from "../contexts/RoleContext";
import { taskCapabilitiesLabel } from "../features/create-run/workflow";
import type { DatasetRecordResponse } from "../types/api";

export function DatasetsPage() {
  const { role } = useRole();
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const selectedId = params.get("dataset_id");
  const [rows, setRows] = useState<DatasetRecordResponse[]>([]);
  const [selected, setSelected] = useState<DatasetRecordResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [reloadNonce, setReloadNonce] = useState(0);
  const remove = async () => { if (!selected || deleting) return; setDeleting(true); setActionError(null); try { await deleteDataset(selected.dataset_id); setConfirmDelete(false); setSelected(null); setParams({}); setReloadNonce((value) => value + 1); } catch (reason) { setConfirmDelete(false); setActionError(reason instanceof Error ? reason.message : "Không thể xóa dataset."); } finally { setDeleting(false); } };

  useEffect(() => {
    let active = true;
    setLoading(true);
    listDatasets().then((response) => {
      if (!active) return;
      setRows(response.datasets);
      setLoadError(null);
    }).catch((reason: unknown) => active && setLoadError(reason instanceof Error ? reason.message : "Không thể tải dữ liệu."))
      .finally(() => active && setLoading(false));
    return () => { active = false; };
  }, [reloadNonce]);

  useEffect(() => {
    if (!selectedId) { setSelected(null); return; }
    let active = true;
    setActionError(null); setDetailError(null);
    getDataset(selectedId).then((record) => active && setSelected(record)).catch((reason: unknown) => active && setDetailError(reason instanceof Error ? reason.message : "Không thể tải dataset."));
    return () => { active = false; };
  }, [selectedId]);

  return <section className="shell-page datasets-page">
    <div className="page-header"><div><p className="eyebrow">Fleet Miner</p><h1>Datasets</h1><p className="page-subtitle">Các dataset đã được lưu và index trên máy chủ.</p></div><button className="primary" onClick={() => navigate("/runs/new")}>Thêm / index dữ liệu</button></div>
    {loading && rows.length === 0 && <div className="empty-card">Đang tải datasets…</div>}
    {loadError && <div className="error-card"><p>{loadError}</p><button className="secondary" onClick={() => setReloadNonce((value) => value + 1)}>Thử lại</button></div>}
    {!loading && !loadError && rows.length === 0 && <div className="empty-card"><h2>Chưa có dataset</h2><p>Index một dataset thật để bắt đầu.</p><button className="secondary" onClick={() => navigate("/runs/new")}>Index dữ liệu</button></div>}
    {rows.length > 0 && <div className="dataset-layout"><div className="dataset-list">{rows.map((row) => <button key={row.dataset_id} className={`dataset-row ${row.dataset_id === selectedId ? "selected" : ""}`} onClick={() => setParams({ dataset_id: row.dataset_id })}><strong>{row.name}</strong><small>{row.dataset_id}</small><span>{row.frame_count} frame · {row.source_type || "unknown source"}</span></button>)}</div>{selected && <article className="dataset-detail"><p className="eyebrow">Dataset detail</p><h2>{selected.name}</h2><dl><dt>Dataset ID</dt><dd className="mono">{selected.dataset_id}</dd><dt>Source</dt><dd>{selected.source_descriptor}</dd><dt>Frames</dt><dd>{selected.frame_count}</dd><dt>Task capabilities</dt><dd>{taskCapabilitiesLabel(selected.task_capabilities)}</dd><dt>Ground truth</dt><dd>{selected.ground_truth_available ? "Có" : "Không"}</dd><dt>Cập nhật</dt><dd>{new Date(selected.updated_at).toLocaleString()}</dd></dl>{detailError && <div className="error-card"><p>{detailError}</p></div>}{actionError && <div className="error-card"><p>{actionError}</p></div>}<div className="dataset-actions"><button className="primary" onClick={() => navigate(`/runs/new?dataset_id=${encodeURIComponent(selected.dataset_id)}`)}>Tạo lượt chạy</button>{role === "engineer" && <button className="danger-button" onClick={() => setConfirmDelete(true)}>Xóa dataset</button>}</div></article>}</div>}
    {confirmDelete && selected && <div className="modal-backdrop" role="presentation"><div className="confirm-modal" role="dialog" aria-modal="true"><h2>Xóa dataset “{selected.name}”?</h2><p>Fleet Miner chỉ xóa index và metadata nội bộ. Ảnh và label gốc trên máy sẽ không bị xóa.</p><div><button className="secondary" disabled={deleting} onClick={() => setConfirmDelete(false)}>Hủy</button><button className="danger-button" disabled={deleting} onClick={() => void remove()}>{deleting ? "Đang xóa…" : "Xóa dataset"}</button></div></div></div>}
  </section>;
}
