import { useEffect, useRef, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { ApiClientError } from "../../api/client";
import { createBatchExport, deleteBatchExport, downloadBatchExport, ensureRunBatch, getBatchImageExportLocalJob, listBatchExports, lockBatch, previewBatchExport, startBatchImageExportLocal } from "../../api/batch";
import { getRun } from "../../api/runs";
import { getDataset } from "../../api/datasets";
import type { BatchSummaryResponse, ExportFormat, ExportPreviewResponse, ExportResponse, LocalImageExportJobResponse, RunResponse } from "../../types/api";
import { batchState, canLock, exportPreviewNote, filterExportsByFormat, formatExportCreatedAt } from "./batchPresentation";
import { useRole } from "../../contexts/RoleContext";
import { formatBatchDisplayName, formatRunDisplayName, shortCanonicalId } from "../presentation/displayNames";

const newKey = () => globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random()}`;
const message = (error: unknown, fallback: string) => error instanceof ApiClientError ? error.message : fallback;

export function BatchWorkspace({ runId }: { runId: string }) {
  const { role } = useRole();
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const [summary, setSummary] = useState<BatchSummaryResponse | null>(null);
  const [exports, setExports] = useState<ExportResponse[]>([]);
  const [preview, setPreview] = useState<ExportPreviewResponse | null>(null);
  const [format, setFormat] = useState<ExportFormat>("CSV");
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [locking, setLocking] = useState(false);
  const [creating, setCreating] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState<ExportResponse | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [savingImages, setSavingImages] = useState(false);
  const [imageModal, setImageModal] = useState(false);
  const [destinationRoot, setDestinationRoot] = useState("");
  const [folderName, setFolderName] = useState("");
  const [imageSaved, setImageSaved] = useState<string | null>(null);
  const [imageExportJob, setImageExportJob] = useState<LocalImageExportJobResponse | null>(null);
  const [stale, setStale] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [displayRun, setDisplayRun] = useState<RunResponse | null>(null);
  const [displayDatasetName, setDisplayDatasetName] = useState<string | null>(null);
  const lockKey = useRef<string | null>(null);
  const exportKey = useRef<string | null>(null);
  const imageExportAttempt = useRef(0);

  const load = async (preserve = false) => {
    if (!preserve) setLoading(true);
    try {
      const ensured = await ensureRunBatch(runId);
      setSummary(ensured);
      if (params.get("batch_id") !== ensured.batch_id) { const next = new URLSearchParams(params); next.set("batch_id", ensured.batch_id); setParams(next, { replace: true }); }
      setExports(await listBatchExports(ensured.batch_id));
      setError(null); setStale(false);
    } catch (reason) {
      if (preserve && summary) { setStale(true); setActionError(message(reason, "Dữ liệu batch có thể đã cũ.")); }
      else setError(message(reason, "Không thể tải batch từ backend."));
    } finally { setLoading(false); }
  };

  useEffect(() => { void load(); }, [runId]);
  useEffect(() => () => { imageExportAttempt.current += 1; }, []);

  useEffect(() => {
    let active = true;
    setDisplayRun(null); setDisplayDatasetName(null);
    void getRun(runId).then(async (run) => {
      if (!active) return;
      setDisplayRun(run);
      try {
        const dataset = await getDataset(run.dataset_id);
        if (active) setDisplayDatasetName(dataset.name);
      } catch { /* Optional display context must not block batch access. */ }
    }).catch(() => { /* The batch's canonical IDs remain available. */ });
    return () => { active = false; };
  }, [runId]);

  useEffect(() => {
    if ((!confirming && !deleteTarget && !imageModal) || locking || deleting || savingImages) return;
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      if (confirming) setConfirming(false);
      else if (deleteTarget) setDeleteTarget(null);
      else setImageModal(false);
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [confirming, deleteTarget, deleting, imageModal, locking, savingImages]);

  const refresh = async () => { if (refreshing) return; setRefreshing(true); try { await load(true); } finally { setRefreshing(false); } };
  const doLock = async () => {
    if (!summary || role !== "reviewer" || !canLock(summary, stale, locking)) return;
    const key = lockKey.current ?? newKey(); lockKey.current = key; setLocking(true); setActionError(null);
    try { const locked = await lockBatch(summary.batch_id, summary.revision, key); lockKey.current = null; setSummary(locked); setConfirming(false); setStale(false); }
    catch (reason) { setActionError(message(reason, "Không thể khóa batch.")); }
    finally { setLocking(false); }
  };
  const previewExport = async () => { if (!summary || summary.status !== "LOCKED") return; setActionError(null); try { setPreview(await previewBatchExport(summary.batch_id, format)); } catch (reason) { setActionError(message(reason, "Không thể tải mẫu export.")); } };
  const togglePreview = () => { if (preview) { setPreview(null); return; } void previewExport(); };
  const createExport = async () => { if (!summary || role !== "reviewer" || summary.status !== "LOCKED" || creating) return; const key = exportKey.current ?? newKey(); exportKey.current = key; setCreating(true); setActionError(null); try { const result = await createBatchExport(summary.batch_id, format, key); exportKey.current = null; setExports((current) => [result, ...current.filter((item) => item.export_id !== result.export_id)]); } catch (reason) { setActionError(message(reason, "Không thể tạo file export.")); } finally { setCreating(false); } };
  const download = async (item: ExportResponse) => { try { const blob = await downloadBatchExport(item.batch_id, item.export_id); const href = URL.createObjectURL(blob); const anchor = document.createElement("a"); anchor.href = href; anchor.download = item.filename; anchor.click(); URL.revokeObjectURL(href); } catch (reason) { setActionError(message(reason, "Không thể tải file export.")); } };
  const saveImages = async () => {
    if (!summary || !folderName.trim() || savingImages) return;
    const attempt = imageExportAttempt.current + 1; imageExportAttempt.current = attempt;
    setSavingImages(true); setImageExportJob(null); setActionError(null);
    try {
      let job = await startBatchImageExportLocal(summary.batch_id, destinationRoot.trim(), folderName.trim());
      if (imageExportAttempt.current !== attempt) return;
      setImageExportJob(job);
      while (job.state === "PENDING" || job.state === "RUNNING") {
        await new Promise((resolve) => window.setTimeout(resolve, 300));
        if (imageExportAttempt.current !== attempt) return;
        job = await getBatchImageExportLocalJob(summary.batch_id, job.job_id);
        if (imageExportAttempt.current !== attempt) return;
        setImageExportJob(job);
      }
      const completedDestination = imageExportCompletedDestination(job);
      if (completedDestination) {
        setImageSaved(completedDestination); setImageModal(false); setImageExportJob(null); setSavingImages(false); return;
      }
      setActionError(`${job.error ?? "Không thể lưu ảnh đã chấp nhận."} Thao tác thất bại sau khi xử lý ${job.processed_count} / ${job.total_count} ảnh. Thư mục đích chưa được tạo hoàn chỉnh.`);
    } catch (reason) {
      setActionError(message(reason, "Không thể lưu ảnh đã chấp nhận."));
    } finally {
      if (imageExportAttempt.current === attempt) setSavingImages(false);
    }
  };

  if (loading && !summary) return <section className="batch-page"><div className="batch-card">Đang tải batch…</div></section>;
  if (error && !summary) return <section className="batch-page"><div className="batch-card"><h1>Tổng quan batch</h1><p>{error}</p><button className="secondary" onClick={() => void load()}>Thử lại</button></div></section>;
  if (!summary) return null;
  const state = batchState(summary);
  const runDisplayName = displayRun ? formatRunDisplayName({ datasetName: displayDatasetName, datasetId: displayRun.dataset_id, modelId: displayRun.model_id, modelVersion: displayRun.model_version, strategy: displayRun.strategy, topK: displayRun.top_k, createdAt: displayRun.created_at }) : shortCanonicalId(runId);
  const batchDisplayName = formatBatchDisplayName({ datasetName: displayDatasetName, datasetId: displayRun?.dataset_id, requestedTopK: displayRun?.top_k, approvedCount: summary.approved_count, selectedCount: summary.selected_count, status: summary.status }) || shortCanonicalId(summary.batch_id);
  const visibleExports = filterExportsByFormat(exports, format);
  const deleteExport = async () => {
    if (!deleteTarget || role !== "reviewer" || deleting) return;
    setDeleting(true); setActionError(null);
    try {
      await deleteBatchExport(deleteTarget.batch_id, deleteTarget.export_id);
      setExports((current) => current.filter((item) => item.export_id !== deleteTarget.export_id));
      setDeleteTarget(null);
    } catch (reason) { setActionError(message(reason, "Không thể xóa file export.")); }
    finally { setDeleting(false); }
  };
  return <section className="batch-page"><header className="batch-header"><div><p className="eyebrow">Tổng quan batch</p><h1 className="batch-display-name">{batchDisplayName}</h1><p className="canonical-id" title={summary.batch_id}>Batch ID: {shortCanonicalId(summary.batch_id)}</p><p className="review-muted">Run: {runDisplayName}</p></div><button className="secondary" onClick={() => void refresh()} disabled={refreshing}>{refreshing ? "Đang làm mới" : "Làm mới"}</button></header>
    {stale && <div className="batch-stale">Dữ liệu có thể đã cũ. Ghi và khóa đang tạm dừng.</div>}{role !== "reviewer" && <div className="batch-stale">Chỉ Reviewer mới có thể khóa batch hoặc tạo export.</div>}{actionError && <div className="batch-error">{actionError}</div>}
    <div className="batch-kpis">{[["Selected", summary.selected_count], ["Chấp nhận", summary.approved_count], ["Từ chối", summary.rejected_count], ["Chưa duyệt", summary.pending_count]].map(([label, value]) => <div className="batch-kpi" key={String(label)}><span>{label}</span><strong>{value}</strong></div>)}</div>
    {summary.status === "DRAFT" ? <div className="batch-grid"><section className="batch-card"><h2>Tóm tắt review</h2><p>Revision <span className="mono">{summary.revision}</span></p><p>Trạng thái: <strong>{state === "ready" ? "Sẵn sàng khóa" : "Chưa đủ điều kiện"}</strong></p><button className="secondary" onClick={() => navigate(`/runs/${encodeURIComponent(runId)}/review`)}>← Tiếp tục duyệt</button></section><section className="batch-card"><h2>Điều kiện khóa</h2>{summary.blocking_reasons.length ? <ul>{summary.blocking_reasons.map((item) => <li key={item.code}>{item.message}</li>)}</ul> : <p className="success-text">Không còn blocker.</p>}<button className="primary" disabled={role !== "reviewer" || !canLock(summary, stale, locking)} onClick={() => setConfirming(true)}>{locking ? "Đang khóa…" : "Khóa batch"}</button></section></div> : <section className="batch-card batch-locked-strip"><div><h2>Batch đã khóa</h2><p>Revision {summary.revision} · Khóa lúc {summary.locked_at ? new Date(summary.locked_at).toLocaleString() : "không có dữ liệu"}</p><p>Các quyết định Review hiện ở chế độ chỉ đọc.</p></div><button className="secondary" onClick={() => navigate(`/runs/${encodeURIComponent(runId)}/review`)}>← Xem lại Review</button></section>}
    {summary.status === "LOCKED" && <section className="batch-card export-card">
      <div className="batch-section-heading"><div><h2>Ảnh đã chấp nhận</h2><p>{summary.approved_count} ảnh đã được Reviewer chấp nhận.</p>{imageSaved && <p className="success-text">Đã lưu {summary.approved_count} ảnh<br />{imageSaved}</p>}</div><div className="export-actions"><button className="secondary" disabled={!summary.approved_count} onClick={() => navigate(`/runs/${encodeURIComponent(runId)}/review?decision=APPROVE`)}>Xem {summary.approved_count} ảnh</button><button className="primary" disabled={role !== "reviewer" || !summary.approved_count} onClick={() => { setFolderName(`fleet-approved-${summary.batch_id.slice(-8)}`); setImageModal(true); }}>Lưu {summary.approved_count} ảnh về local</button></div></div>
      <div className="batch-section-heading"><div><h2>Manifest export</h2><p>CSV / JSON / JSONL metadata của các ảnh được chấp nhận.</p></div><div className="format-tabs">{(["CSV", "JSON", "JSONL"] as ExportFormat[]).map((item) => <button key={item} className={format === item ? "selected" : ""} onClick={() => { setFormat(item); setPreview(null); }}>{item}</button>)}</div></div>
      <div className="export-actions"><button className="secondary" onClick={togglePreview}>{preview ? "Ẩn mẫu" : "Xem mẫu"}</button><button className="primary" disabled={role !== "reviewer" || creating} onClick={() => void createExport()}>{creating ? "Đang tạo…" : "Tạo file xuất"}</button></div>
      {preview && <pre className="export-preview">{preview.rendered_preview}</pre>}
      {exportPreviewNote(format, preview !== null) && <p className="export-preview-note">{exportPreviewNote(format, preview !== null)}</p>}
      <div className="export-list">{visibleExports.length ? visibleExports.map((item) => <div className="export-row" key={item.export_id}><div className="export-row-info"><strong title={item.filename}>{item.filename}</strong><span>{item.format} · {item.item_count} items</span><span>Tạo lúc: {formatExportCreatedAt(item.created_at)}</span><span>SHA256: {item.checksum.digest}</span></div><div className="export-row-actions"><button className="secondary" onClick={() => void download(item)}>Tải file</button><button className="danger-button" disabled={role !== "reviewer" || deleting} onClick={() => setDeleteTarget(item)}>{deleting && deleteTarget?.export_id === item.export_id ? "Đang xóa…" : "Xóa file"}</button></div></div>) : <p className="export-empty">Chưa có file {format} đã tạo.</p>}</div>
    </section>}
    {confirming && <div className="modal-backdrop" role="presentation"><div className="confirm-modal batch-lock-modal" role="dialog" aria-modal="true" aria-labelledby="batch-lock-title" aria-describedby="batch-lock-description"><h2 id="batch-lock-title">Khóa batch?</h2><p id="batch-lock-description">Sau khi khóa batch, bạn sẽ không thể thay đổi các quyết định Chấp nhận / Từ chối trong batch.</p><p>Export và Gán nhãn sẽ sử dụng đúng phiên bản batch đã khóa.</p><p>Hành động này không thể hoàn tác trong MVP hiện tại.</p><div><button className="secondary" disabled={locking} onClick={() => setConfirming(false)}>Thoát</button><button className="primary" disabled={locking} onClick={() => void doLock()}>{locking ? "Đang khóa…" : "Khóa Batch"}</button></div></div></div>}
    {deleteTarget && <div className="modal-backdrop" role="presentation"><div className="confirm-modal batch-lock-modal export-delete-modal" role="dialog" aria-modal="true" aria-labelledby="export-delete-title" aria-describedby="export-delete-description"><h2 id="export-delete-title">Xóa file export?</h2><p>Bạn sắp xóa: <strong>{deleteTarget.filename}</strong></p><p>Định dạng: {deleteTarget.format}<br />Tạo lúc: {formatExportCreatedAt(deleteTarget.created_at)}</p><p id="export-delete-description">File này sẽ bị xóa khỏi Fleet Miner và khỏi thư mục export. Batch và các quyết định Review không bị thay đổi.</p><p>Hành động này không thể hoàn tác.</p><div><button className="secondary" disabled={deleting} onClick={() => setDeleteTarget(null)}>Thoát</button><button className="danger-button" disabled={deleting} onClick={() => void deleteExport()}>{deleting ? "Đang xóa…" : "Xóa file"}</button></div></div></div>}
    {imageModal && <ImageExportModal approvedCount={summary.approved_count} destinationRoot={destinationRoot} folderName={folderName} saving={savingImages} job={imageExportJob} onDestinationRootChange={setDestinationRoot} onFolderNameChange={setFolderName} onCancel={() => setImageModal(false)} onSave={() => void saveImages()} />}
  </section>;
}

export function imageExportButtonLabel(job: LocalImageExportJobResponse | null, approvedCount: number): string {
  if (!job || job.state === "FAILED") return `Lưu ${approvedCount} ảnh`;
  if (job.state === "PENDING") return `Chuẩn bị lưu ${job.processed_count} / ${job.total_count}`;
  if (job.processed_count === job.total_count) return `Đang hoàn tất ${job.processed_count} / ${job.total_count} ảnh…`;
  return `Lưu ${job.processed_count} / ${job.total_count} ảnh`;
}

export function imageExportCompletedDestination(job: LocalImageExportJobResponse): string | null {
  return job.state === "COMPLETED" ? job.destination : null;
}

export function ImageExportModal({ approvedCount, destinationRoot, folderName, saving, job, onDestinationRootChange, onFolderNameChange, onCancel, onSave }: { approvedCount: number; destinationRoot: string; folderName: string; saving: boolean; job: LocalImageExportJobResponse | null; onDestinationRootChange: (value: string) => void; onFolderNameChange: (value: string) => void; onCancel: () => void; onSave: () => void }) {
  return <div className="modal-backdrop" role="presentation"><div className="confirm-modal image-export-modal" role="dialog" aria-modal="true"><h2>Lưu ảnh đã chấp nhận</h2><p>Số ảnh: {approvedCount}</p>{saving && job && <p className="image-export-progress">Đã xử lý {job.processed_count} / {job.total_count} ảnh</p>}<label>Thư mục đích<input className="mono" disabled={saving} placeholder="Tự động: thư mục cha của Fleet Miner" value={destinationRoot} onChange={(event) => onDestinationRootChange(event.target.value)} /></label><p className="review-muted">Để trống để lưu vào thư mục cha của Fleet Miner.</p><label>Tên thư mục<input disabled={saving} value={folderName} onChange={(event) => onFolderNameChange(event.target.value)} /></label><div className="image-export-modal-actions"><button className="secondary" disabled={saving} onClick={onCancel}>Hủy</button><button className="primary" disabled={saving || !folderName.trim()} onClick={onSave}>{imageExportButtonLabel(job, approvedCount)}</button></div></div></div>;
}
