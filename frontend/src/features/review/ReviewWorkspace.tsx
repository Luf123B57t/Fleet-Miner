import { Fragment, useEffect, useRef, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { ApiClientError } from "../../api/client";
import { getReviewCandidate, getReviewSummary, listReviewCandidates, saveReviewDecision } from "../../api/review";
import { ensureRunBatch } from "../../api/batch";
import { getRun } from "../../api/runs";
import { getDataset } from "../../api/datasets";
import type { ReviewCandidateResponse, ReviewCandidateDetailResponse, ReviewDecisionState, ReviewSummaryResponse, RunResponse } from "../../types/api";
import { formatRunDisplayName, shortCanonicalId } from "../presentation/displayNames";
import { CandidatePreview } from "./CandidatePreview";
import { CandidateQueue } from "./CandidateQueue";
import { DecisionPanel } from "./DecisionPanel";
import { ReviewSummary } from "./ReviewSummary";
import { SelectionExplanation } from "./SelectionExplanation";
import { StrategyComparison } from "./StrategyComparison";

const PAGE_SIZE = 50;
const newKey = () => globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random()}`;
const message = (reason: unknown, fallback: string) => reason instanceof ApiClientError ? reason.message : fallback;

export function ReviewWorkspace({ runId }: { runId: string }) {
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const generation = useRef(0);
  const decisionKey = useRef<string | null>(null);
  const [summary, setSummary] = useState<ReviewSummaryResponse | null>(null);
  const [candidates, setCandidates] = useState<ReviewCandidateResponse[]>([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(Number(params.get("offset") ?? 0) || 0);
  const decision = (params.get("decision") ?? undefined) as ReviewDecisionState | undefined;
  const [selected, setSelected] = useState<ReviewCandidateResponse | null>(null);
  const [detail, setDetail] = useState<ReviewCandidateDetailResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [queueLoading, setQueueLoading] = useState(false);
  const [detailLoading, setDetailLoading] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [stale, setStale] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [queueError, setQueueError] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [conflict, setConflict] = useState(false);
  const [saving, setSaving] = useState(false);
  const [batchId, setBatchId] = useState<string | null>(null);
  const [displayRun, setDisplayRun] = useState<RunResponse | null>(null);
  const [displayDatasetName, setDisplayDatasetName] = useState<string | null>(null);

  const updateQuery = (candidate: ReviewCandidateResponse | null, nextOffset = offset) => {
    const next = new URLSearchParams(params);
    next.set("offset", String(nextOffset));
    if (candidate) { next.set("candidate", candidate.frame_id); next.set("dataset_id", candidate.dataset_id); }
    else { next.delete("candidate"); next.delete("dataset_id"); }
    setParams(next, { replace: true });
  };

  const loadCandidate = async (candidate: ReviewCandidateResponse, requestGeneration = generation.current) => {
    if (requestGeneration !== generation.current) return;
    setSelected(candidate); setDetailLoading(true); setSaveError(null); setConflict(false); updateQuery(candidate);
    try {
      const nextDetail = await getReviewCandidate(runId, candidate.frame_id, candidate.dataset_id);
      if (requestGeneration !== generation.current) return;
      setDetail(nextDetail); setQueueError(null);
    } catch (reason) {
      if (requestGeneration !== generation.current) return;
      if (detail) setStale(true);
      setQueueError(message(reason, "Không thể tải chi tiết candidate từ backend."));
    } finally { if (requestGeneration === generation.current) setDetailLoading(false); }
  };

  const loadPage = async (nextOffset: number, requestGeneration = generation.current, preferredFrame = params.get("candidate"), activeDecision = decision) => {
    if (requestGeneration !== generation.current) return [];
    setQueueLoading(true); setQueueError(null);
    try {
      const page = await listReviewCandidates(runId, nextOffset, PAGE_SIZE, activeDecision);
      if (requestGeneration !== generation.current) return [];
      setCandidates(page.candidates); setTotal(page.total); setOffset(page.offset); updateQuery(null, page.offset);
      const candidate = page.candidates.find((item) => item.frame_id === preferredFrame) ?? page.candidates[0] ?? null;
      if (candidate) await loadCandidate(candidate, requestGeneration);
      else { setSelected(null); setDetail(null); }
      return page.candidates;
    } catch (reason) {
      if (requestGeneration !== generation.current) return [];
      setQueueError(message(reason, "Không thể tải hàng đợi Review từ backend."));
      throw reason;
    } finally { if (requestGeneration === generation.current) setQueueLoading(false); }
  };

  const loadReview = async (requestGeneration: number, preserve = false) => {
    if (!preserve) setLoading(true);
    try {
      const nextSummary = await getReviewSummary(runId);
      if (requestGeneration !== generation.current) return;
      setSummary(nextSummary);
      if (!nextSummary.ready) { setCandidates([]); setTotal(0); setSelected(null); setDetail(null); setLoading(false); setStale(false); return; }
      try { const ensured = await ensureRunBatch(runId); if (requestGeneration === generation.current) setBatchId(ensured.batch_id); }
      catch (reason) { if (requestGeneration === generation.current) setQueueError(message(reason, "Không thể chuẩn bị batch từ backend.")); }
      await loadPage(offset, requestGeneration, params.get("candidate"));
      if (requestGeneration === generation.current) { setError(null); setStale(false); setLoading(false); }
    } catch (reason) {
      if (requestGeneration !== generation.current) return;
      if (preserve && (summary || detail || candidates.length)) { setStale(true); setQueueError(message(reason, "Dữ liệu Review có thể đã cũ.")); }
      else { setError(message(reason, "Không thể tải Review từ backend.")); setLoading(false); }
    }
  };

  useEffect(() => {
    const requestGeneration = generation.current + 1;
    generation.current = requestGeneration;
    decisionKey.current = null;
    setSummary(null); setBatchId(null); setCandidates([]); setTotal(0); setSelected(null); setDetail(null); setError(null); setQueueError(null); setStale(false); setConflict(false); setSaving(false);
    void loadReview(requestGeneration);
    return () => { generation.current += 1; };
    // Route identity is the only lifecycle dependency; query values are read for this generation.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runId]);

  useEffect(() => {
    let active = true;
    setDisplayRun(null); setDisplayDatasetName(null);
    void getRun(runId).then(async (run) => {
      if (!active) return;
      setDisplayRun(run);
      try {
        const dataset = await getDataset(run.dataset_id);
        if (active) setDisplayDatasetName(dataset.name);
      } catch { /* Optional presentation context must not block Review. */ }
    }).catch(() => { /* Canonical ID remains the safe presentation fallback. */ });
    return () => { active = false; };
  }, [runId]);

  const refresh = async () => {
    if (refreshing) return;
    const requestGeneration = generation.current;
    setRefreshing(true);
    try { await loadReview(requestGeneration, true); } finally { setRefreshing(false); }
  };

  const selectCandidate = (candidate: ReviewCandidateResponse) => { void loadCandidate(candidate); };
  const page = async (nextOffset: number) => { await loadPage(nextOffset); };
  const advance = () => {
    if (!selected || saving) return;
    const index = candidates.findIndex((candidate) => candidate.frame_id === selected.frame_id);
    const next = index >= 0 ? candidates[index + 1] : undefined;
    if (next) void loadCandidate(next);
    else if (offset + candidates.length < total) void page(offset + PAGE_SIZE);
  };

  const save = async (decision: "PENDING" | "APPROVE" | "REJECT", rejectReason: string | null, note: string | null) => {
    if (!selected || !detail || saving || stale || !summary?.editable || summary.locked) return;
    if (decision === "REJECT" && (!rejectReason?.trim() || rejectReason.trim().length > 1000)) return;
    const key = decisionKey.current ?? newKey(); decisionKey.current = key;
    setSaving(true); setSaveError(null); setConflict(false);
    try {
      const response = await saveReviewDecision(runId, selected.frame_id, selected.dataset_id, { decision, reject_reason: decision === "REJECT" ? rejectReason?.trim() ?? null : null, note, expected_version: detail.decision.version }, key);
      decisionKey.current = null;
      setDetail((current) => current ? { ...current, decision: response } : current);
      setSaveError(null);
      const currentFrame = selected.frame_id;
      await loadReview(generation.current, true);
      const next = candidates.findIndex((candidate) => candidate.frame_id === currentFrame);
      if (next >= 0 && candidates[next + 1]) await loadCandidate(candidates[next + 1]);
    } catch (reason) {
      if (reason instanceof ApiClientError && reason.status === 409) { decisionKey.current = null; setConflict(true); setSaveError("Quyết định đã được cập nhật ở nơi khác."); }
      else if (reason instanceof ApiClientError && reason.status === 423) { decisionKey.current = null; setSaveError("Candidate thuộc batch đã khóa; chỉ đọc."); }
      else if (reason instanceof ApiClientError && reason.status === 422) { decisionKey.current = null; setSaveError(reason.message); }
      else setSaveError(message(reason, "Lỗi khi lưu quyết định."));
    } finally { setSaving(false); }
  };

  if (loading && !summary) return <section className="review-page"><div className="review-card review-loading">Đang tải Review…</div></section>;
  if (error && !summary) return <section className="review-page"><div className="review-card review-first-error"><h1>Review</h1><p>{error}</p><button className="secondary" onClick={() => void loadReview(generation.current)}>Thử lại</button></div></section>;
  if (!summary) return null;
  const displayName = displayRun ? formatRunDisplayName({ datasetName: displayDatasetName, datasetId: displayRun.dataset_id, modelId: displayRun.model_id, modelVersion: displayRun.model_version, strategy: displayRun.strategy, topK: displayRun.top_k, createdAt: displayRun.created_at }) : shortCanonicalId(runId);
  const reviewHeader = <div><p className="eyebrow">Review</p><h1 className="run-display-name">{displayName || shortCanonicalId(runId)}</h1><p className="review-muted canonical-id" title={runId}>Run ID: {shortCanonicalId(runId)}</p></div>;
  if (!summary.ready) return <section className="review-page"><header className="review-header">{reviewHeader}<button className="secondary" onClick={() => void refresh()} disabled={refreshing}>{refreshing ? "Đang làm mới" : "Làm mới"}</button></header><div className="review-card review-unavailable"><h2>Review chưa sẵn sàng</h2><p>Backend chưa xác nhận queue candidate đã hoàn tất hoặc có dữ liệu được chọn.</p></div></section>;
  return <section className="review-page"><header className="review-header">{reviewHeader}<div className="review-header-actions"><button className="secondary" onClick={() => void refresh()} disabled={refreshing}>{refreshing ? "Đang làm mới" : "Làm mới"}</button><button className="secondary" onClick={() => navigate(`/runs/${encodeURIComponent(runId)}`)}>Run Status</button>{batchId && <button className="primary" onClick={() => navigate(`/runs/${encodeURIComponent(runId)}/batch?batch_id=${encodeURIComponent(batchId)}`)}>Xem tổng quan batch</button>}</div></header>
    <ReviewSummary summary={summary} />{stale && <div className="review-stale" role="status"><strong>Dữ liệu có thể đã cũ</strong><span>Backend chưa xác nhận thay đổi mới. Ghi quyết định đang tạm khóa.</span></div>}
    {queueError && <div className="review-inline-error" role="alert">{queueError}</div>}
    <div className="review-workspace-grid"><CandidateQueue candidates={candidates} selectedFrameId={selected?.frame_id ?? null} offset={offset} total={total} limit={PAGE_SIZE} loading={queueLoading} onSelect={selectCandidate} onPage={(nextOffset) => void page(nextOffset)} /><main className="review-center">{detailLoading && <div className="review-card review-loading">Đang tải chi tiết candidate…</div>}{detail && !detailLoading && <><CandidatePreview runId={runId} detail={detail} stale={stale} /><StrategyComparison runId={runId} visible={detail.candidate.selection_evidence.strategy === "random"} /></>}</main><aside className="review-side">{detail && <><SelectionExplanation detail={detail} /><section className="review-card review-metadata"><p className="review-kicker">Metadata</p><dl><dt>Frame</dt><dd className="mono">{detail.candidate.frame_id}</dd><dt>Dataset</dt><dd className="mono">{detail.candidate.dataset_id}</dd>{Object.entries(detail.metadata).slice(0, 3).map(([key, value]) => <Fragment key={key}><dt>{key}</dt><dd>{String(value)}</dd></Fragment>)}</dl></section><DecisionPanel detail={detail} summary={summary} stale={stale} saving={saving} saveError={saveError} conflict={conflict} locked={summary.locked} onSave={(decision, reason, note) => void save(decision, reason, note)} onReload={() => { setConflict(false); void loadCandidate(selected!); }} onCancelConflict={() => setConflict(false)} onAdvance={advance} onDefer={(note) => void save("PENDING", null, note)} /></>}</aside></div>
  </section>;
}
