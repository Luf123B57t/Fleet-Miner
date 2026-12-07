import { useEffect, useState } from "react";
import type { ReviewCandidateDetailResponse, ReviewDecisionState, ReviewSummaryResponse } from "../../types/api";
import { canEdit, decisionLabel, REJECT_REASON_OPTIONS, rejectReasonForRequest, rejectReasonValueFromPersisted, type RejectReasonValue } from "./reviewPresentation";
import { useRole } from "../../contexts/RoleContext";

interface Props {
  detail: ReviewCandidateDetailResponse;
  summary: ReviewSummaryResponse;
  stale: boolean;
  saving: boolean;
  saveError: string | null;
  conflict: boolean;
  locked: boolean;
  onSave: (decision: "PENDING" | "APPROVE" | "REJECT", reason: string | null, note: string | null) => void;
  onReload: () => void;
  onCancelConflict: () => void;
  onAdvance: () => void;
  onDefer: (note: string | null) => void;
}

export function DecisionPanel({ detail, summary, stale, saving, saveError, conflict, locked, onSave, onReload, onCancelConflict, onAdvance, onDefer }: Props) {
  const { role } = useRole();
  const [rejecting, setRejecting] = useState(false);
  const [rejectReasonCode, setRejectReasonCode] = useState<RejectReasonValue>(() => rejectReasonValueFromPersisted(detail.decision.reject_reason).code);
  const [customRejectReason, setCustomRejectReason] = useState(() => rejectReasonValueFromPersisted(detail.decision.reject_reason).custom);
  const [note, setNote] = useState(detail.decision.note ?? "");
  useEffect(() => { const reason = rejectReasonValueFromPersisted(detail.decision.reject_reason); setRejecting(detail.decision.decision === "REJECT"); setRejectReasonCode(reason.code); setCustomRejectReason(reason.custom); setNote(detail.decision.note ?? ""); }, [detail.candidate.frame_id, detail.decision.version, detail.decision.decision, detail.decision.reject_reason, detail.decision.note, detail.decision.updated_at]);
  const editable = canEdit(summary, stale, saving) && !locked;
  const lockedByError = saveError?.includes("batch") ?? false;
  const writable = editable && !lockedByError && role === "reviewer";
  const resolvedRejectReason = rejectReasonForRequest(rejectReasonCode, customRejectReason);
  const rejectValid = resolvedRejectReason !== null && resolvedRejectReason.trim().length > 0 && resolvedRejectReason.trim().length <= 1000;
  const saveReject = () => { if (!rejectValid || !resolvedRejectReason) return; onSave("REJECT", resolvedRejectReason.trim(), note || null); };
  const deferRequiresSave = detail.decision.decision !== "PENDING";
  const defer = () => { if (!deferRequiresSave || !writable) { onAdvance(); return; } onDefer(note || null); };
  return <section className="review-card decision-panel"><p className="review-kicker">Decision</p><h2>{decisionLabel[detail.decision.decision]}</h2><p className="review-muted">Version <span className="mono">{detail.decision.version}</span>{detail.decision.reviewer_id ? ` · ${detail.decision.reviewer_id}` : ""}</p>
    {(locked || lockedByError) && <div className="review-locked">Batch đã khóa. Candidate này chỉ đọc.</div>}
    {role !== "reviewer" && <div className="review-locked">Chỉ Reviewer mới có thể lưu quyết định.</div>}
    {stale && <div className="review-locked">Backend chưa xác nhận trạng thái mới. Tạm khóa ghi.</div>}
    {conflict && <div className="review-conflict"><strong>Quyết định đã được cập nhật ở nơi khác.</strong><div><button className="secondary" onClick={onReload}>Tải phiên bản mới</button><button className="secondary" onClick={onReload}>Hủy thay đổi</button></div></div>}
    <label className="review-field">Ghi chú<textarea value={note} maxLength={4000} disabled={!writable} onChange={(event) => setNote(event.target.value)} /></label>
    {rejecting && <><label className="review-field">Lý do từ chối<select value={rejectReasonCode} disabled={!writable} onChange={(event) => { const next = event.target.value as RejectReasonValue; setRejectReasonCode(next); if (next !== "OTHER") setCustomRejectReason(""); }}><option value="">Chọn lý do</option>{REJECT_REASON_OPTIONS.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}</select><small>Bắt buộc khi từ chối.</small></label>{rejectReasonCode === "OTHER" && <label className="review-field">Mô tả lý do<textarea value={customRejectReason} maxLength={1000} disabled={!writable} placeholder="Nhập lý do cụ thể..." onChange={(event) => setCustomRejectReason(event.target.value)} /><small>{customRejectReason.trim().length}/1000 · bắt buộc khi chọn Khác</small></label>}</>}
    {saveError && <div className="review-save-error" role="alert">{saveError} <button className="secondary" disabled={!writable || (rejecting && !rejectValid)} onClick={() => rejecting ? saveReject() : onSave("APPROVE", null, note || null)}>Thử lại</button></div>}
    <div className="decision-actions"><button className="primary" disabled={!writable} onClick={() => { setRejecting(false); onSave("APPROVE", null, note || null); }}>Chấp nhận</button><button className="danger-button" disabled={!writable || (rejecting && !rejectValid)} onClick={() => { if (!rejecting) setRejecting(true); else saveReject(); }}>{rejecting ? "Lưu từ chối" : "Từ chối"}</button><button className="secondary" disabled={saving} onClick={defer}>{deferRequiresSave && !writable ? "Ảnh tiếp theo" : "Để sau"}</button></div>
    {saving && <p className="review-muted">Đang lưu…</p>}
  </section>;
}
