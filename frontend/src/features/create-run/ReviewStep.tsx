import type { DatasetPartitionResponse, ReadinessCheckStatus, RunPreflightResponse } from "../../types/api";
import type { DatasetDraft, ModelDraft, SelectionDraft } from "./workflow";
import { formatModelRiskMethod } from "./modelPresentation";

interface Props {
  partition: DatasetPartitionResponse;
  datasetDraft: DatasetDraft;
  model: ModelDraft;
  selection: SelectionDraft;
  readiness: RunPreflightResponse | null;
  onEdit: (step: number) => void;
  startFailureRunId: string | null;
  startError: string | null;
  starting: boolean;
  onRetryStart: () => void;
}

export function ReviewStep({ partition, datasetDraft, model, selection, readiness, onEdit, startFailureRunId, startError, starting, onRetryStart }: Props) {
  const effective = readiness?.selection.effective_weights;
  const randomMode = selection.strategy === "random";
  return <section className="workflow-panel figma-flow">
    <header className="flow-intro"><h2>Xác nhận cấu hình</h2><p>Kiểm tra lại cấu hình backend thực sự sẽ sử dụng.</p></header>
    <section className="confirm-grid">
      <Summary title="Model & Model Risk" disabled={Boolean(startFailureRunId)} onEdit={() => onEdit(1)}><Fact label="Task" value={taskLabel(model.task)} /><Fact label="Family" value={readiness?.model.family ?? model.modelFamily} /><Fact label="Model" value={readiness?.model.label ?? model.modelVersion} /><Fact label="Checkpoint" value={model.checkpointRef || "—"} mono /><Fact label="Tương thích" value={readiness?.model.available ? "✓ Đã xác nhận" : "—"} success={readiness?.model.available === true} /><Fact label="Model Risk" value={formatModelRiskMethod(readiness?.model_risk.method)} /><Fact label="Calibration" value={calibrationLabel(readiness)} /></Summary>
      <Summary title="Dataset" disabled={Boolean(startFailureRunId)} onEdit={() => onEdit(2)}><Fact label="Source" value={datasetDraft.mode === "builtin" ? datasetDraft.builtin : datasetDraft.developerSource} /><Fact label="Organisation" value={partition.organization === "MIXED" ? "Mixed" : "Separate"} /><Fact label="Status" value="✓ L/U ready" success /><Fact label="Mining pool (U)" value={`${partition.unlabeled_frame_ids.length.toLocaleString()} frame`} /><Fact label="Calibration subset (L)" value={`${partition.labeled_frame_ids.length.toLocaleString()} frame`} /></Summary>
      <Summary title="Novelty" disabled={Boolean(startFailureRunId)} onEdit={() => onEdit(3)}>{readiness?.novelty.status === "enabled" ? <><div className="summary-status success-copy">✓ Enabled</div><Fact label="Known Reference" value="Backend reference" /></> : <><div className="summary-status muted-inline">— Disabled</div><p className="summary-note">Không có Known Reference hoặc backend không kích hoạt Novelty. Run vẫn có thể hợp lệ.</p></>}</Summary>
      <Summary title="Selection" disabled={Boolean(startFailureRunId)} onEdit={() => onEdit(3)}><Fact label="K" value={String(selection.topK)} mono /><Fact label="Strategy" value={randomMode ? "Random" : selection.strategy} /><Fact label="Seed" value={String(selection.seed)} mono />{randomMode ? <><Fact label="Sampling" value="Uniform · không hoàn lại" /><Fact label="Candidate pool" value={`${partition.unlabeled_frame_ids.length} frame`} /><p className="summary-note">U/N/R chỉ dùng để đánh giá sau lựa chọn.</p></> : <div className="weight-table"><div>Component</div><div>Req</div><div>Eff</div><WeightCell name="U" requested={selection.weights.uncertainty} effective={effective?.uncertainty} /><WeightCell name="N" requested={selection.weights.novelty} effective={effective?.novelty} /><WeightCell name="R" requested={selection.weights.rarity} effective={effective?.rarity} /></div>}</Summary>
    </section>
    <section className={`figma-card readiness-card ${readiness?.ready ? "ready" : "blocked"}`}><div className="readiness-heading"><h3>Kiểm tra sẵn sàng</h3><span className={readiness?.ready ? "ready-pill" : "blocked-pill"}>{readiness?.ready ? "Sẵn sàng tạo lượt chạy" : "Chưa thể tạo lượt chạy"}</span></div>{readiness ? <div className="readiness-checks">{readiness.checks.map((check) => <div key={`${check.code}-${check.status}`} className={`readiness-check ${check.status}`}><span aria-hidden="true">{readinessGlyph(check.status)}</span><div><strong>{check.message ?? check.code}</strong>{check.remediation && <small>{check.remediation}</small>}</div></div>)}</div> : <p className="summary-note">Chưa có kết quả preflight cho cấu hình hiện tại.</p>}</section>
    {startFailureRunId && <section className="figma-card start-retry-card"><h3>Run đã tạo nhưng chưa khởi động</h3><p>Run ID: <span className="mono">{startFailureRunId}</span></p>{startError && <p className="error-copy">{startError}</p>}<button className="secondary" disabled={starting} onClick={onRetryStart}>{starting ? "Đang khởi động" : "Thử khởi động lại"}</button></section>}
  </section>;
}

export function readinessGlyph(status: ReadinessCheckStatus): string {
  if (status === "ready") return "✓";
  if (status === "blocked") return "✕";
  if (status === "pending_build") return "◌";
  return "–";
}

function Summary({ title, onEdit, disabled, children }: { title: string; onEdit: () => void; disabled: boolean; children: React.ReactNode }) { return <section className="figma-card summary-card"><div className="summary-heading"><h3>{title}</h3><button className="text-action" disabled={disabled} onClick={onEdit}>Sửa</button></div><div className="summary-content">{children}</div></section>; }
function Fact({ label, value, mono = false, success = false }: { label: string; value: string; mono?: boolean; success?: boolean }) { return <div className="summary-fact"><span>{label}</span><strong className={`${mono ? "mono" : ""} ${success ? "success-copy" : ""}`}>{value}</strong></div>; }
function WeightCell({ name, requested, effective }: { name: string; requested: number; effective: number | null | undefined }) { return <><div>{name}</div><div className="mono">{requested.toFixed(2)}</div><div className={`mono ${effective === null ? "muted-inline" : "effective-weight"}`}>{effective === null ? "—" : effective === undefined ? "—" : effective.toFixed(3)}</div></>; }
function calibrationLabel(readiness: RunPreflightResponse | null): string { return readiness?.model_risk.calibration_status === "ready" ? "Ready" : readiness?.model_risk.calibration_status === "pending_build" ? "Sẽ tạo calibration khi bắt đầu run" : readiness?.model_risk.calibration_status === "not_required" ? "Không yêu cầu" : readiness?.model_risk.calibration_status === "blocked" ? "Cần chuẩn bị" : readiness?.model_risk.calibration_status ?? "Chưa kiểm tra"; }
function taskLabel(task: ModelDraft["task"]): string { return task === "detection" ? "Object Detection" : task === "segmentation" ? "Semantic Segmentation" : "Monocular Depth"; }
