import type { DatasetIndexResponse, DatasetPartitionResponse, DatasetRecordResponse, PerceptionTask } from "../../types/api";
import { CompatibilityCard } from "../../components/CompatibilityCard";
import { ErrorState } from "../../components/ErrorState";
import { LoadingState } from "../../components/LoadingState";
import { InfoTip } from "../../components/InfoTip";
import { taskCapabilitiesLabel, type DatasetDraft } from "./workflow";
import { CustomDatasetWizard } from "./CustomDatasetWizard";

interface Props {
  draft: DatasetDraft;
  task: PerceptionTask;
  onChange: (value: DatasetDraft) => void;
  result: DatasetIndexResponse | null;
  savedDataset: DatasetRecordResponse | null;
  partition: DatasetPartitionResponse | null;
  pending: boolean;
  partitionPending: boolean;
  error: string | null;
  partitionError: string | null;
  onValidate: () => void;
  onPreparePartition: () => void;
}

const builtins = [
  { id: "nuScenes" as const, icon: "🚗", subtitle: "Multi-camera driving dataset" },
  { id: "Waymo Open" as const, icon: "🛣️", subtitle: "Autonomous driving dataset" },
  { id: "BDD100K" as const, icon: "🌆", subtitle: "Driving video & image dataset" },
];

export function DatasetStep({ draft, task, onChange, result, savedDataset, partition, pending, partitionPending, error, partitionError, onValidate, onPreparePartition }: Props) {
  const set = <K extends keyof DatasetDraft>(key: K, value: DatasetDraft[K]) => onChange({ ...draft, [key]: value });
  const customFolder = draft.mode === "developer" && draft.developerSource === "folder";
  const datasetId = result?.dataset_id ?? savedDataset?.dataset_id ?? null;
  const frameCount = result?.valid_frame_count ?? savedDataset?.frame_count ?? null;
  const canPrepare = Boolean(datasetId && (savedDataset ? savedDataset.frame_count > 0 : result?.core_compatible) && (draft.organization === "MIXED" || draft.labeledSourceDatasetId.trim()));
  return <section className="workflow-panel figma-flow">
    <header className="flow-intro"><h2>Dữ liệu</h2><p>Chọn nguồn dữ liệu và cấu hình tập labeled dùng cho calibration.</p></header>

    <fieldset className="figma-card" disabled={Boolean(savedDataset)}>
      <h3 className="figma-kicker">Định dạng nguồn dữ liệu</h3>
      <div className="source-group-label">Built-in</div>
      <div className="source-cards builtin-source-cards" role="radiogroup" aria-label="Nguồn dữ liệu built-in">{builtins.map((source) => <SourceCard key={source.id} icon={source.icon} title={source.id} subtitle={source.subtitle} selected={draft.mode === "builtin" && draft.builtin === source.id} onClick={() => onChange({ ...draft, mode: "builtin", builtin: source.id })} />)}</div>
      <div className="source-group-label">Advanced</div>
      <div className="source-cards advanced-source-cards" role="radiogroup" aria-label="Nguồn dữ liệu nâng cao"><SourceCard icon="📁" title="Folder" subtitle="Thư mục ảnh / frame" selected={draft.mode === "developer" && draft.developerSource === "folder"} onClick={() => onChange({ ...draft, mode: "developer", developerSource: "folder" })} /><SourceCard icon="📄" title="Manifest" subtitle="Danh sách frame + metadata" selected={draft.mode === "developer" && draft.developerSource !== "folder"} onClick={() => onChange({ ...draft, mode: "developer", developerSource: "jsonl" })} /></div>
    </fieldset>

    <fieldset disabled={Boolean(savedDataset)}>{draft.mode === "builtin" ? <section className="figma-card source-config-card"><label className="wide">Dataset root <span className="required">Bắt buộc</span><input className="mono" placeholder="/workspace/data/dataset" value={draft.rootPath} onChange={(event) => set("rootPath", event.target.value)} /><small>Đường dẫn phải được Fleet Miner backend truy cập.</small></label></section> : <CustomDatasetWizard draft={draft} task={task} onChange={onChange} />}</fieldset>

    <section className="figma-card organization-card">
      <h3 className="figma-kicker">Dữ liệu đã gán nhãn được tổ chức như thế nào?</h3>
      <div className="organization-options"><OrganizationOption selected={draft.organization === "MIXED"} title="Trộn trong cùng dataset" description="Ảnh đã có nhãn và ảnh chưa gán nhãn nằm trong cùng nguồn. Backend resolver phân loại VALID → L và MISSING → U." onClick={() => set("organization", "MIXED")} /><OrganizationOption selected={draft.organization === "SEPARATE"} title="Tách riêng Labeled và Unlabeled" description="Current Fleet là U; dataset có nhãn riêng được dùng cho L/calibration." onClick={() => set("organization", "SEPARATE")} /></div>
      {draft.organization === "SEPARATE" && <div className="separate-datasets"><div className="sub-card"><strong>Current Fleet / Unlabeled Pool</strong><span>{datasetId ?? "Xác nhận dataset hiện tại để tạo U."}</span></div><div className="sub-card labeled"><div className="sub-card-title"><span className="label-with-help"><strong>Labeled Calibration Data</strong><InfoTip text="Tập labeled này được dùng để chuẩn bị Model Risk calibration và không thuộc mining candidates." /></span><span className="required-pill">Required</span></div><label>Dataset ID đã index<input className="mono" value={draft.labeledSourceDatasetId} onChange={(event) => set("labeledSourceDatasetId", event.target.value)} placeholder="dataset_id của nguồn L" /><small>Nguồn L riêng; không tham gia mining.</small></label></div></div>}
      {customFolder && draft.organization === "MIXED" && <p className="helper">Với dữ liệu trộn, Fleet Miner đọc ảnh từ <code>images/</code> và Ground Truth tương ứng từ <code>labels/</code>. Xem (?) tại Dataset root để biết cấu trúc và định dạng hỗ trợ.</p>}
    </section>

    <section className="dataset-actions-row"><div><strong>{savedDataset ? "Xác nhận dataset đã lưu" : "Kiểm tra dữ liệu trước khi tạo partition"}</strong><span>{savedDataset ? "Dùng lại index đã lưu; không tạo lại FrameRecord." : "Index và compatibility dùng frame thực từ backend."}</span></div><button className="secondary" disabled={pending || (!savedDataset && !draft.rootPath.trim())} onClick={onValidate}>{pending ? (savedDataset ? "Đang xác nhận…" : "Đang kiểm tra…") : (savedDataset ? "Xác nhận dataset đã lưu" : "Kiểm tra dữ liệu")}</button></section>
    {pending && <LoadingState label={savedDataset ? "Đang đọc index đã lưu…" : "Đang index và kiểm tra dữ liệu frame…"} />}{error && <ErrorState message={error} />}

    {result && <section className="dataset-validation-results"><div className="metric-row"><Metric label="Tổng frame" value={result.total_frame_count} /><Metric label="Frame hợp lệ" value={result.valid_frame_count} /><Metric label="Frame không hợp lệ" value={result.invalid_frame_count} /></div><CompatibilityCard result={result} /></section>}
    {savedDataset && <section className="dataset-validation-results"><div className="metric-row"><Metric label="Tổng frame" value={savedDataset.frame_count} /><Metric label="Dataset ID" value={savedDataset.dataset_id} /><Metric label="Ground truth" value={savedDataset.ground_truth_available ? "Có" : "Chưa có"} /></div><p className="helper">Dataset đã index · {taskCapabilitiesLabel(savedDataset.task_capabilities)}</p></section>}

    {datasetId && <section className="figma-card partition-card"><div className="partition-heading"><div><h3>Chuẩn bị L/U</h3><p>MIXED phân giải một nguồn; SEPARATE dùng current fleet cho U và dataset có nhãn riêng cho L.</p></div><span className="violet-pill">Backend-owned</span></div><div className="partition-action"><span>{partition ? `Partition ${partition.partition_id}` : "Backend sẽ resolve annotation và fail-closed khi dữ liệu không hợp lệ."}</span><button className="secondary" disabled={!canPrepare || partitionPending} onClick={onPreparePartition}>{partitionPending ? "Đang chuẩn bị L/U" : "Chuẩn bị L/U"}</button></div>{partitionError && <ErrorState message={partitionError} />}{partition && <div className="partition-ready"><span className="ready-icon">✓</span><div><strong>L/U đã sẵn sàng</strong><span>L: {partition.labeled_frame_ids.length.toLocaleString()} frame · U: {partition.unlabeled_frame_ids.length.toLocaleString()} frame</span><small>L không đi vào mining; Final-K chỉ lấy từ U.</small></div></div>}</section>}
  </section>;
}

function SourceCard({ icon, title, subtitle, selected, onClick }: { icon: string; title: string; subtitle: string; selected: boolean; onClick: () => void }) { return <button type="button" className={selected ? "selected" : ""} onClick={onClick}>{selected && <span className="option-check" aria-hidden="true">✓</span>}<span className="source-icon" aria-hidden="true">{icon}</span><strong>{title}</strong><small>{subtitle}</small></button>; }
function OrganizationOption({ selected, title, description, onClick }: { selected: boolean; title: string; description: string; onClick: () => void }) { return <button type="button" className={selected ? "selected" : ""} onClick={onClick}><span className="radio-dot" aria-hidden="true"><i /></span><span><strong>{title}</strong><small>{description}</small></span></button>; }
function Metric({ label, value }: { label: string; value: number | string }) { return <div className="metric"><span>{label}</span><strong>{typeof value === "number" ? value.toLocaleString() : value}</strong></div>; }
