import { useMemo, useState } from "react";
import { ErrorState } from "../../components/ErrorState";
import { LoadingState } from "../../components/LoadingState";
import { InfoTip } from "../../components/InfoTip";
import type { ModelCatalogResponse, ModelVersionCatalog, PerceptionTask, VerifyModelResponse } from "../../types/api";
import { catalogFamily, modelDraftForFamily, modelDraftForTask, modelDraftForVersion, selectedCatalogVersion, type ModelDraft } from "./workflow";
import { formatModelRiskMethod } from "./modelPresentation";

interface Props {
  catalog: ModelCatalogResponse | null;
  draft: ModelDraft;
  verification?: VerifyModelResponse | null;
  pending: boolean;
  error: string | null;
  onChange: (value: ModelDraft) => void;
  onVerify?: () => void;
  onValidate?: () => void;
  readiness?: unknown;
}

const taskPresentation: Record<PerceptionTask, { icon: string; label: string; description: string }> = {
  detection: { icon: "📦", label: "Phát hiện vật thể", description: "Object Detection" },
  segmentation: { icon: "🎨", label: "Phân đoạn ảnh", description: "Semantic Segmentation" },
  depth: { icon: "📐", label: "Ước lượng độ sâu", description: "Monocular Depth" },
};

function availabilityLabel(version: ModelVersionCatalog) { return version.available ? "Đã hỗ trợ" : "Chưa được Fleet Miner hỗ trợ"; }
function groupLabel(version: ModelVersionCatalog): string {
  if (version.architecture?.trim()) return version.architecture.trim();
  const match = version.label.match(/^(YOLOv?\d+|YOLO\d+|RT-DETRv?\d*|DETR|SegFormer|Depth Anything)/i);
  return match?.[1] ?? "Architecture";
}

export function ModelStep({ catalog, draft, verification = null, pending, error, onChange, onVerify, onValidate }: Props) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<"all" | "supported" | "unsupported">("all");
  const [catalogOpen, setCatalogOpen] = useState(true);
  const set = <K extends keyof ModelDraft>(key: K, value: ModelDraft[K]) => onChange({ ...draft, [key]: value });
  const task = catalog?.tasks.find((item) => item.task === draft.task);
  const family = catalogFamily(catalog, draft.task, draft.modelFamily);
  const version = selectedCatalogVersion(catalog, draft);
  const versions = useMemo(() => family?.versions.filter((item) => {
    const haystack = [item.label, item.version, item.architecture, item.variant, ...(item.aliases ?? [])].filter(Boolean).join(" ").toLowerCase();
    const matchesAvailability = filter === "all" || (filter === "supported" ? item.available : !item.available);
    return matchesAvailability && (!query.trim() || haystack.includes(query.trim().toLowerCase()));
  }) ?? [], [family, filter, query]);
  const grouped = useMemo(() => {
    const map = new Map<string, ModelVersionCatalog[]>();
    for (const item of versions) { const key = groupLabel(item); map.set(key, [...(map.get(key) ?? []), item]); }
    return [...map.entries()];
  }, [versions]);
  const handleVerify = onVerify ?? onValidate ?? (() => undefined);

  return <section className="workflow-panel figma-flow">
    <header className="flow-intro"><h2>Tác vụ &amp; Mô hình</h2><p>Chọn loại bài toán và mô hình perception sử dụng cho lượt chạy.</p></header>
    {!catalog ? <LoadingState label="Đang tải model catalog…" /> : <>
      <section className="figma-card">
        <h3 className="figma-kicker">Tác vụ</h3>
        <div className="option-cards task-cards" role="radiogroup" aria-label="Tác vụ">{catalog.tasks.map((option) => {
          const view = taskPresentation[option.task];
          return <button key={option.task} type="button" role="radio" aria-checked={draft.task === option.task} className={draft.task === option.task ? "selected" : ""} onClick={() => onChange(modelDraftForTask(draft, option.task))}>
            {draft.task === option.task && <span className="option-check" aria-hidden="true">✓</span>}<span className="task-icon" aria-hidden="true">{view.icon}</span><strong>{view.label}</strong><small>{view.description}</small>
          </button>;
        })}</div>
      </section>

      <section className="figma-card">
        <div className="kicker-with-help"><h3 className="figma-kicker">Họ mô hình</h3><InfoTip text="Nhóm kiến trúc. Sau khi chọn họ, bạn sẽ chọn exact architecture từ catalog backend." /></div>
        <div className="option-cards family-cards" role="radiogroup" aria-label="Họ mô hình">{task?.families.map((option) => <button key={option.family} type="button" role="radio" aria-checked={draft.modelFamily === option.family} className={draft.modelFamily === option.family ? "selected" : ""} onClick={() => { onChange(modelDraftForFamily(draft, option.family)); setCatalogOpen(true); }}>
          {draft.modelFamily === option.family && <span className="option-check" aria-hidden="true">✓</span>}<strong>{option.label}</strong><small>{familySubtitle(option.family, draft.task)}</small>
        </button>)}</div>
      </section>

      {family && <section className="figma-card model-catalog-card">
        <div className="catalog-heading"><div className="kicker-with-help"><h3 className="figma-kicker">Model architecture / variant <span className="required-star">*</span></h3><InfoTip text="Chọn architecture cụ thể. Trạng thái hỗ trợ do backend catalog quyết định." /></div>{version && <button className="text-action" type="button" onClick={() => setCatalogOpen((value) => !value)}>{catalogOpen ? "Thu gọn" : "Thay đổi"}</button>}</div>
        {!catalogOpen && version ? <button type="button" className="catalog-selected-trigger" onClick={() => setCatalogOpen(true)}><span><strong>{version.label}</strong><small>{[version.architecture, version.variant].filter(Boolean).join(" · ") || version.version}</small></span><span className={version.available ? "support-pill supported" : "support-pill"}>{availabilityLabel(version)}</span><b aria-hidden="true">▾</b></button> : <>
          <div className="catalog-toolbar"><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Tìm model, ví dụ: 11s, R50, B3, Large..." aria-label="Tìm model" /><div className="filter-chips" role="group" aria-label="Lọc model"><button type="button" className={filter === "all" ? "active" : ""} onClick={() => setFilter("all")}>Tất cả</button><button type="button" className={filter === "supported" ? "active" : ""} onClick={() => setFilter("supported")}>Đã hỗ trợ</button><button type="button" className={filter === "unsupported" ? "active" : ""} onClick={() => setFilter("unsupported")}>Chưa hỗ trợ</button></div></div>
          <div className="catalog-scroll">{grouped.map(([heading, items]) => <div className="catalog-group" key={heading}><div className="catalog-group-title">{heading}</div>{items.map((option) => <VersionRow key={option.version} version={option} selected={version?.version === option.version} onSelect={() => { onChange(modelDraftForVersion(draft, option)); if (option.available) setCatalogOpen(false); }} />)}</div>)}{versions.length === 0 && <p className="catalog-empty">Không có model phù hợp bộ lọc.</p>}</div>
        </>}
      </section>}

      {version && <section className="figma-card model-summary-card">
        <h3 className="figma-kicker">Model</h3>
        <div className="summary-facts"><Fact label="Model" value={version.label} /><Fact label="Family" value={family?.label ?? draft.modelFamily} /><Fact label="Task" value={taskPresentation[draft.task].description} /><Fact label="Application support" value={version.available ? "✓ Đã hỗ trợ" : "Ứng dụng chưa hỗ trợ"} success={version.available} />{version.model_id && <Fact label="Canonical ID" value={version.model_id} mono />}</div>
        {!version.available && <div className="soft-warning"><strong>Fleet Miner hiện chưa có production adapter cho model này.</strong><span>{version.unavailable_reason ?? "Bạn có thể xem cấu hình model, nhưng chưa thể tạo run với architecture này."}</span></div>}
      </section>}

      {version?.available && <section className="figma-card checkpoint-card">
        <div className="catalog-heading"><div className="kicker-with-help"><h3 className="figma-kicker">Checkpoint path <span className="required-star">*</span></h3><InfoTip text={version.checkpoint_help ?? "Nhập checkpoint local tương thích với model đã chọn. Backend sẽ kiểm tra định dạng và identity."} /></div></div>
        <div className="checkpoint-row"><input className="mono" placeholder={version.checkpoint_hint ?? "/workspace/models/model"} value={draft.checkpointRef} onChange={(event) => set("checkpointRef", event.target.value)} /><button className="secondary" disabled={pending || !draft.checkpointRef.trim()} onClick={handleVerify}>{pending ? "Đang kiểm tra…" : verification ? "Kiểm tra lại" : "Kiểm tra model"}</button></div>
        <small className="checkpoint-hint">{version.checkpoint_hint ?? `${version.checkpoint_kind ?? "Checkpoint"}${version.checkpoint_layout ? ` · ${version.checkpoint_layout}` : ""}`}</small>
        <div className="compact-config-row"><label>Device <InfoTip text={"AUTO\nFleet Miner \u01b0u ti\u00ean CUDA khi PyTorch c\u00f3 th\u1ec3 s\u1eed d\u1ee5ng GPU NVIDIA. N\u1ebfu CUDA kh\u00f4ng kh\u1ea3 d\u1ee5ng, \u1ee9ng d\u1ee5ng t\u1ef1 chuy\u1ec3n sang CPU.\n\nCUDA\nB\u1eaft bu\u1ed9c d\u00f9ng GPU NVIDIA. N\u1ebfu m\u00f4i tr\u01b0\u1eddng PyTorch/CUDA ch\u01b0a s\u1eb5n s\u00e0ng, Fleet Miner s\u1ebd b\u00e1o l\u1ed7i thay v\u00ec t\u1ef1 chuy\u1ec3n sang CPU.\n\nCPU\nLu\u00f4n ch\u1ea1y b\u1eb1ng CPU.\n\nMPS\nD\u00e0nh cho m\u00f4i tr\u01b0\u1eddng Apple c\u00f3 h\u1ed7 tr\u1ee3 MPS."} /><select value={draft.device} onChange={(event) => set("device", event.target.value as ModelDraft["device"])}><option>AUTO</option><option>CPU</option><option>CUDA</option><option>MPS</option></select></label>{draft.task === "detection" && <label>Confidence threshold <InfoTip text="Ngưỡng tin cậy tối thiểu để giữ một dự đoán. Ví dụ 0.25: dự đoán có confidence dưới 25% sẽ bị bỏ qua. Giá trị cao hơn sẽ lọc chặt hơn." /><input type="number" min="0" max="1" step="0.05" value={draft.confidenceThreshold} onChange={(event) => set("confidenceThreshold", Number(event.target.value))} /></label>}</div>
        {verification && <VerificationEvidence result={verification} />}
        {!verification && !pending && <p className="unverified-note">Model chưa được xác thực.</p>}
      </section>}

      {version && <section className="figma-card risk-method-card">
        <div className="risk-line"><div className="kicker-with-help"><h3 className="figma-kicker">Model Risk Method</h3><InfoTip text="Fleet Miner chọn Model Risk theo capability đã verify; frontend không tự suy luận từ family." /></div>{verification?.verified && verification.uncertainty_method ? <span className="risk-result"><b>{formatModelRiskMethod(verification.uncertainty_method)}</b><span className="violet-pill">Auto selected</span></span> : <span className="muted-inline">{version.available ? "Chưa xác định — cần kiểm tra model" : "Không khả dụng — architecture chưa được hỗ trợ"}</span>}</div>
        <div className="risk-line calibration-line"><h3 className="figma-kicker">Calibration</h3><span className="muted-inline">{verification?.verified ? (verification.calibration_required ? "Required · backend lifecycle" : "Not required") : "Pending model verification"}</span></div>
      </section>}
    </>}
    {error && <ErrorState message={error} />}
  </section>;
}

function VersionRow({ version, selected, onSelect }: { version: ModelVersionCatalog; selected: boolean; onSelect: () => void }) {
  return <button type="button" className={`catalog-row ${selected ? "selected" : ""}`} onClick={onSelect}><span><strong>{version.label}</strong><small>{[version.architecture, version.variant].filter(Boolean).join(" · ") || version.version}</small></span>{version.available ? <span className="support-pill supported">Đã hỗ trợ</span> : <span className="support-pill">Ứng dụng chưa hỗ trợ</span>}</button>;
}
function Fact({ label, value, mono = false, success = false }: { label: string; value: string; mono?: boolean; success?: boolean }) { return <div><span>{label}</span><strong className={`${mono ? "mono" : ""} ${success ? "success-copy" : ""}`}>{value}</strong></div>; }
function VerificationEvidence({ result }: { result: VerifyModelResponse }) {
  if (!result.verified) return <div className="verify-box blocked"><strong>✕ Model chưa thể sử dụng</strong><span>{result.blocker_reason ?? result.blocker_code ?? "Backend không thể xác thực checkpoint."}</span></div>;
  return <div className="verify-box ready"><strong>✓ Model đã xác thực</strong><span>Checkpoint hợp lệ và có thể sử dụng cho lượt chạy này.</span><div className="verify-facts"><Fact label="Model" value={[result.architecture ?? result.model_id, result.variant].filter(Boolean).join(" · ")} /><Fact label="Checkpoint" value={result.checkpoint_layout === "hf_state_dict_pth" ? "PTH state_dict" : result.checkpoint_layout === "transformers_directory" ? "HF directory" : result.checkpoint_status} /><Fact label="Device" value={deviceLabel(result)} /><Fact label="Model Risk" value={formatModelRiskMethod(result.uncertainty_method)} /></div></div>;
}
function deviceLabel(result: VerifyModelResponse): string {
  const device = (result.resolved_device ?? result.requested_device).toUpperCase();
  return result.requested_device.toUpperCase() === "AUTO" ? `${device} \u00b7 T\u1ef1 \u0111\u1ed9ng` : device;
}
function familySubtitle(family: string, task: PerceptionTask) {
  const name = family.toUpperCase();
  if (task === "detection" && name.includes("YOLO")) return "Hệ sinh thái YOLO · khả năng được xác thực theo từng model";
  if (task === "detection" && name.includes("DETR")) return "Transformer-based detection";
  if (task === "segmentation") return "Semantic segmentation architecture";
  return "Monocular depth architecture";
}
