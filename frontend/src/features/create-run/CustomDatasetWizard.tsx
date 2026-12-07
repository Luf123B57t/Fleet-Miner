import { InfoTip } from "../../components/InfoTip";
import type { PerceptionTask } from "../../types/api";
import { autoMapCanonicalManifestHeaders, type DatasetDraft } from "./workflow";

export function CustomDatasetWizard({ draft, task, onChange }: { draft: DatasetDraft; task: PerceptionTask; onChange: (value: DatasetDraft) => void }) {
  const set = <K extends keyof DatasetDraft>(key: K, value: DatasetDraft[K]) => onChange({ ...draft, [key]: value });
  const detectHeaders = async (file: File | undefined) => {
    if (!file) return;
    onChange(autoMapCanonicalManifestHeaders(draft, manifestHeaders(await file.text(), draft.developerSource)));
  };
  const folder = draft.developerSource === "folder";
  return <section className="figma-card source-config-card">
    <div className="form-grid compact-form-grid">
      <label>Tên dataset <span className="required">Bắt buộc</span><input value={draft.datasetName} onChange={(event) => set("datasetName", event.target.value)} /></label>
      <label>Loại nguồn<select value={draft.developerSource} onChange={(event) => set("developerSource", event.target.value as DatasetDraft["developerSource"])}><option value="folder">Image Folder</option><option value="csv">CSV manifest</option><option value="json">JSON manifest</option><option value="jsonl">JSONL manifest</option></select></label>
      <label className="wide"><span className="label-with-help">Dataset root <span className="required">Bắt buộc</span>{folder && <InfoTip topic={task === "detection" ? "detectionFolderStructure" : task === "segmentation" ? "segmentationFolderStructure" : task === "depth" ? "depthFolderStructure" : "datasetFolderStructure"} />}</span><input className="mono" placeholder="/workspace/data/fleet" value={draft.rootPath} onChange={(event) => set("rootPath", event.target.value)} /></label>
      {!folder && <label className="wide">Manifest path <span className="required">Bắt buộc</span><input className="mono" placeholder="frames.jsonl" value={draft.manifestPath} onChange={(event) => set("manifestPath", event.target.value)} /><small>Đường dẫn được tính từ Dataset root.</small></label>}
    </div>
    {!folder && <label className="manifest-upload">Tự nhận diện tên cột<input type="file" accept=".csv,.json,.jsonl,application/json,text/csv,application/x-ndjson" onChange={(event) => void detectHeaders(event.target.files?.[0])} /><small>Tùy chọn; chỉ dùng file cục bộ để điền tên cột, không upload dataset lên frontend.</small></label>}
    <details className="advanced-source-details"><summary>Cấu hình nguồn nâng cao</summary><p className="helper">Chỉ cần chỉnh phần này khi bạn dùng Manifest và tên các cột trong file khác với tên Fleet Miner tự nhận diện.<br /><br />Nếu dùng Folder, phần lớn trường có thể để nguyên.</p><div className="form-grid details-grid">
      <MappingField label="Image URI column" tooltip="Tên cột chứa đường dẫn tới file ảnh.\n\nNếu bạn dùng Folder, Fleet Miner tự tìm ảnh nên thường không cần điền mục này." badge={folder ? "Tự động" : "Bắt buộc"} required={true} disabled={folder} placeholder={folder ? "Tự động nhận diện" : "image_uri"} value={draft.imageUri} onChange={(value) => set("imageUri", value)} />
      <MappingField label="Frame ID column" tooltip="Tên cột dùng để nhận biết từng ảnh hoặc frame.\n\nChỉ điền khi file Manifest của bạn có một cột riêng chứa mã frame." badge="Tùy chọn" value={draft.frameId} onChange={(value) => set("frameId", value)} />
      <MappingField label="Scene ID column" tooltip="Tên cột cho biết những frame nào thuộc cùng một cảnh hoặc cùng một đoạn ghi hình.\n\nCó thể để trống nếu dataset của bạn không có thông tin này." badge="Tùy chọn" value={draft.scene} onChange={(value) => set("scene", value)} />
      <MappingField label="Timestamp column" tooltip="Tên cột chứa thời điểm của frame.\n\nThông tin này giúp Fleet Miner nhận biết thứ tự thời gian và tránh chọn quá nhiều frame quá gần nhau." badge="Tùy chọn" value={draft.timestamp} onChange={(value) => set("timestamp", value)} />
      <MappingField label="Camera Channel column" tooltip="Tên cột cho biết frame đến từ camera hoặc vị trí camera nào.\n\nVí dụ: FRONT, REAR hoặc CAM_FRONT." badge="Tùy chọn" value={draft.cameraChannel} onChange={(value) => set("cameraChannel", value)} />
    </div></details>
  </section>;
}

function MappingField({ label, tooltip, badge, required = false, disabled = false, placeholder, value, onChange }: { label: string; tooltip: string; badge: string; required?: boolean; disabled?: boolean; placeholder?: string; value: string; onChange: (value: string) => void }) {
  return <label><span className="advanced-field-heading"><span>{label}</span><InfoTip text={tooltip} /><span className={required ? "required" : "optional"}>{badge}</span></span><input disabled={disabled} placeholder={placeholder} value={value} onChange={(event) => onChange(event.target.value)} /></label>;
}

function manifestHeaders(contents: string, source: DatasetDraft["developerSource"]): string[] {
  if (source === "csv") return contents.split(/\r?\n/, 1)[0]?.split(",") ?? [];
  try {
    const parsed = source === "jsonl" ? JSON.parse(contents.split(/\r?\n/).find((line) => line.trim()) ?? "{}") : JSON.parse(contents);
    const record = Array.isArray(parsed) ? parsed[0] : parsed;
    return record && typeof record === "object" && !Array.isArray(record) ? Object.keys(record) : [];
  } catch { return []; }
}
