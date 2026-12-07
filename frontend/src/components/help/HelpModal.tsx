import { useEffect, useRef } from "react";
import { HELP_REGISTRY } from "./helpRegistry";

interface Props { topicId?: string; customText?: string; onClose: () => void; }

export function HelpModal({ topicId, customText, onClose }: Props) {
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const topic = topicId ? HELP_REGISTRY[topicId] : undefined;
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => { if (event.key === "Escape") onClose(); };
    document.addEventListener("keydown", onKeyDown); closeButtonRef.current?.focus();
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [onClose]);
  if (!topic && !customText) return null;
  const title = topic?.title ?? "Hướng dẫn";
  const summary = topic?.summary ?? customText ?? "";
  const detectionFolderStructure = topicId === "detectionFolderStructure";
  const segmentationFolderStructure = topicId === "segmentationFolderStructure";
  const depthFolderStructure = topicId === "depthFolderStructure";
  const taskSpecificFolderStructure = detectionFolderStructure || segmentationFolderStructure || depthFolderStructure;
  return <div className="help-modal-backdrop" onMouseDown={onClose}>
    <section className={`help-modal-dialog${taskSpecificFolderStructure ? " detection-folder-help" : ""}`} role="dialog" aria-modal="true" aria-labelledby="help-modal-title" onMouseDown={(event) => event.stopPropagation()}>
      <header><h2 id="help-modal-title">{title}</h2><button type="button" className="help-modal-close" onClick={onClose} aria-label="Đóng hướng dẫn" ref={closeButtonRef}>×</button></header>
      {detectionFolderStructure ? <DetectionFolderHelp subtitle={summary} /> : segmentationFolderStructure ? <SegmentationFolderHelp subtitle={summary} /> : depthFolderStructure ? <DepthFolderHelp subtitle={summary} /> : <p>{summary}</p>}
      <footer><button type="button" className="primary" onClick={onClose}>Đã hiểu</button></footer>
    </section>
  </div>;
}

function DetectionFolderHelp({ subtitle }: { subtitle: string }) {
  return <div className="detection-folder-help-content">
    <p className="detection-folder-subtitle">{subtitle}</p>
    <div className="detection-folder-layouts">
      <section className="detection-folder-layout">
        <h3>1. Trộn trong cùng dataset</h3>
        <pre>{"<dataset-root>/\n├── images/\n└── labels/ — YOLO .txt"}</pre>
        <ul><li><strong>Có file label</strong> → Đã gán nhãn</li><li><strong>Không có label</strong> → Chưa gán nhãn</li></ul>
        <p className="detection-folder-example"><span>Đường dẫn hợp lệ</span><code>/data/traffic_dataset</code></p>
        <p className="detection-folder-note">Chọn thư mục <code>traffic_dataset</code>, không chọn trực tiếp <code>images/</code> hoặc <code>labels/</code>.</p>
      </section>
      <section className="detection-folder-layout">
        <h3>2. Tách riêng</h3>
        <pre>{"Current Fleet/\n└── images/\n\nLabeled Dataset/\n├── images/\n└── labels/ — YOLO .txt"}</pre>
        <ul><li><strong>Current Fleet</strong> → ảnh chưa gán nhãn</li><li><strong>Labeled Dataset</strong> → ảnh đã gán nhãn</li></ul>
        <p className="detection-folder-example"><span>Đường dẫn hợp lệ</span><code>Current Fleet: /data/current_fleet</code><code>Labeled Dataset: /data/labeled_dataset</code></p>
      </section>
    </div>
    <section className="detection-folder-labels"><h3>File nhãn YOLO (.txt)</h3><p>Mỗi dòng: <code>class_id x_center y_center width height</code></p><p>Ảnh và file nhãn tương ứng phải cùng tên.<br />Ví dụ: <code>images/0001.jpg</code> ↔ <code>labels/0001.txt</code></p></section>
  </div>;
}

function SegmentationFolderHelp({ subtitle }: { subtitle: string }) {
  return <div className="detection-folder-help-content">
    <p className="detection-folder-subtitle">{subtitle}</p>
    <div className="detection-folder-layouts">
      <section className="detection-folder-layout">
        <h3>1. Trộn trong cùng dataset</h3>
        <pre>{"<dataset-root>/\n├── images/\n└── labels/ — Mask .png"}</pre>
        <ul><li><strong>Có file mask</strong> → Đã gán nhãn</li><li><strong>Không có mask</strong> → Chưa gán nhãn</li></ul>
        <p className="detection-folder-example"><span>Đường dẫn hợp lệ</span><code>/data/segmentation_dataset</code></p>
        <p className="detection-folder-note">Chọn thư mục <code>segmentation_dataset</code>, không chọn trực tiếp <code>images/</code> hoặc <code>labels/</code>.</p>
      </section>
      <section className="detection-folder-layout">
        <h3>2. Tách riêng</h3>
        <pre>{"Current Fleet/\n└── images/\n\nLabeled Dataset/\n├── images/\n└── labels/ — Mask .png"}</pre>
        <ul><li><strong>Current Fleet</strong> → ảnh chưa gán nhãn</li><li><strong>Labeled Dataset</strong> → ảnh đã gán nhãn</li></ul>
        <p className="detection-folder-example"><span>Đường dẫn hợp lệ</span><code>Current Fleet: /data/current_fleet</code><code>Labeled Dataset: /data/labeled_dataset</code></p>
      </section>
    </div>
    <section className="detection-folder-labels"><h3>File nhãn: mask PNG</h3><p>Ảnh và mask tương ứng phải cùng tên.<br />Ví dụ: <code>images/0001.jpg</code> ↔ <code>labels/0001.png</code></p></section>
  </div>;
}

function DepthFolderHelp({ subtitle }: { subtitle: string }) {
  return <div className="detection-folder-help-content">
    <p className="detection-folder-subtitle">{subtitle}</p>
    <div className="detection-folder-layouts">
      <section className="detection-folder-layout">
        <h3>1. Trộn trong cùng dataset</h3>
        <pre>{"<dataset-root>/\n├── images/\n└── labels/ — Depth .npy"}</pre>
        <ul><li><strong>Có depth map</strong> → Đã gán nhãn</li><li><strong>Không có</strong> → Chưa gán nhãn</li></ul>
        <p className="detection-folder-example"><span>Đường dẫn hợp lệ</span><code>/data/depth_dataset</code></p>
        <p className="detection-folder-note">Chọn thư mục <code>depth_dataset</code>, không chọn trực tiếp <code>images/</code> hoặc <code>labels/</code>.</p>
      </section>
      <section className="detection-folder-layout">
        <h3>2. Tách riêng</h3>
        <pre>{"Current Fleet/\n└── images/\n\nLabeled Dataset/\n├── images/\n└── labels/ — Depth .npy"}</pre>
        <ul><li><strong>Current Fleet</strong> → ảnh chưa gán nhãn</li><li><strong>Labeled Dataset</strong> → ảnh đã gán nhãn</li></ul>
        <p className="detection-folder-example"><span>Đường dẫn hợp lệ</span><code>Current Fleet: /data/current_fleet</code><code>Labeled Dataset: /data/labeled_dataset</code></p>
      </section>
    </div>
    <section className="detection-folder-labels"><h3>Depth map: .npy — mảng 2D float32, cùng kích thước với ảnh</h3><p>Ảnh và depth map tương ứng phải cùng tên.<br />Ví dụ: <code>images/0001.jpg</code> ↔ <code>labels/0001.npy</code></p></section>
  </div>;
}
