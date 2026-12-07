import type { SegmentationLegendItem } from "../../types/api";

interface Props {
  sourceUrl: string | null;
  maskUrl: string | null;
  mode: "rgb" | "mask" | "overlay";
  opacity: number;
  frameId: string;
  legend: SegmentationLegendItem[];
}

export function SegmentationPresenter({ sourceUrl, maskUrl, mode, opacity, frameId, legend }: Props) {
  const showMask = mode !== "rgb" && maskUrl;
  return (
    <div className="task-preview segmentation-preview">
      <div className="image-stage segmentation-image-stage">
        {sourceUrl ? <div className="segmentation-canvas">
          <img className="segmentation-source" style={mode === "mask" ? { visibility: "hidden" } : undefined} src={sourceUrl} alt={`Frame ${frameId}`} />
          {showMask && <img className={mode === "overlay" ? "segmentation-mask-overlay" : "segmentation-mask-standalone"} style={mode === "overlay" ? { opacity } : { opacity: 1 }} src={maskUrl} alt="Segmentation mask" />}
        </div> : showMask ? <img className="segmentation-mask-fallback" src={maskUrl} alt="Segmentation mask" /> : <div className="preview-unavailable">{mode === "rgb" ? "Không tải được ảnh nguồn." : "Mask không khả dụng."}</div>}
      </div>
      <small>Màu sắc biểu thị các lớp được mô hình phân đoạn; xem chú thích bên dưới.</small>
      {legend.length > 0 && <section className="segmentation-legend" aria-label="Chú thích lớp"><h3 className="segmentation-legend-title">Chú thích lớp</h3><div className="segmentation-legend-grid">{legend.map((item) => <div className="segmentation-legend-item" key={item.class_id} title={`Class ID: ${item.class_id}`}><span className="segmentation-legend-swatch" style={{ backgroundColor: item.color }} /><span>{item.class_name}</span></div>)}</div></section>}
    </div>
  );
}
