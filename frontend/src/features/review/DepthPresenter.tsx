interface Props { sourceUrl: string | null; depthUrl: string | null; mode: "rgb" | "depth" | "overlay"; opacity: number; frameId: string; }

export function DepthPresenter({ sourceUrl, depthUrl, mode, opacity, frameId }: Props) {
  return <div className="task-preview depth-preview"><div className="image-stage">{mode !== "depth" && sourceUrl && <img src={sourceUrl} alt={`Frame ${frameId}`} />}{mode !== "rgb" && depthUrl && <img className={mode === "overlay" ? "depth-overlay" : "depth-image"} style={{ opacity }} src={depthUrl} alt="Relative depth preview" />}{!sourceUrl && mode !== "depth" && <div className="preview-unavailable">Không tải được ảnh nguồn.</div>}{!depthUrl && mode !== "rgb" && <div className="preview-unavailable">Depth preview không khả dụng.</div>}</div><small>Depth tương đối; không phải khoảng cách mét.</small></div>;
}
