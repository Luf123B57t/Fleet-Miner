import { useCallback, useEffect, useRef, useState } from "react";
import type { ReviewCandidateDetailResponse } from "../../types/api";
import { xyxyPixelGeometry, type ImageRectangle } from "./detectionGeometry";
import { predictionInstances } from "./reviewPresentation";

interface Props { detail: ReviewCandidateDetailResponse; sourceUrl: string | null; showBoxes: boolean; showLabels: boolean; showConfidence: boolean; }

export function DetectionPresenter({ detail, sourceUrl, showBoxes, showLabels, showConfidence }: Props) {
  const instances = predictionInstances(detail);
  const stageRef = useRef<HTMLDivElement>(null);
  const imageRef = useRef<HTMLImageElement>(null);
  const [geometry, setGeometry] = useState<{ naturalWidth: number; naturalHeight: number; image: ImageRectangle; stage: ImageRectangle } | null>(null);
  const measure = useCallback(() => {
    const image = imageRef.current; const stage = stageRef.current;
    if (!image || !stage || !image.naturalWidth || !image.naturalHeight) return;
    setGeometry({ naturalWidth: image.naturalWidth, naturalHeight: image.naturalHeight, image: image.getBoundingClientRect(), stage: stage.getBoundingClientRect() });
  }, []);
  useEffect(() => { const observer = new ResizeObserver(measure); if (stageRef.current) observer.observe(stageRef.current); return () => observer.disconnect(); }, [measure]);
  return <div className="task-preview detection-preview">{sourceUrl ? <div className="image-stage" ref={stageRef}><img ref={imageRef} onLoad={measure} src={sourceUrl} alt={`Frame ${detail.candidate.frame_id}`} />{showBoxes && geometry && instances.map((instance, index) => {
    const box = Array.isArray(instance.bbox) ? instance.bbox.filter((value): value is number => typeof value === "number") : [];
    if (instance.bbox_format !== "XYXY" || instance.bbox_unit !== "pixel") return null;
    const screen = xyxyPixelGeometry(box, geometry.naturalWidth, geometry.naturalHeight, geometry.image, geometry.stage);
    if (!screen) return null;
    return <div key={`${index}-${box.join("-")}`} className="detection-box" style={{ left: `${screen.left}px`, top: `${screen.top}px`, width: `${screen.width}px`, height: `${screen.height}px` }}>{(showLabels || showConfidence) && <span>{showLabels ? String(instance.class_name ?? instance.class_id ?? "object") : "Object"}{showConfidence && typeof instance.confidence === "number" ? ` · ${(instance.confidence * 100).toFixed(1)}%` : ""}</span>}</div>;
  })}</div> : <div className="preview-unavailable">Không tải được ảnh nguồn.</div>}</div>;
}
