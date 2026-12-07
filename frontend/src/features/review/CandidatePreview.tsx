import { useEffect, useState } from "react";
import { fetchReviewArtifact } from "../../api/review";
import { ApiClientError } from "../../api/client";
import type { ReviewArtifactType, ReviewCandidateDetailResponse } from "../../types/api";
import { DetectionPresenter } from "./DetectionPresenter";
import { SegmentationPresenter } from "./SegmentationPresenter";
import { DepthPresenter } from "./DepthPresenter";

interface Props { runId: string; detail: ReviewCandidateDetailResponse; stale: boolean; }
type ViewMode = "rgb" | "mask" | "overlay" | "depth";

export function CandidatePreview({ runId, detail, stale }: Props) {
  const [urls, setUrls] = useState<Partial<Record<ReviewArtifactType, string>>>({});
  const [errors, setErrors] = useState<Partial<Record<ReviewArtifactType, string>>>({});
  const [mode, setMode] = useState<ViewMode>("rgb");
  const [opacity, setOpacity] = useState(0.55);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [showConfidence, setShowConfidence] = useState(true);
  const [reloadNonce, setReloadNonce] = useState(0);
  const available = new Set(detail.artifacts.filter((artifact) => artifact.available).map((artifact) => artifact.artifact_type));

  useEffect(() => {
    let active = true;
    const created: string[] = [];
    setUrls({}); setErrors({}); setMode("rgb");
    const load = async (kind: ReviewArtifactType) => {
      if (!available.has(kind)) return;
      try {
        const blob = await fetchReviewArtifact(runId, detail.candidate.frame_id, detail.candidate.dataset_id, kind);
        if (!active) return;
        const url = URL.createObjectURL(blob); created.push(url);
        setUrls((current) => ({ ...current, [kind]: url }));
      } catch (reason) {
        if (!active) return;
        setErrors((current) => ({ ...current, [kind]: reason instanceof ApiClientError ? reason.message : "Preview không khả dụng." }));
      }
    };
    void Promise.all([load("source"), load("segmentation_mask"), load("depth_preview")]);
    return () => { active = false; created.forEach((url) => URL.revokeObjectURL(url)); };
  }, [runId, detail.candidate.frame_id, detail.candidate.dataset_id, detail.artifacts.map((artifact) => `${artifact.artifact_type}:${artifact.available}`).join(","), reloadNonce]);

  const task = detail.task.toLowerCase();
  const sourceError = errors.source;
  const sourceUrl = urls.source ?? null;
  return <section className="review-card preview-card"><div className="review-section-heading"><div><p className="review-kicker">Task-aware preview</p><h2>{detail.task || "Unknown task"}</h2></div>{stale && <span className="review-stale-pill">Dữ liệu có thể đã cũ</span>}</div>
    <div className="preview-toolbar">{task === "detection" && <><button className={mode === "rgb" ? "selected" : ""} onClick={() => setMode("rgb")}>RGB</button><label><input type="checkbox" checked={showBoxes} onChange={(event) => setShowBoxes(event.target.checked)} /> Box</label><label><input type="checkbox" checked={showLabels} onChange={(event) => setShowLabels(event.target.checked)} /> Label</label><label><input type="checkbox" checked={showConfidence} onChange={(event) => setShowConfidence(event.target.checked)} /> Confidence</label></>}{(task === "segmentation" || task === "depth") && <><button className={mode === "rgb" ? "selected" : ""} onClick={() => setMode("rgb")}>RGB</button><button className={mode === (task === "segmentation" ? "mask" : "depth") ? "selected" : ""} onClick={() => setMode(task === "segmentation" ? "mask" : "depth")}>{task === "segmentation" ? "Mask" : "Depth"}</button><button className={mode === "overlay" ? "selected" : ""} onClick={() => setMode("overlay")}>Overlay</button><label>Opacity <input type="range" min="0" max="1" step="0.05" value={opacity} onChange={(event) => setOpacity(Number(event.target.value))} /></label></>}</div>
    {sourceError && <div className="preview-error" role="alert">{sourceError} <button className="secondary" onClick={() => setReloadNonce((value) => value + 1)}>Thử tải lại</button></div>}
    {task === "detection" && <DetectionPresenter detail={detail} sourceUrl={sourceUrl} showBoxes={showBoxes} showLabels={showLabels} showConfidence={showConfidence} />}
    {task === "segmentation" && <SegmentationPresenter sourceUrl={sourceUrl} maskUrl={urls.segmentation_mask ?? null} mode={mode === "mask" || mode === "overlay" ? mode : "rgb"} opacity={opacity} frameId={detail.candidate.frame_id} legend={detail.segmentation_legend ?? []} />}
    {task === "depth" && <DepthPresenter sourceUrl={sourceUrl} depthUrl={urls.depth_preview ?? null} mode={mode === "depth" || mode === "overlay" ? mode : "rgb"} opacity={opacity} frameId={detail.candidate.frame_id} />}
    {!['detection', 'segmentation', 'depth'].includes(task) && <div className="preview-unavailable">Task preview chưa được hỗ trợ.</div>}
  </section>;
}
