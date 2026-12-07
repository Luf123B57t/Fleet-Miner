import type { PipelineStage, RunStageProgressResponse, RunStageStatusResponse, RunStatusResponse } from "../types/api";
import { LiveActivityProgress } from "./LiveActivityProgress";

const stageLabelByStage: Record<PipelineStage, string> = {
  INGESTION: "Nạp dữ liệu", QUALITY: "Kiểm tra chất lượng", PERCEPTION: "Chạy mô hình",
  EMBEDDING: "Tạo embedding", SCORING: "Tính điểm", SELECTION: "Lựa chọn", PERSISTENCE: "Lưu kết quả",
};

export function stageLabel(stage: PipelineStage): string { return stageLabelByStage[stage]; }
export function stageItems(status: RunStatusResponse): RunStageStatusResponse[] { return status.stages; }
export function progressValue(status: RunStatusResponse): number | null { return status.overall_percent; }

const frameProgressUnitTypes = new Set([
  "dataset_frames_resolved", "u_images_attempted", "quality_eligible_u_frames_predicted",
  "quality_eligible_u_frames_encoded", "quality_eligible_u_frames_scored", "frames",
]);

export function stageProgressText(progress: RunStageProgressResponse): string {
  if (progress.unit_type === "selection_invocation") return "Đang thực hiện lựa chọn…";
  if (progress.unit_type === "selection_steps" && progress.total_units !== null) return `Bước ${Math.min(progress.completed_units + 1, progress.total_units)} / ${progress.total_units}`;
  if (progress.total_units !== null && !frameProgressUnitTypes.has(progress.unit_type ?? "")) return `${progress.completed_units.toLocaleString()} / ${progress.total_units.toLocaleString()} mục`;
  if (progress.status === "failed") return "Thất bại";
  if (progress.total_units === null) return "Đang xử lý batch…";
  if (progress.completed_units === 0 && progress.total_units > 0) return `Đang bắt đầu ${progress.total_units.toLocaleString()} frame…`;
  return `${progress.completed_units.toLocaleString()} / ${progress.total_units.toLocaleString()} frame`;
}

export interface ActiveProgressPresentation { title: string; description: string; meta: string | null; }

const progressPresentationBySubstage: Record<string, Omit<ActiveProgressPresentation, "meta">> = {
  embedding_encoding: { title: "Đang tạo embedding", description: "OpenCLIP đang tạo vector cho các frame đủ điều kiện." },
  perception_detection: { title: "Đang phát hiện vật thể", description: "Model đang tìm vị trí, lớp và độ tin cậy của vật thể." },
  perception_segmentation: { title: "Đang phân đoạn ảnh", description: "Model đang xác định các vùng và lớp trên frame." },
  perception_depth: { title: "Đang ước lượng độ sâu", description: "Model đang tạo bản đồ quan hệ gần – xa cho frame." },
  scoring_detection_lius: { title: "Đang đánh giá độ không chắc chắn", description: "Phân tích tín hiệu LIUS từ kết quả phát hiện." },
  scoring_detection_tta: { title: "Đang kiểm tra độ ổn định phát hiện", description: "So sánh dự đoán DETR qua các biến thể nhẹ của ảnh." },
  scoring_segmentation_entropy: { title: "Đang đánh giá độ không chắc chắn phân đoạn", description: "Phân tích entropy và xác suất của bản đồ phân đoạn." },
  scoring_depth_tta: { title: "Đang kiểm tra độ ổn định depth", description: "So sánh dự đoán depth qua các biến thể nhẹ của ảnh." },
  scoring_novelty: { title: "Đang đánh giá độ mới", description: "So sánh embedding của frame với dữ liệu tham chiếu." },
  scoring_rarity: { title: "Đang đánh giá độ hiếm", description: "So sánh frame với candidate pool hiện tại." },
  scoring_reference_detection: { title: "Đang chuẩn bị thang điểm phát hiện", description: "Hệ thống đang phân tích các ảnh tham chiếu để xác định mức độ bất thường của kết quả phát hiện." },
  scoring_reference_segmentation: { title: "Đang chuẩn bị thang điểm phân đoạn", description: "Hệ thống đang phân tích các ảnh tham chiếu để xác định mức độ dao động bình thường của dự đoán phân đoạn." },
  scoring_reference_depth_prepare: { title: "Đang phân tích ảnh tham chiếu", description: "Hệ thống đang tạo dự đoán depth cơ sở trước khi kiểm tra độ ổn định." },
  scoring_reference_depth_tta: { title: "Đang xây dựng thang điểm độ ổn định", description: "Hệ thống đang dùng các ảnh tham chiếu để xác định mức độ dao động bình thường của dự đoán depth." },
  scoring_prepare_novelty_scale: { title: "Đang chuẩn bị thang điểm độ mới", description: "Hệ thống đang phân tích dữ liệu tham chiếu để xác định mức độ khác biệt của các frame mới." },
  scoring_prepare_rarity_scale: { title: "Đang chuẩn bị thang điểm độ hiếm", description: "Hệ thống đang phân tích tập dữ liệu để xác định những frame ít gặp." },
  selection_ranking: { title: "Đang xếp hạng ứng viên", description: "Sắp xếp các frame theo mức độ ưu tiên trước khi áp dụng các ràng buộc." },
  selection_constraints: { title: "Đang kiểm tra ràng buộc", description: "Kiểm tra khoảng cách thời gian và loại bỏ các frame quá giống nhau." },
  selection_diversity: { title: "Đang tăng độ đa dạng", description: "Ưu tiên các frame đại diện cho nhiều tình huống khác nhau trong tập dữ liệu." },
  selection_soft_quota: { title: "Đang kiểm tra cân bằng độ phủ", description: "Kiểm tra cân bằng lớp hoặc nhóm dữ liệu trước khi chốt Top-K." },
  selection_finalize: { title: "Đang hoàn thiện Top-K", description: "Đang ghi thứ hạng, lý do lựa chọn và quyết định cuối cùng." },
  selection_random_draw: { title: "Đang chọn ngẫu nhiên", description: "Chọn frame từ candidate pool bằng seed đã cấu hình." },
};

const referenceProgressSubstages = new Set(["scoring_reference_detection", "scoring_reference_segmentation", "scoring_reference_depth_prepare", "scoring_reference_depth_tta"]);
const candidateScoringProgressSubstages = new Set(["scoring_detection_lius", "scoring_detection_tta", "scoring_segmentation_entropy", "scoring_depth_tta", "scoring_novelty", "scoring_rarity"]);
const selectionProgressSubstages = new Set(["selection_ranking", "selection_constraints", "selection_diversity", "selection_soft_quota", "selection_finalize", "selection_random_draw"]);

export function activeProgressPresentation(progress: RunStageProgressResponse | null): ActiveProgressPresentation | null {
  if (!progress?.substage || !progressPresentationBySubstage[progress.substage]) return null;
  const parts: string[] = [];
  const isBulkNoveltyOrRarity = progress.substage === "scoring_novelty" || progress.substage === "scoring_rarity";
  if (isBulkNoveltyOrRarity && progress.current_frame_start_index != null && progress.current_frame_end_index != null && progress.current_frame_total != null) {
    parts.push(`Frame ứng viên ${progress.current_frame_start_index}–${progress.current_frame_end_index}/${progress.current_frame_total}`);
    if (progress.batch_index != null && progress.total_batches != null) parts.push(`Batch ${progress.batch_index}/${progress.total_batches}`);
    return { ...progressPresentationBySubstage[progress.substage], meta: parts.join(" · ") };
  }
  if (selectionProgressSubstages.has(progress.substage)) {
    if (progress.current_frame_index != null && progress.current_frame_total != null) {
      parts.push(`${progress.substage === "selection_finalize" ? "Quyết định" : "Ứng viên"} ${progress.current_frame_index}/${progress.current_frame_total}`);
    }
    if (progress.substage === "selection_constraints" && progress.substage_completed_units != null && progress.substage_total_units != null) parts.push(`Đã giữ ${progress.substage_completed_units}/${progress.substage_total_units}`);
    return { ...progressPresentationBySubstage[progress.substage], meta: parts.length ? parts.join(" · ") : null };
  }
  const isReference = referenceProgressSubstages.has(progress.substage);
  const total = isReference ? progress.current_frame_total : progress.total_units;
  if (progress.current_frame_start_index != null && progress.current_frame_end_index != null && progress.current_frame_total != null) {
    parts.push(`Frame ${progress.current_frame_start_index}–${progress.current_frame_end_index}/${progress.current_frame_total}`);
    if (progress.batch_index != null && progress.total_batches != null) parts.push(`Batch ${progress.batch_index}/${progress.total_batches}`);
  }
  if (progress.current_frame_index != null && total != null) parts.push(`${isReference ? "Ảnh tham chiếu" : candidateScoringProgressSubstages.has(progress.substage) ? "Frame ứng viên" : "Frame"} ${progress.current_frame_index}/${total}`);
  if (progress.substage_completed_units != null && progress.substage_total_units != null) parts.push(`Biến thể ${progress.substage_completed_units}/${progress.substage_total_units}`);
  return { ...progressPresentationBySubstage[progress.substage], meta: parts.length ? parts.join(" · ") : null };
}

export function overallProgressLabel(status: RunStatusResponse): string { return status.status === "failed" ? "Đã dừng" : progressValue(status) === null ? "Đang xử lý" : `${Math.round(progressValue(status) ?? 0)}%`; }
export function logicalActivityIdentity(progress: RunStageProgressResponse): string { return `${progress.stage}:${progress.substage ?? ""}:${progress.activity ?? ""}`; }
function stageIcon(stageStatus: RunStageStatusResponse["status"]): string { return stageStatus === "completed" ? "✓" : stageStatus === "failed" ? "×" : stageStatus === "running" ? "●" : "○"; }

export function PipelineProgress({ status }: { status: RunStatusResponse }) {
  const backendPercent = progressValue(status);
  const determinate = backendPercent !== null;
  const percent = backendPercent ?? 0;
  return <section className="status-card card" aria-labelledby="run-progress-title">
    <div className="status-section-heading"><div><p className="status-kicker">Tiến độ xử lý</p><h2 id="run-progress-title">Pipeline</h2></div><strong className="status-percent">{overallProgressLabel(status)}</strong></div>
    <div className={`progress-track ${determinate ? "" : "progress-indeterminate"}`} aria-label="Tiến độ xử lý"><div style={determinate ? { width: `${percent}%` } : undefined} /></div>
    <div className="progress-stats">{status.stage_progress ? <span><strong>{stageLabel(status.stage_progress.stage)}</strong> · {stageProgressText(status.stage_progress)}</span> : <span>Frame đã xử lý: <strong>{status.processed.toLocaleString()}</strong> / {status.total.toLocaleString()}</span>}{status.failed > 0 && <span><strong>{status.failed.toLocaleString()}</strong> lỗi</span>}</div>
    <ol className="pipeline-stage-list">{stageItems(status).map((stage) => {
      const active = stage.status === "running" && status.stage_progress?.stage === stage.code ? activeProgressPresentation(status.stage_progress) : null;
      return <li key={stage.code} className={`pipeline-stage ${stage.status}`}><span className="pipeline-stage-icon" aria-hidden="true">{stageIcon(stage.status)}</span><span className="pipeline-stage-copy"><span>{stageLabel(stage.code)}</span>{active && status.stage_progress && <span className="pipeline-stage-detail"><strong>{active.title}</strong><small>{active.description}</small>{active.meta && <em>{active.meta}</em>}<LiveActivityProgress identity={logicalActivityIdentity(status.stage_progress)} startedAt={status.stage_progress.activity_started_at} /></span>}</span><small>{stage.status === "completed" ? "Hoàn thành" : stage.status === "running" ? (status.stage_progress?.stage === stage.code ? stageProgressText(status.stage_progress) : "Đang chạy") : stage.status === "failed" ? "Thất bại" : "Đang chờ"}</small></li>;
    })}</ol>
  </section>;
}
