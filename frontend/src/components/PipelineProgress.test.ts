import { describe, expect, it } from "vitest";
import { activeProgressPresentation, logicalActivityIdentity, overallProgressLabel, progressValue, stageItems, stageProgressText } from "./PipelineProgress";
import type { PipelineStage, RunStageProgressResponse, RunStatusResponse, RunStageStatusResponse } from "../types/api";

const codes: PipelineStage[] = ["INGESTION", "QUALITY", "PERCEPTION", "EMBEDDING", "SCORING", "SELECTION", "PERSISTENCE"];
const progress = (overrides: Partial<RunStageProgressResponse> = {}): RunStageProgressResponse => ({
  stage: "SELECTION", status: "running", completed_units: 0, total_units: 5, total_known: true,
  unit_type: "selection_steps", current_frame_id: null, updated_at: "2026-01-01T00:00:00Z", ...overrides,
});
const status = (overrides: Partial<RunStatusResponse> = {}): RunStatusResponse => ({
  run_id: "run", status: "failed", current_stage: "SCORING", processed: 4, total: 10, failed: 1,
  percent: 40, error: "scoring failed", failed_stage: "SCORING", retryable: true, completed_stages: ["INGESTION"],
  stages: codes.map((code): RunStageStatusResponse => ({ code, status: code === "INGESTION" ? "completed" : code === "SCORING" ? "failed" : "waiting" })),
  revision: 2, updated_at: "2026-01-01T00:00:00Z", stage_progress: null, overall_percent: null, failure: null, ...overrides,
});

describe("PipelineProgress", () => {
  it("keeps elapsed activity stable across scoring frames", () => {
    const first = progress({ stage: "SCORING", unit_type: "frames", substage: "scoring_reference_detection", activity: "scoring_reference_detection", current_frame_id: "frame-1" });
    expect(logicalActivityIdentity({ ...first, current_frame_id: "frame-2" })).toBe(logicalActivityIdentity(first));
  });

  it("uses canonical stage and overall projections", () => {
    const failed = status();
    expect(stageItems(failed)).toBe(failed.stages);
    expect(stageItems(failed).map((stage) => stage.status)).toEqual([
      "completed", "waiting", "waiting", "waiting", "failed", "waiting", "waiting",
    ]);
    expect(progressValue(failed)).toBeNull();
    expect(overallProgressLabel(failed)).toBe("Đã dừng");
    expect(overallProgressLabel(status({ status: "completed", overall_percent: 100 }))).toBe("100%");
  });

  it("keeps known and indeterminate stage progress local to the current stage", () => {
    expect(stageProgressText(progress({ stage: "PERCEPTION", unit_type: "frames", completed_units: 8, total_units: 24, current_frame_id: "frame-8" }))).toBe("8 / 24 frame");
    expect(stageProgressText(progress({ stage: "EMBEDDING", unit_type: "batch", total_units: null, total_known: false }))).toBe("Đang xử lý batch…");
    const failedEmbedding = status({
      stages: codes.map((code): RunStageStatusResponse => ({
        code, status: ["INGESTION", "QUALITY", "PERCEPTION"].includes(code) ? "completed" : code === "EMBEDDING" ? "failed" : "waiting",
      })),
    });
    expect(stageItems(failedEmbedding).map((stage) => stage.status)).toEqual([
      "completed", "completed", "completed", "failed", "waiting", "waiting", "waiting",
    ]);
  });

  it("renders exact UTF-8 legacy selection, selection steps, and generic units", () => {
    expect(stageProgressText(progress({ unit_type: "selection_invocation", total_units: 1 }))).toBe("Đang thực hiện lựa chọn…");
    expect(stageProgressText(progress({ completed_units: 0 }))).toBe("Bước 1 / 5");
    expect(stageProgressText(progress({ completed_units: 1 }))).toBe("Bước 2 / 5");
    expect(stageProgressText(progress({ completed_units: 5 }))).toBe("Bước 5 / 5");
    expect(stageProgressText(progress({ unit_type: "records", completed_units: 2, total_units: 8 }))).toBe("2 / 8 mục");
  });

  it("renders selection presentation titles and UTF-8 metadata", () => {
    const titles = {
      selection_ranking: "Đang xếp hạng ứng viên", selection_constraints: "Đang kiểm tra ràng buộc",
      selection_diversity: "Đang tăng độ đa dạng", selection_soft_quota: "Đang kiểm tra cân bằng độ phủ",
      selection_finalize: "Đang hoàn thiện Top-K",
    };
    for (const [substage, title] of Object.entries(titles)) expect(activeProgressPresentation(progress({ substage }))?.title).toBe(title);
    expect(activeProgressPresentation(progress({ stage: "SCORING", substage: "scoring_novelty", current_frame_start_index: 1, current_frame_end_index: 256, current_frame_total: 6000, batch_index: 1, total_batches: 24 }))?.meta).toBe("Frame ứng viên 1–256/6000 · Batch 1/24");
    expect(activeProgressPresentation(progress({ substage: "selection_constraints", current_frame_index: 742, current_frame_total: 1500, substage_completed_units: 386, substage_total_units: 500 }))?.meta).toBe("Ứng viên 742/1500 · Đã giữ 386/500");
    expect(activeProgressPresentation(progress({ substage: "selection_finalize", current_frame_index: 500, current_frame_total: 500 }))?.meta).toBe("Quyết định 500/500");
  });

  it("preserves task-specific and reference progress presentations", () => {
    expect(activeProgressPresentation(progress({ stage: "SCORING", unit_type: "frames", substage: "scoring_depth_tta", current_frame_index: 3, total_units: 12, substage_completed_units: 2, substage_total_units: 4 }))?.meta).toBe("Frame ứng viên 3/12 · Biến thể 2/4");
    expect(activeProgressPresentation(progress({ stage: "PERCEPTION", unit_type: "frames", substage: "perception_detection", current_frame_index: 1, total_units: 12 }))?.title).toBe("Đang phát hiện vật thể");
    expect(activeProgressPresentation(progress({ stage: "SCORING", unit_type: "frames", substage: "unknown" }))).toBeNull();
    const reference = activeProgressPresentation(progress({ stage: "SCORING", unit_type: "frames", substage: "scoring_reference_depth_tta", current_frame_index: 3, current_frame_total: 10, substage_completed_units: 2, substage_total_units: 4 }));
    expect(reference).toMatchObject({
      title: "Đang xây dựng thang điểm độ ổn định", meta: "Ảnh tham chiếu 3/10 · Biến thể 2/4",
    });
  });
});
