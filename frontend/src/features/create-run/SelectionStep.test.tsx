import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { SelectionStep } from "./SelectionStep";
import { defaultSelectionDraft, type SelectionPoolContext } from "./workflow";
import type { RunPreflightResponse } from "../../types/api";

const pool: SelectionPoolContext = {
  dataset_id: "depth2", indexed_frame_count: 24, labeled_frame_count: 12, unlabeled_frame_count: 12, organization: "MIXED",
};
const readiness: RunPreflightResponse = { ready: true, checks: [{ code: "KNOWN_REFERENCE", status: "disabled", blocking: false }], blocking_reasons: [], dataset: { dataset_id: "depth2", valid_frame_count: 24 }, model: { task: "detection", family: "DETR", version: "detr", label: "DETR", available: true, model_id: "detr-resnet-50", uncertainty_method: "tta_detection_disagreement", calibration_required: false }, model_risk: { method: "tta_detection_disagreement", calibration_required: false, calibration_status: "not_required" }, novelty: { status: "disabled", reason: "KNOWN_REFERENCE_ABSENT" }, selection: { top_k: 8, strategy: "hybrid", seed: 42, requested_weights: { uncertainty: .5, novelty: .3, rarity: .2, quality: 0 }, effective_weights: { uncertainty: 5 / 7, novelty: null, rarity: 2 / 7, quality: 0 } } };

const render = (draft = defaultSelectionDraft, selectionPool: SelectionPoolContext | null = pool) => renderToStaticMarkup(<SelectionStep draft={draft} onChange={() => undefined} pool={selectionPool} readiness={readiness} pending={false} referencePending={false} referenceProgress={null} error={null} referenceError={null} datasets={[]} knownReference={null} onPrepareSaved={() => undefined} onPrepareNew={() => undefined} />);

describe("selection UI", () => {
  it("shows Saved Known Memory as unavailable and server-disabled novelty as Disabled", () => {
    const markup = render();
    expect(markup).toContain("Dữ liệu đã lưu");
    expect(markup).not.toMatch(/disabled=""[^>]*>Dữ liệu đã lưu/);
    expect(markup).toContain("Novelty (N)");
    expect(markup).toContain("Disabled");
    expect(markup).toContain("Uncertainty");
    expect(markup).not.toContain("U-only — Chưa hỗ trợ");
  });

  it("uses the backend candidate pool as the Top-K limit", () => {
    const markup = render({ ...defaultSelectionDraft, topK: 8 });
    expect(markup).toContain("frame ứng viên");
    expect(markup).toContain("ảnh tham chiếu");
    expect(markup).toContain('max="12"');
  });

  it("shows the candidate-pool boundary error without reducing K", () => {
    const markup = render({ ...defaultSelectionDraft, topK: 13 });
    expect(markup).toContain("K không được lớn hơn tập ứng viên (12 frame).");
    expect(markup).toContain('value="13"');
  });

  it("does not infer a pool before the backend partition is ready", () => {
    const markup = render({ ...defaultSelectionDraft, topK: 13 }, null);
    expect(markup).not.toContain('max="12"');
    expect(markup).not.toContain("frame ứng viên");
  });

  it("uses the candidate pool directly for separate datasets", () => {
    const separate: SelectionPoolContext = { dataset_id: "fleet", indexed_frame_count: 100, labeled_frame_count: 20, unlabeled_frame_count: 100, organization: "SEPARATE" };
    const markup = render({ ...defaultSelectionDraft, topK: 100 }, separate);
    expect(markup).toContain('max="100"');
    expect(markup).toContain("ảnh tham chiếu");
  });

  it("hides Known Reference and Guide controls in Uncertainty mode", () => {
    const markup = render({ ...defaultSelectionDraft, strategy: "uncertainty", weights: { uncertainty: 1, novelty: 0, rarity: 0 } });
    expect(markup).toContain("Chọn theo độ không chắc chắn");
    expect(markup).not.toContain("Known Reference");
    expect(markup).not.toContain("GUIDE score");
  });

  it("shows Random baseline guidance without selection weight sliders", () => {
    const markup = render({ ...defaultSelectionDraft, strategy: "random" });
    expect(markup).toContain('option value="random"');
    expect(markup).toContain("RANDOM BASELINE");
    expect(markup).toContain("không ảnh hưởng kết quả Random");
    expect(markup).toContain("Known Reference");
    expect(markup).not.toContain("Trọng số lựa chọn");
  });

  it("renders backend-provided Known Reference progress", () => {
    const markup = renderToStaticMarkup(<SelectionStep draft={{ ...defaultSelectionDraft, referenceMode: "saved", savedReferenceDatasetId: "reference" }} onChange={() => undefined} pool={pool} readiness={readiness} pending={false} referencePending referenceProgress={{ build_id: "build", reference_dataset_id: "reference", current_dataset_id: "depth2", state: "RUNNING", phase: "EMBEDDING", substage: "ENCODING_FRAMES", processed_frames: 37, total_frames: 100, phase_processed_frames: 37, phase_total_frames: 100, current_frame_id: "frame-37", batch_index: 3, total_batches: 7, elapsed_seconds: 2, eta_seconds: 3, percent: 37, result: null, error: null }} error={null} referenceError={null} datasets={[]} knownReference={null} onPrepareSaved={() => undefined} onPrepareNew={() => undefined} />);
    expect(markup).toContain("37 / 100");
    expect(markup).toContain("37%");
    expect(markup).toContain('aria-valuenow="37"');
  });

  it("shows checking rather than Disabled while preflight is pending and locks invalidating controls", () => {
    const markup = renderToStaticMarkup(<SelectionStep draft={defaultSelectionDraft} onChange={() => undefined} pool={pool} readiness={null} pending referencePending={false} referenceProgress={null} error={null} referenceError={null} datasets={[]} knownReference={null} onPrepareSaved={() => undefined} onPrepareNew={() => undefined} />);
    expect(markup).toContain("Đang kiểm tra…");
    expect(markup).not.toContain("— Disabled");
    expect(markup).toMatch(/disabled=""[^>]*type="number"/);
  });
});
