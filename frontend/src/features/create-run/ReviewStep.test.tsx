import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { readinessGlyph, ReviewStep } from "./ReviewStep";
import { defaultDatasetDraft, defaultModelDraft, defaultSelectionDraft } from "./workflow";
import type { RunPreflightResponse } from "../../types/api";

const readiness = (status: "ready" | "blocked" | "pending_build" | "disabled" | "not_required", blocking = true) => ({
  ready: status !== "blocked", checks: [{ code: "DATASET", status, blocking }], blocking_reasons: [],
  dataset: { dataset_id: "dataset", valid_frame_count: 1 }, model: { task: "detection", family: "YOLO", version: "v11", label: "YOLO", available: true, model_id: "yolo", uncertainty_method: "lius", calibration_required: false },
  model_risk: { method: "lius", calibration_required: false, calibration_status: "not_required" }, novelty: { status: "disabled", reason: null },
  selection: { top_k: 1, strategy: "hybrid", seed: 42, requested_weights: { uncertainty: 1, novelty: 0, rarity: 0, quality: 0 }, effective_weights: { uncertainty: 1, novelty: null, rarity: null, quality: 0 } },
}) as unknown as RunPreflightResponse;

describe("Confirm readiness presentation", () => {
  it("uses current check status rather than the blocking capability", () => {
    expect(readinessGlyph("ready")).toBe("✓");
    expect(readinessGlyph("blocked")).toBe("✕");
    expect(readinessGlyph("pending_build")).toBe("◌");
    expect(readinessGlyph("disabled")).toBe("–");
    expect(readinessGlyph("not_required")).toBe("–");
    const markup = renderToStaticMarkup(<ReviewStep partition={{ organization: "MIXED", labeled_frame_ids: [], unlabeled_frame_ids: [], partition_id: "p", partition_hash: "h", perception_task: "depth", current_dataset_id: "dataset", labeled_source_dataset_id: null }} datasetDraft={defaultDatasetDraft} model={defaultModelDraft} selection={defaultSelectionDraft} readiness={readiness("ready", true)} onEdit={() => undefined} startFailureRunId={null} startError={null} starting={false} onRetryStart={() => undefined} />);
    expect(markup).toContain("✓");
    expect(markup).toContain("DATASET");
  });
  it("summarizes Random as uniform sampling without selection weights", () => {
    const markup = renderToStaticMarkup(<ReviewStep partition={{ organization: "MIXED", labeled_frame_ids: [], unlabeled_frame_ids: Array.from({ length: 12 }, (_, index) => `frame-${index}`), partition_id: "p", partition_hash: "h", perception_task: "depth", current_dataset_id: "dataset", labeled_source_dataset_id: null }} datasetDraft={defaultDatasetDraft} model={defaultModelDraft} selection={{ ...defaultSelectionDraft, strategy: "random", topK: 6, seed: 42 }} readiness={readiness("ready", true)} onEdit={() => undefined} startFailureRunId={null} startError={null} starting={false} onRetryStart={() => undefined} />);
    expect(markup).toContain("Strategy");
    expect(markup).toContain("Uniform · không hoàn lại");
    expect(markup).toContain("Candidate pool");
    expect(markup).not.toContain("Component");
  });
});
