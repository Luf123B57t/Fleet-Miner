import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { LabelingPreflightResponse } from "../../types/api";
import { canPushLabelingJob, LabelingPreflightStatus, labelingPreflightDisplay } from "./LabelingWorkspace";

const depthPreflight = {
  batch_id: "batch-depth",
  provider: "CVAT",
  project_id: "project-1",
  task: "depth",
  approved_count: 2,
  asset_ready_count: 2,
  mapping_ready_count: 2,
  unsupported_count: 0,
  ready: false,
  blockers: [{ code: "CAPABILITY_UNSUPPORTED", message: "depth labeling is not supported" }],
} satisfies LabelingPreflightResponse;

describe("LabelingPreflightStatus", () => {
  it("keeps push enabled when missing project labels are only a warning", () => {
    const preflight: LabelingPreflightResponse = {
      ...depthPreflight,
      task: "detection",
      ready: true,
      can_push: true,
      annotation_ready: false,
      blockers: [],
      warnings: [{ code: "PROJECT_LABELS_MISSING", message: "Project chưa có nhãn; hãy cấu hình nhãn trong CVAT trước khi bắt đầu gán nhãn." }],
    };
    const markup = renderToStaticMarkup(<LabelingPreflightStatus preflight={preflight} />);
    expect(canPushLabelingJob("reviewer", false, preflight)).toBe(true);
    expect(markup).toContain("Project chưa có nhãn");
    expect(markup).not.toContain("Chưa sẵn sàng");
  });

  it("renders a simple Depth warning and keeps send disabled", () => {
    const markup = renderToStaticMarkup(<LabelingPreflightStatus preflight={depthPreflight} />);
    expect(markup).toContain("Depth hiện chưa hỗ trợ gán nhãn qua CVAT/Label Studio.");
    expect(markup).not.toContain("depth labeling is not supported");
    expect(canPushLabelingJob("reviewer", false, depthPreflight)).toBe(false);
  });

  it("tolerates omitted capabilities and blockers plus null evidence", () => {
    const partial: LabelingPreflightResponse = { ...depthPreflight, task: "segmentation", blockers: undefined, capabilities: undefined };
    expect(() => labelingPreflightDisplay(partial)).not.toThrow();
    expect(renderToStaticMarkup(<LabelingPreflightStatus preflight={partial} />)).toContain("Chưa sẵn sàng");

    const nullEvidence = {
      ...depthPreflight,
      task: "segmentation",
      ready: true,
      blockers: undefined,
      capabilities: [{ task: "segmentation", supported: true, reason: null, code: null, evidence: null }],
    } satisfies LabelingPreflightResponse;
    expect(() => renderToStaticMarkup(<LabelingPreflightStatus preflight={nullEvidence} />)).not.toThrow();

    const segmentation = {
      ...nullEvidence,
      capabilities: [{ task: "segmentation", supported: true, reason: null, code: null, evidence: { segmentation_controls: ["BrushLabels"] } }],
    } satisfies LabelingPreflightResponse;
    expect(renderToStaticMarkup(<LabelingPreflightStatus preflight={segmentation} />)).toContain("BrushLabels");
  });
});
