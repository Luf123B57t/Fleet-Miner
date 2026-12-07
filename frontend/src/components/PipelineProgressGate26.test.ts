import { describe, expect, it } from "vitest";
import { activeProgressPresentation, stageProgressText } from "./PipelineProgress";
import type { RunStageProgressResponse } from "../types/api";

const progress = (overrides: Partial<RunStageProgressResponse>): RunStageProgressResponse => ({
  stage: "SELECTION",
  status: "running",
  completed_units: 0,
  total_units: 5,
  total_known: true,
  unit_type: "selection_steps",
  current_frame_id: null,
  updated_at: "2026-08-30T00:00:00Z",
  ...overrides,
});

describe("Gate 2.6 progress presentation", () => {
  it("renders selection steps and legacy selection without calling either frames", () => {
    expect(stageProgressText(progress({ completed_units: 0 }))).toContain("1 / 5");
    expect(stageProgressText(progress({ unit_type: "selection_invocation", total_units: 1 }))).not.toMatch(/frame/i);
  });

  it("renders real N/R chunk and selection observer metadata", () => {
    const novelty = activeProgressPresentation(progress({
      stage: "SCORING", unit_type: "quality_eligible_u_frames_scored", total_units: 6000,
      substage: "scoring_novelty", current_frame_start_index: 1, current_frame_end_index: 256,
      current_frame_total: 6000, batch_index: 1, total_batches: 24,
    }));
    expect(novelty?.meta).toContain("1");
    expect(novelty?.meta).toContain("256");
    expect(novelty?.meta).toContain("Batch 1/24");

    const constraints = activeProgressPresentation(progress({
      substage: "selection_constraints", current_frame_index: 742, current_frame_total: 1500,
      substage_completed_units: 386, substage_total_units: 500,
    }));
    expect(constraints?.meta).toContain("742/1500");
    expect(constraints?.meta).toContain("386/500");
  });
});
