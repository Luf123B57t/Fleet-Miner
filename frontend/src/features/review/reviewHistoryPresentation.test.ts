import { describe, expect, it } from "vitest";
import { reviewActionLabel, reviewableRuns } from "./reviewHistoryPresentation";
import type { RunHistoryItem } from "../../types/api";

const row = (overrides: Partial<RunHistoryItem> = {}): RunHistoryItem => ({ run_id: "run", created_at: "", status: "completed", dataset_id: "dataset", dataset_name: "Dataset", dataset_type: null, task: "detection", model_id: "model", model_family: null, model_version: null, top_k: 3, strategy: "hybrid", current_stage: null, review: { available: true, ready: true, selected_count: 3, reviewed_count: 0, approved_count: 0, rejected_count: 0, pending_count: 3, review_started_at: null, review_updated_at: null, batch_id: null, batch_status: "DRAFT", labeling_job_id: null, labeling_state: null }, ...overrides });

describe("review history presentation", () => {
  it("filters only persisted reviewable runs and selects the appropriate action", () => {
    const locked = row({ run_id: "locked", review: { ...row().review, batch_status: "LOCKED", reviewed_count: 3, pending_count: 0 } });
    expect(reviewableRuns([row(), locked, row({ run_id: "none", review: { ...row().review, available: false } })], "detection", "").map((item) => item.run_id)).toEqual(["run", "locked"]);
    expect(reviewActionLabel(row())).toBe("Bắt đầu duyệt →");
    expect(reviewActionLabel(locked)).toBe("Xem lại →");
  });
});
