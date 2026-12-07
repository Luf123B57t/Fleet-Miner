import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { ReviewSummaryResponse } from "../../types/api";
import { ReviewSummary } from "./ReviewSummary";

const summary = (overrides: Partial<ReviewSummaryResponse> = {}): ReviewSummaryResponse => ({
  run_id: "run-1", ready: true, requested_top_k: 10, candidate_count: 10,
  reviewed_count: 0, approved_count: 0, rejected_count: 0, pending_count: 10,
  editable: true, locked: false, ...overrides,
});

describe("Review selection summary", () => {
  it("shows persisted selected and requested counts", () => {
    const markup = renderToStaticMarkup(<ReviewSummary summary={summary()} />);
    expect(markup).toContain("Đã chọn</span><strong>10 / 10 ảnh");
  });

  it("warns when persisted selection is short of requested Top-K", () => {
    const markup = renderToStaticMarkup(<ReviewSummary summary={summary({ candidate_count: 9, pending_count: 9 })} />);
    expect(markup).toContain("Chỉ 9/10 ảnh đáp ứng các ràng buộc lựa chọn.");
  });
});
