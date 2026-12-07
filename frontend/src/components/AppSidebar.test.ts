import { describe, expect, it } from "vitest";
import { currentStatusPath, isReviewPath } from "./AppSidebar";

describe("status sidebar navigation", () => {
  it("uses only the current route and has no fallback last-run target", () => {
    expect(currentStatusPath("/runs/run-123")).toBe("/runs/run-123");
    expect(currentStatusPath("/runs/run-123/review")).toBe("/runs/run-123");
    expect(currentStatusPath("/runs/new")).toBeNull();
    expect(currentStatusPath("/")).toBeNull();
  });

  it("treats the review destination as active for both history and a run review", () => {
    expect(isReviewPath("/history")).toBe(false);
    expect(isReviewPath("/review")).toBe(true);
    expect(isReviewPath("/runs/run-123/review")).toBe(true);
  });
});
