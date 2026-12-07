import { describe, expect, it } from "vitest";
import { canEdit, decisionLabel, duplicateLabel, nextCandidateIndex, nestedNumber, preselectionRankLabel, quotaLabel, rejectReasonForRequest, rejectReasonValueFromPersisted, scoreLevel, scoreTo100, selectionRouteLabel, temporalLabel } from "./reviewPresentation";

describe("Review presentation rules", () => {
  it("keeps nullable Novelty unavailable instead of zero", () => {
    expect(nestedNumber({ novelty: null }, "novelty")).toBeNull();
    expect(decisionLabel.PENDING).toBe("Chưa duyệt");
  });

  it("uses server list order for adjacent navigation", () => {
    const items = [{ decision: "APPROVE" as const }, { decision: "PENDING" as const }];
    expect(nextCandidateIndex(items, 0, 1)).toBe(1);
    expect(nextCandidateIndex(items, 1, 1)).toBeNull();
  });

  it("disables writes while stale, locked, or not editable", () => {
    const summary = { editable: true, locked: false } as Parameters<typeof canEdit>[0];
    expect(canEdit(summary, false, false)).toBe(true);
    expect(canEdit(summary, true, false)).toBe(false);
  });

  it("only transforms persisted signal values for presentation", () => {
    expect(scoreTo100(.846)).toBe(85);
    expect(scoreLevel(.846)).toBe("Rất cao");
    expect(scoreTo100(null)).toBeNull();
    expect(selectionRouteLabel("HYBRID_RARE_CASE_RESCUE")).toBe("Rare-case");
    expect(quotaLabel(true, true)).toBe("Class + nhóm");
    expect(temporalLabel("PASSED")).toBe("✓ Qua");
    expect(duplicateLabel("UNIQUE")).toBe("✓ Qua");
    expect(duplicateLabel("SUPPRESSED", "FIXED_K_RELAXED_COSINE_DEDUP")).toBe("⚠ Được giữ để đủ K");
  });

  it("labels persisted, historic, and partial preselection evidence without inventing a rank", () => {
    expect(preselectionRankLabel(10, 100)).toBe("#10 / 100");
    expect(preselectionRankLabel(null, null)).toBe("Run cũ · chưa lưu thứ hạng");
    expect(preselectionRankLabel(10, null)).toBe("#10");
  });

  it("maps preset and legacy rejection reasons without changing the API contract", () => {
    expect(rejectReasonForRequest("DUPLICATE", "")).toBe("Ảnh trùng hoặc gần trùng");
    expect(rejectReasonForRequest("", "")).toBeNull();
    expect(rejectReasonForRequest("OTHER", "")).toBeNull();
    expect(rejectReasonForRequest("OTHER", "Ảnh bị che quá nhiều")).toBe("Ảnh bị che quá nhiều");
    expect(rejectReasonValueFromPersisted("Ảnh trùng hoặc gần trùng")).toEqual({ code: "DUPLICATE", custom: "" });
    expect(rejectReasonValueFromPersisted("Biển số bị cắt")).toEqual({ code: "OTHER", custom: "Biển số bị cắt" });
  });
});
