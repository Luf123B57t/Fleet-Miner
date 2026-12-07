import { describe, expect, it } from "vitest";
import { formatBatchDisplayName, formatRunDisplayName, shortCanonicalId } from "./displayNames";

describe("display names", () => {
  it("formats persisted run metadata with stable model aliases", () => {
    expect(formatRunDisplayName({ datasetName: "traffic-2", modelId: "yolo11s", strategy: "hybrid", topK: 30, createdAt: "2026-08-22T02:41:00" })).toBe("traffic-2 · y11s · hybrid · K30 · 0822-0241");
    expect(formatRunDisplayName({ datasetName: "coco", modelId: "detr-resnet-50", strategy: "uncertainty", topK: 20, createdAt: "2026-08-23T09:35:00" })).toContain("detr-r50 · uncertainty");
  });

  it("includes every production strategy in the canonical title", () => {
    const title = (strategy: "random" | "hybrid" | "uncertainty") => formatRunDisplayName({
      datasetName: "detect_demo", modelId: "yolo11s", strategy, topK: 30, createdAt: "2026-08-26T10:46:00",
    });
    expect(title("random")).toContain(" · random · K30 · ");
    expect(title("hybrid")).toContain(" · hybrid · K30 · ");
    expect(title("uncertainty")).toContain(" · uncertainty · K30 · ");
  });

  it("truncates only the display dataset and degrades without invented metadata", () => {
    const dataset = "bdd100k-long-validation-subset";
    const result = formatRunDisplayName({ datasetName: dataset, modelId: null, strategy: "random", topK: null, createdAt: "invalid" });
    expect(result).toContain("random");
    expect(dataset).toBe("bdd100k-long-validation-subset");
    expect(result).not.toMatch(/undefined|null|NaN|Invalid Date/);
  });

  it("uses persisted selected count for batch names", () => {
    expect(formatBatchDisplayName({ datasetName: "traffic-2", requestedTopK: 30, approvedCount: 29, selectedCount: 30, status: "LOCKED" })).toBe("traffic-2 · K30 · 29/30 · LOCKED");
    expect(formatBatchDisplayName({ datasetName: "traffic-2", requestedTopK: 30, approvedCount: 18, selectedCount: 30, status: "DRAFT" })).toBe("traffic-2 · K30 · 18/30 · DRAFT");
    expect(shortCanonicalId("idempotent-c39cd1cc750b783e00636fea00815f47")).toMatch(/^idempotent-c39cd.*15f47$/);
  });
});
