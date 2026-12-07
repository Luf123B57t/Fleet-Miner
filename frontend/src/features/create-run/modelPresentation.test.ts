import { describe, expect, it } from "vitest";
import { formatModelRiskMethod } from "./modelPresentation";

describe("model risk presentation", () => {
  it.each([
    ["lius", "LIUS"],
    ["tta_relative_disagreement", "TTA Relative Disagreement"],
    ["tta_detection_disagreement", "TTA Detection Disagreement"],
    ["pixel_entropy_gmm_all", "Pixel Entropy + GMM-All"],
  ])("formats %s", (value, expected) => expect(formatModelRiskMethod(value)).toBe(expected));
});
