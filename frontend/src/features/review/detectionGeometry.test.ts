import { describe, expect, it } from "vitest";
import { xyxyPixelGeometry } from "./detectionGeometry";

describe("XYXY pixel detection geometry", () => {
  it("maps a pixel box to the displayed image", () => {
    expect(xyxyPixelGeometry([320, 140, 654, 616], 1600, 900, { left: 0, top: 0, width: 800, height: 450 }, { left: 0, top: 0, width: 800, height: 450 })).toEqual({ left: 160, top: 70, width: 167, height: 238 });
  });
  it("uses the image rectangle rather than its preview container", () => {
    expect(xyxyPixelGeometry([320, 140, 654, 616], 1600, 900, { left: 100, top: 87.5, width: 800, height: 450 }, { left: 0, top: 0, width: 1000, height: 625 })).toEqual({ left: 260, top: 157.5, width: 167, height: 238 });
  });
});
