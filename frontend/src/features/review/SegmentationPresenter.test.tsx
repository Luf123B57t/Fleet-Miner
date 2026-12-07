import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { SegmentationPresenter } from "./SegmentationPresenter";

describe("SegmentationPresenter", () => {
  it("uses the source image as the RGB geometry anchor", () => {
    const markup = renderToStaticMarkup(<SegmentationPresenter sourceUrl="source" maskUrl="mask" mode="rgb" opacity={0.55} frameId="frame" legend={[]} />);
    expect(markup).toContain("segmentation-canvas");
    expect(markup).toContain("segmentation-source");
    expect(markup).not.toContain("segmentation-mask-overlay");
  });

  it("keeps the source anchor and shows an opaque standalone mask", () => {
    const markup = renderToStaticMarkup(<SegmentationPresenter sourceUrl="source" maskUrl="mask" mode="mask" opacity={0.15} frameId="frame" legend={[]} />);
    expect(markup).toContain("visibility:hidden");
    expect(markup).toContain("segmentation-mask-standalone");
    expect(markup).toContain("opacity:1");
    expect(markup).not.toContain("opacity:0.15");
  });

  it("places overlay opacity on the source-anchored mask layer", () => {
    const markup = renderToStaticMarkup(<SegmentationPresenter sourceUrl="source" maskUrl="mask" mode="overlay" opacity={0.55} frameId="frame" legend={[]} />);
    expect(markup).toContain("segmentation-mask-overlay");
    expect(markup).toContain("opacity:0.55");
  });

  it("renders only the supplied segmentation classes in the legend", () => {
    const markup = renderToStaticMarkup(<SegmentationPresenter sourceUrl="source" maskUrl="mask" mode="rgb" opacity={0.55} frameId="frame" legend={[{ class_id: 0, class_name: "wall", color: "#787878" }, { class_id: 2, class_name: "sky", color: "#06E6E6" }]} />);

    expect(markup).toContain("Chú thích lớp");
    expect(markup).toContain("wall");
    expect(markup).toContain("sky");
    expect(markup).toContain("background-color:#787878");
  });
});
