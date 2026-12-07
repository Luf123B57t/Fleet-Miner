import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ComparisonDashboard } from "./StrategyComparison";
import type { SelectionComparisonResponse } from "../../types/api";

const result: SelectionComparisonResponse = {
  run_id: "run", baseline_strategy: "random", target_strategy: "uncertainty", top_k: 30, candidate_pool_size: 110,
  signals: [
    { signal: "U", baseline_mean: .54, target_mean: .79, baseline_available: 30, target_available: 30 },
    { signal: "N", baseline_mean: .4, target_mean: .5, baseline_available: 30, target_available: 30 },
    { signal: "R", baseline_mean: .3, target_mean: .4, baseline_available: 30, target_available: 30 },
  ],
  posthoc_batch_value: { baseline: .448, target: .726, delta: .278, baseline_available: 30, target_available: 30 },
  value_distribution_baseline: { count: 30, minimum: .1, q1: .2, median: .4, q3: .6, maximum: .9 },
  value_distribution_target: { count: 30, minimum: .2, q1: .4, median: .6, q3: .8, maximum: 1 },
  high_value_capture: [
    { signal: "U", available: true, top_fraction: .2, high_value_count: 22, baseline_capture_count: 5, baseline_capture_rate: .5, target_capture_count: 10, target_capture_rate: 1 },
    { signal: "N", available: false, top_fraction: .2, high_value_count: 0, baseline_capture_count: 0, baseline_capture_rate: null, target_capture_count: 0, target_capture_rate: null },
    { signal: "R", available: true, top_fraction: .2, high_value_count: 22, baseline_capture_count: 4, baseline_capture_rate: .4, target_capture_count: 8, target_capture_rate: .8 },
  ],
  diversity: { baseline: .42, target: .67, delta: .25, baseline_available: 30, target_available: 30 },
  overlap: { baseline_only_count: 21, shared_count: 9, target_only_count: 21, jaccard: .176, baseline_only_ids: [], shared_ids: [], target_only_ids: [] },
  model_risk_distribution_baseline: { count: 30, minimum: .1, q1: .2, median: .4, q3: .6, maximum: .9 },
  model_risk_distribution_target: { count: 30, minimum: .2, q1: .4, median: .7, q3: .8, maximum: 1 },
  posthoc_value_is_selection_objective_for_target: false,
  reused: { candidate_pool: true, perception: true, embedding: true, scoring: true }, rerun: ["selection", "comparison_metrics"],
};

describe("StrategyComparison", () => {
  it("renders all comparison charts, help controls, and report numbers", () => {
    const markup = renderToStaticMarkup(<ComparisonDashboard result={result} />);
    for (const title of ["Tín hiệu trung bình của batch", "Giá trị tổng hợp của batch", "Phân phối giá trị", "Tỷ lệ bắt được frame giá trị cao", "Độ đa dạng của batch", "Mức độ trùng nhau", "Phân phối Model Risk"]) expect(markup).toContain(title);
    expect((markup.match(/aria-label="Giải thích biểu đồ"/g) ?? []).length).toBe(7);
    expect(markup).toContain("54 / 100");
    expect(markup).toContain("79 / 100");
    expect(markup).toContain("50%");
    expect(markup).toContain("0.420");
    expect(markup).toContain("9 / 30");
    expect(markup).toContain("17.6%");
  });
});
