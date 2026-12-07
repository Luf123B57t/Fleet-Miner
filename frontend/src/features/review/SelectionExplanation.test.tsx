import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { SelectionExplanation } from "./SelectionExplanation";
import type { ReviewCandidateDetailResponse } from "../../types/api";

const detail = (fallbackReason: string | null, similarity: number | null) => ({
  candidate: {
    run_id: "run", dataset_id: "dataset", frame_id: "frame", rank: 1, reason_codes: ["HIGH_UNCERTAINTY"], decision: "PENDING", decision_version: 1,
    preview_available: true, available_artifact_types: [], task: "detection", canonical_output_available: true, final_score: .9, base_priority_score: .9, artifacts: [],
    score_evidence: { model_risk: { raw: .9, normalized: .9, method: "test", status: "OK" }, novelty: null, rarity: null },
    selection_evidence: { preselection_rank: 1, preselection_pool_size: 12, final_rank: 1, base_priority_score: .9, rare_case: { used: false, normalized: null, route: null }, batch_refinement: { duplicate_status: fallbackReason ? "SUPPRESSED" : "UNIQUE", similarity, diversity_score: .4, temporal_status: "PASSED", class_quota: false, cluster_quota: false }, fallback_reason: fallbackReason },
  },
  metadata: {}, task: "detection", prediction: {}, scores: {}, decision: { decision: "PENDING", reject_reason: null, note: null, reviewer_id: null, version: 1, created_at: null, updated_at: null }, artifacts: [], provenance: {},
}) as ReviewCandidateDetailResponse;

describe("SelectionExplanation", () => {
  it("keeps a strict unique frame as passed", () => {
    expect(renderToStaticMarkup(<SelectionExplanation detail={detail(null, null)} />)).toContain("✓ Qua");
  });

  it("explains a relaxed cosine duplicate without claiming it passed dedup", () => {
    const markup = renderToStaticMarkup(<SelectionExplanation detail={detail("FIXED_K_RELAXED_COSINE_DEDUP", .991)} />);
    expect(markup).toContain("⚠ Được giữ để đủ K");
    expect(markup).not.toContain("Gần trùng <b>✓ Qua");
    expect(markup).toContain("99.1%");
  });
  it("shows Random sampling evidence without Hybrid filtering", () => {
    const random = detail(null, null);
    random.candidate.reason_codes = ["RANDOM_BASELINE"];
    random.candidate.final_score = null;
    random.candidate.selection_evidence = {
      ...random.candidate.selection_evidence, strategy: "random", seed: 42, requested_top_k: 6,
      candidate_pool_size: 12, sampling_probability: .5,
      rare_case: { used: false, normalized: null, route: "RANDOM_UNIFORM" },
    };
    const markup = renderToStaticMarkup(<SelectionExplanation detail={random} />);
    expect(markup).toContain("RANDOM BASELINE");
    expect(markup).toContain("Thứ tự lấy mẫu");
    expect(markup).toContain("Seed");
    expect(markup).toContain("50%");
    expect(markup).toContain("CHỈ THAM KHẢO");
    expect(markup).toContain("QUY TẮC BASELINE");
    expect(markup).not.toContain("SÀNG LỌC BATCH");
  });
});
