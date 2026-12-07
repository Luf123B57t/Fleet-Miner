import { afterEach, describe, expect, it, vi } from "vitest";
import { compareRandomSelection, fetchReviewArtifact, getReviewCandidate, getReviewSummary, listReviewCandidates, saveReviewDecision } from "./review";

afterEach(() => vi.unstubAllGlobals());

const ok = (payload: unknown) => new Response(JSON.stringify(payload), { status: 200 });

describe("Review API boundary", () => {
  it("uses the frozen read paths and preserves backend ordering payloads", async () => {
    const fetch = vi.fn()
      .mockResolvedValueOnce(ok({ run_id: "run-1", ready: true, candidate_count: 2, reviewed_count: 0, approved_count: 0, rejected_count: 0, pending_count: 2, editable: true, locked: false }))
      .mockResolvedValueOnce(ok({ run_id: "run-1", offset: 0, limit: 50, total: 2, candidates: [{ run_id: "run-1", dataset_id: "ds", frame_id: "b", rank: 1, reason_codes: ["HIGH_UNCERTAINTY"], decision: "PENDING", decision_version: 0, preview_available: false, available_artifact_types: [] }] }))
      .mockResolvedValueOnce(ok({ candidate: { run_id: "run-1", dataset_id: "ds", frame_id: "b", rank: 1, reason_codes: [], decision: "PENDING", decision_version: 0, preview_available: false, available_artifact_types: [] }, metadata: {}, task: "detection", prediction: {}, scores: { novelty: null }, decision: { decision: "PENDING", reject_reason: null, note: null, reviewer_id: null, version: 0, created_at: null, updated_at: null }, artifacts: [] }));
    vi.stubGlobal("fetch", fetch);
    await getReviewSummary("run-1"); await listReviewCandidates("run-1", 0, 50); await getReviewCandidate("run-1", "b", "ds");
    expect(fetch.mock.calls.map(([path]) => path)).toEqual([
      "/api/runs/run-1/review",
      "/api/runs/run-1/review/candidates?offset=0&limit=50",
      "/api/runs/run-1/review/candidates/b?dataset_id=ds",
    ]);
    expect(fetch.mock.calls[0][1]).toMatchObject({ headers: { "X-Actor-Id": "react-demo-engineer", "X-Actor-Role": "PERCEPTION_ENGINEER" } });
  });

  it("sends decision vocabulary, expected version, actor, and idempotency", async () => {
    const fetch = vi.fn().mockImplementation(() => Promise.resolve(ok({ decision: "REJECT", reject_reason: "bad frame", note: null, reviewer_id: "react-demo-user", version: 1, created_at: null, updated_at: null })));
    vi.stubGlobal("fetch", fetch);
    await saveReviewDecision("run-1", "frame-1", "ds", { decision: "REJECT", reject_reason: "bad frame", note: null, expected_version: 0 }, "decision-key");
    expect(fetch).toHaveBeenCalledWith("/api/runs/run-1/review/candidates/frame-1/decision?dataset_id=ds", expect.objectContaining({ method: "PUT", headers: expect.objectContaining({ "Idempotency-Key": "decision-key", "X-Actor-Id": "react-demo-engineer", "X-Actor-Role": "PERCEPTION_ENGINEER" }) }));
    expect(JSON.parse(fetch.mock.calls[0][1].body as string)).toMatchObject({ decision: "REJECT", expected_version: 0 });
    await saveReviewDecision("run-1", "frame-1", "ds", { decision: "PENDING", reject_reason: null, note: "Xem lại sau", expected_version: 1 }, "pending-key");
    expect(JSON.parse(fetch.mock.calls[1][1].body as string)).toMatchObject({ decision: "PENDING", reject_reason: null, note: "Xem lại sau", expected_version: 1 });
  });

  it("posts the selected comparison target without creating a new run", async () => {
    const fetch = vi.fn().mockResolvedValue(ok({ run_id: "run-1", baseline_strategy: "random", target_strategy: "hybrid" }));
    vi.stubGlobal("fetch", fetch);
    await compareRandomSelection("run-1", "hybrid");
    expect(fetch).toHaveBeenCalledWith("/api/runs/run-1/review/comparisons", expect.objectContaining({ method: "POST" }));
    expect(JSON.parse(fetch.mock.calls[0][1].body as string)).toEqual({ strategy: "hybrid" });
  });

  it("fetches opaque artifact bytes through the actor header", async () => {
    const fetch = vi.fn().mockResolvedValue(new Response(new Blob(["png"]), { status: 200 }));
    vi.stubGlobal("fetch", fetch);
    await fetchReviewArtifact("run-1", "frame/1", "ds 1", "source");
    expect(fetch.mock.calls[0][0]).toBe("/api/runs/run-1/review/candidates/frame%2F1/artifacts/source?dataset_id=ds%201");
    expect(fetch.mock.calls[0][1]).toMatchObject({ headers: { Accept: "image/*", "X-Actor-Id": "react-demo-engineer", "X-Actor-Role": "PERCEPTION_ENGINEER" } });
  });

  it("preserves conflict and lock status codes for UI state", async () => {
    const fetch = vi.fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ detail: "conflict" }), { status: 409 }))
      .mockResolvedValueOnce(new Response(JSON.stringify({ detail: "locked" }), { status: 423 }));
    vi.stubGlobal("fetch", fetch);
    const payload = { decision: "APPROVE" as const, reject_reason: null, note: null, expected_version: 0 };
    await expect(saveReviewDecision("run", "frame", "dataset", payload, "k1")).rejects.toMatchObject({ status: 409 });
    await expect(saveReviewDecision("run", "frame", "dataset", payload, "k2")).rejects.toMatchObject({ status: 423 });
  });
});
