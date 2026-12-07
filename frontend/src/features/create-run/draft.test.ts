import { describe, expect, it, vi } from "vitest";
import { CREATE_RUN_DRAFT_KEY, CREATE_RUN_DRAFT_VERSION, clearCreateRunDraft, invalidateCreateRunDependencies, loadCreateRunDraft, restoredCreateRunStep, saveCreateRunDraft, type StorageLike } from "./draft";
import { defaultDatasetDraft, defaultModelDraft, defaultSelectionDraft } from "./workflow";

function memoryStorage(): StorageLike & { value: string | null } {
  let value: string | null = null;
  return { get value() { return value; }, getItem: () => value, setItem: (_key, next) => { value = next; }, removeItem: () => { value = null; } };
}
const draft = () => ({ step: 3, model: { ...defaultModelDraft, task: "detection" as const, modelId: "yolo11s", modelFamily: "YOLO", modelVersion: "v11", checkpointRef: "/models/yolo.pt", device: "CUDA" as const }, dataset: { ...defaultDatasetDraft, rootPath: "/data/fleet", organization: "SEPARATE" as const, labeledSourceDatasetId: "labels-1", annotationDialect: "YOLO_DETECTION_TXT_V1" }, selection: { ...defaultSelectionDraft, topK: 25, seed: 7, referenceMode: "new" as const, newReferenceName: "known", newReferenceRootPath: "/refs/known", weights: { uncertainty: .6, novelty: .1, rarity: .3 } } });

describe("Create Run session draft", () => {
  it("survives a remount/reload simulation with only bounded inputs", () => {
    const target = memoryStorage(); saveCreateRunDraft(draft(), target);
    expect(loadCreateRunDraft(target)).toMatchObject(draft());
  });
  it("retains a Depth checkpoint path without restoring verification truth", () => {
    const target = memoryStorage(); const depth = { ...draft(), model: { ...defaultModelDraft, task: "depth" as const, modelId: "depth-anything-v2-small", modelFamily: "Depth Anything", modelVersion: "v2-small", checkpointRef: "F:\\PAST\\VinUni\\BUILD_PHASE\\test_data\\depth-anything-v2-small" } };
    saveCreateRunDraft(depth, target);
    expect(loadCreateRunDraft(target)?.model.checkpointRef).toBe(depth.model.checkpointRef);
    expect(loadCreateRunDraft(target)).not.toHaveProperty("verification");
  });
  it("restores a saved Random baseline strategy", () => {
    const target = memoryStorage(); saveCreateRunDraft({ ...draft(), selection: { ...draft().selection, strategy: "random" } }, target);
    expect(loadCreateRunDraft(target)?.selection.strategy).toBe("random");
  });
  it("ignores malformed JSON and unsupported versions", () => {
    const target = memoryStorage(); target.setItem(CREATE_RUN_DRAFT_KEY, "{"); expect(loadCreateRunDraft(target)).toBeNull();
    target.setItem(CREATE_RUN_DRAFT_KEY, JSON.stringify({ ...draft(), version: CREATE_RUN_DRAFT_VERSION + 1 })); expect(loadCreateRunDraft(target)).toBeNull();
  });
  it("does not restore stored verification or preflight truth", () => {
    const target = memoryStorage(); target.setItem(CREATE_RUN_DRAFT_KEY, JSON.stringify({ ...draft(), version: CREATE_RUN_DRAFT_VERSION, verification: { verified: true }, preflight: { ready: true, effective_weights: { uncertainty: 1 } }, calibration: { status: "ready" } }));
    const restored = loadCreateRunDraft(target);
    expect(restored).not.toHaveProperty("verification"); expect(restored).not.toHaveProperty("preflight"); expect(restored).not.toHaveProperty("calibration");
    expect(restoredCreateRunStep(restored, { verified: false, partitionReady: false, preflightReady: false })).toBe(1);
  });
  it("clears only when explicitly requested", () => { const target = memoryStorage(); saveCreateRunDraft(draft(), target); clearCreateRunDraft(target); expect(target.getItem(CREATE_RUN_DRAFT_KEY)).toBeNull(); });
  it("applies dependency invalidation for model, dataset, and selection changes", () => {
    for (const [kind, expected] of [["model", [1, 1, 1]], ["dataset", [0, 1, 1]], ["selection", [0, 0, 1]]] as const) {
      const verification = vi.fn(); const partition = vi.fn(); const preflight = vi.fn();
      invalidateCreateRunDependencies(kind, { clearVerification: verification, clearPartition: partition, clearPreflight: preflight });
      expect([verification.mock.calls.length, partition.mock.calls.length, preflight.mock.calls.length]).toEqual(expected);
    }
  });
});
