import { describe, expect, it } from "vitest";
import {
  autoMapCanonicalManifestHeaders, buildCreateRunRequest, buildDatasetIndexRequest, canContinueDataset, catalogSelectionIsStillValid, datasetDraftFromReuse,
  defaultDatasetDraft, defaultModelDraft, defaultSelectionDraft, isModelStepReady, isRunnableModelDraft, modelDraftForFamily,
  joinServerPath, modelDraftForTask, modelDraftForVersion, preflightRequestKey, reconcileModelForDatasetCapabilities, selectedCatalogVersion, selectionForStrategy, validateSelection, verificationRequestKey,
} from "./workflow";
import type { DatasetIndexResponse, ModelCatalogResponse, RunPreflightResponse } from "../../types/api";
import type { SelectionPoolContext } from "./workflow";

const catalog: ModelCatalogResponse = { tasks: [
  { task: "detection", label: "Object Detection", families: [
    { family: "YOLO", label: "YOLO", available: true, versions: [
      { version: "v8", label: "YOLOv8", available: false, model_id: null, uncertainty_method: null, calibration_required: null, unavailable_reason: "not_implemented" },
      { version: "v11", label: "YOLOv11", available: true, model_id: "yolo11s", uncertainty_method: "lius", calibration_required: true, unavailable_reason: null },
      { version: "v13", label: "YOLOv13", available: false, model_id: null, uncertainty_method: null, calibration_required: null, unavailable_reason: "not_implemented" },
    ] },
    { family: "DETR", label: "DETR", available: true, versions: [
      { version: "detr", label: "DETR", available: true, model_id: "detr-resnet-50", uncertainty_method: "tta_detection_disagreement", calibration_required: false, unavailable_reason: null },
      { version: "rt-detr", label: "RT-DETR", available: false, model_id: null, uncertainty_method: null, calibration_required: null, unavailable_reason: "not_implemented" },
    ] },
  ] },
  { task: "segmentation", label: "Segmentation", families: [{ family: "SegFormer", label: "SegFormer", available: true, versions: [{ version: "b0-ade512", label: "B0 / ADE512", available: true, model_id: "segformer-b0-ade512", uncertainty_method: "pixel_entropy_gmm_all", calibration_required: true, unavailable_reason: null }] }] },
  { task: "depth", label: "Depth", families: [{ family: "Depth Anything", label: "Depth Anything", available: true, versions: [{ version: "v2-small", label: "V2 Small", available: true, model_id: "depth-anything-v2-small", uncertainty_method: "tta_relative_disagreement", calibration_required: true, unavailable_reason: null }] }] },
] };

const indexed = (overrides: Partial<DatasetIndexResponse> = {}): DatasetIndexResponse => ({
  dataset_id: "dataset-a", valid_frame_count: 4, invalid_frame_count: 1, total_frame_count: 5, compatibility: "CORE", core_compatible: true, full_compatible: false,
  field_availability: {}, limitations: [], validation_issues: [], ...overrides,
});
const yoloDraft = () => modelDraftForVersion(modelDraftForFamily(modelDraftForTask(defaultModelDraft, "detection"), "YOLO"), catalog.tasks[0].families[0].versions[1]);
const readiness = (overrides: Partial<RunPreflightResponse> = {}): RunPreflightResponse => ({
  ready: true, checks: [{ code: "MODEL_READY_FROM_BACKEND", status: "ready", blocking: true }], blocking_reasons: [], dataset: { dataset_id: "dataset-a", valid_frame_count: 4 },
  model: { task: "detection", family: "YOLO", version: "v11", label: "YOLOv11", available: true, model_id: "yolo11s", uncertainty_method: "lius", calibration_required: true },
  model_risk: { method: "lius", calibration_required: true, calibration_status: "ready" }, novelty: { status: "disabled", reason: "KNOWN_REFERENCE_ABSENT" },
  selection: { top_k: 4, strategy: "hybrid", seed: 42, requested_weights: { uncertainty: .5, novelty: .3, rarity: .2, quality: 0 }, effective_weights: { uncertainty: 5 / 7, novelty: null, rarity: 2 / 7, quality: 0 } }, ...overrides,
});

describe("Create Run workflow contracts", () => {
  it("maps supported dataset sources and only trusts backend index results", () => {
    expect(buildDatasetIndexRequest({ ...defaultDatasetDraft, builtin: "BDD100K", rootPath: "/data/bdd" })).toMatchObject({ source_type: "BDD100K", root_uri: "/data/bdd" });
    expect(canContinueDataset(indexed())).toBe(true);
    expect(canContinueDataset(indexed({ valid_frame_count: 0 }))).toBe(false);
  });

  it("reconstructs saved manifest mappings without exposing profile identity", () => {
    const draft = datasetDraftFromReuse(defaultDatasetDraft, {
      dataset_id: "saved-manifest", name: "saved-manifest", source_type: "MANIFEST_JSONL", root_uri: "F:/data/fleet",
      manifest_uri: "F:/data/fleet/frames.jsonl",
      metadata_mapping: { profile_id: "developer-saved-manifest", image_uri: "image_path", native_id: "id", scene: "scene", timestamp: "ts", camera_channel: "camera" },
    });

    expect(draft).toMatchObject({ datasetName: "saved-manifest", rootPath: "F:/data/fleet", manifestPath: "F:/data/fleet/frames.jsonl", imageUri: "image_path", frameId: "id", scene: "scene", timestamp: "ts", cameraChannel: "camera" });
    expect(buildDatasetIndexRequest(draft).metadata_mapping).toMatchObject({ image_uri: "image_path", native_id: "id", scene: "scene", timestamp: "ts", camera_channel: "camera" });
  });

  it("derives custom Folder image and label roots from one server-visible root", () => {
    expect(joinServerPath("F:\\data\\fleet", "images")).toBe("F:\\data\\fleet\\images");
    expect(joinServerPath("/workspace/data/fleet/", "labels")).toBe("/workspace/data/fleet/labels");
    expect(joinServerPath(' "F:\\data\\fleet" ', "images")).toBe("F:\\data\\fleet\\images");
    expect(() => joinServerPath('"F:\\data', "images")).toThrow(/ngoặc kép/);
  });

  it("reconciles an incompatible saved model only when the dataset has one known task", () => {
    const saved = { ...yoloDraft(), checkpointRef: "F:/models/yolo.pt", device: "CUDA" as const, batchSize: 1, confidenceThreshold: 0.7 };
    expect(reconcileModelForDatasetCapabilities(saved, ["depth"])).toEqual({
      ...saved, task: "depth", modelId: "", modelFamily: "", modelVersion: "", checkpointRef: "",
    });
    expect(reconcileModelForDatasetCapabilities(saved, ["depth", "segmentation"])).toBe(saved);
    expect(reconcileModelForDatasetCapabilities(saved, ["detection"])).toBe(saved);
  });

  it("uses catalog model identity internally and preserves selection across catalog reorder", () => {
    const model = { ...yoloDraft(), checkpointRef: "/srv/yolo.pt" };
    const request = buildCreateRunRequest(defaultDatasetDraft, indexed(), model, defaultSelectionDraft);
    expect(request.model).toMatchObject({ model_id: "yolo11s", model_family: "YOLO", model_version: "v11" });
    expect(selectedCatalogVersion(catalog, model)?.label).toBe("YOLOv11");
    const reordered = { tasks: [...catalog.tasks].reverse().map((task) => ({ ...task, families: [...task.families].reverse() })) };
    expect(catalogSelectionIsStillValid(reordered, model)).toBe(true);
  });

  it("sends canonical Hybrid SoftQuota configuration without runtime context", () => {
    const request = buildCreateRunRequest(defaultDatasetDraft, indexed(), { ...yoloDraft(), checkpointRef: "/srv/yolo.pt" }, defaultSelectionDraft);
    expect(request.selection).toMatchObject({
      strategy: "hybrid", config_version: "hybrid-v1",
      weights: { uncertainty: .5, novelty: .3, rarity: .2, quality: 0 },
      constraints: {
        candidate_multiplier: 3, cosine_duplicate_threshold: .98, deterministic_fallback: true,
        soft_quota: {
          policy: "deficit_aware_class_cluster_v1", config_version: "soft-quota-v1",
          class_enabled: true, class_max_fraction: .2,
          cluster_enabled: true, cluster_max_fraction: .1,
          cluster_min_per_target_cluster: 1,
          condition_enabled: false, business_priority_enabled: false,
        },
      },
    });
    expect(request.selection.constraints).not.toHaveProperty("soft_quota_context");
  });

  it("builds a run from the persisted saved dataset identity without an index result", () => {
    const request = buildCreateRunRequest(defaultDatasetDraft, "traffic-2", { ...yoloDraft(), checkpointRef: "/srv/yolo.pt" }, defaultSelectionDraft);
    expect(request.dataset_id).toBe("traffic-2");
    expect(request.name).toBe("traffic-2-hybrid");
  });

  it("includes only the durable backend partition in a new run request", () => {
    const request = buildCreateRunRequest(defaultDatasetDraft, indexed(), { ...yoloDraft(), checkpointRef: "/srv/yolo.pt" }, defaultSelectionDraft, "partition-1");
    expect(request.partition_id).toBe("partition-1");
    expect(request).not.toHaveProperty("calibration_split_id");
  });

  it("keeps unavailable catalog versions visible but not runnable", () => {
    const yolo = catalog.tasks[0].families[0];
    const unavailable = modelDraftForVersion(modelDraftForFamily(defaultModelDraft, "YOLO"), yolo.versions[0]);
    expect(selectedCatalogVersion(catalog, unavailable)?.available).toBe(false);
    expect(isRunnableModelDraft(catalog, { ...unavailable, checkpointRef: "/srv/ignored.pt" })).toBe(false);
    expect(isRunnableModelDraft(catalog, { ...yoloDraft(), checkpointRef: "/srv/yolo.pt" })).toBe(true);
  });
const selectionPool: SelectionPoolContext = { dataset_id: "depth2", indexed_frame_count: 24, labeled_frame_count: 12, unlabeled_frame_count: 12, organization: "MIXED" };

  it("clears checkpoint when the model identity changes", () => {
    const depth = modelDraftForVersion(modelDraftForFamily(modelDraftForTask(defaultModelDraft, "depth"), "Depth Anything"), catalog.tasks[2].families[0].versions[0]);
    expect(modelDraftForTask({ ...depth, checkpointRef: "F:\\depth-anything-v2-small" }, "detection").checkpointRef).toBe("");
  });

  it("invalidates readiness keys when the indexed dataset identity or executable checkpoint changes", () => {
    const model = { ...yoloDraft(), checkpointRef: "/srv/a.pt" };
    const first = buildCreateRunRequest(defaultDatasetDraft, indexed({ dataset_id: "dataset-a" }), model, defaultSelectionDraft);
    const reindexed = buildCreateRunRequest(defaultDatasetDraft, indexed({ dataset_id: "dataset-b" }), model, defaultSelectionDraft);
    const checkpointChanged = buildCreateRunRequest(defaultDatasetDraft, indexed({ dataset_id: "dataset-a" }), { ...model, checkpointRef: "/srv/b.pt" }, defaultSelectionDraft);
    expect(preflightRequestKey(first)).not.toBe(preflightRequestKey(reindexed));
    expect(preflightRequestKey(first)).not.toBe(preflightRequestKey(checkpointChanged));
  });

  it("binds verification evidence UI state to the exact task, model, checkpoint, and device", () => {
    const request = { model_id: "segformer-b1-ade512", checkpoint_ref: ' "F:/models/segformer" ', device: "CPU" as const, perception_task: "segmentation" as const };
    expect(verificationRequestKey(request)).toBe(verificationRequestKey({ ...request, checkpoint_ref: "F:/models/segformer" }));
    expect(verificationRequestKey(request)).not.toBe(verificationRequestKey({ ...request, model_id: "segformer-b2-ade512" }));
    expect(verificationRequestKey(request)).not.toBe(verificationRequestKey({ ...request, device: "CUDA" }));
  });

  it("uses structured fields and status, never readable messages, for model-step gating", () => {
    const version = catalog.tasks[0].families[0].versions[1];
    expect(isModelStepReady(version, readiness({ checks: [{ code: "BACKEND_MODEL_OK", status: "ready", blocking: true, message: "totally arbitrary words" }] }))).toBe(true);
    expect(isModelStepReady(version, readiness({ checks: [{ code: "MODEL_CHECKPOINT_UNAVAILABLE", status: "blocked", blocking: true, message: "success" }] }))).toBe(false);
    expect(isModelStepReady(version, readiness({ model_risk: { method: "lius", calibration_required: true, calibration_status: "blocked" }, checks: [] }))).toBe(false);
    expect(isModelStepReady(version, readiness({ checks: [{ code: "KNOWN_MEMORY_INVALID", status: "blocked", blocking: true }] }))).toBe(true);
    const detr = catalog.tasks[0].families[1].versions[0];
    expect(isModelStepReady(detr, readiness({ model: { task: "detection", family: "DETR", version: "detr", label: "DETR", available: true, model_id: "detr-resnet-50", uncertainty_method: "tta_detection_disagreement", calibration_required: false }, model_risk: { method: "tta_detection_disagreement", calibration_required: false, calibration_status: "not_required" } }))).toBe(true);
  });

  it("keeps Step 2 open for selection and embedding blockers while preserving backend readiness", () => {
    const detr = catalog.tasks[0].families[1].versions[0];
    const model = { task: "detection", family: "DETR", version: "detr", label: "DETR", available: true, model_id: "detr-resnet-50", uncertainty_method: "tta_detection_disagreement", calibration_required: false } as const;
    const risk = { method: "tta_detection_disagreement", calibration_required: false, calibration_status: "not_required" as const };
    const blocked = readiness({ ready: false, model, model_risk: risk, checks: [{ code: "TOP_K_EXCEEDS_DATASET", status: "blocked", blocking: true }, { code: "OPENCLIP_CHECKPOINT_UNAVAILABLE", status: "blocked", blocking: true }], blocking_reasons: ["TOP_K_EXCEEDS_DATASET", "OPENCLIP_CHECKPOINT_UNAVAILABLE"] });
    expect(isModelStepReady(detr, blocked)).toBe(true);
    expect(blocked.ready).toBe(false);
  });

  it("keeps Step 2 closed for unavailable models, checkpoint blockers, and required calibration blockers", () => {
    const detr = catalog.tasks[0].families[1].versions[0];
    expect(isModelStepReady(catalog.tasks[0].families[0].versions[2], readiness({ ready: false, model: { ...readiness().model, available: false }, blocking_reasons: ["UNSUPPORTED_MODEL_VERSION"] }))).toBe(false);
    expect(isModelStepReady(detr, readiness({ ready: false, checks: [{ code: "MODEL_CHECKPOINT_UNAVAILABLE", status: "blocked", blocking: true }] }))).toBe(false);
    expect(isModelStepReady(detr, readiness({ ready: false, model_risk: { method: "tta_detection_disagreement", calibration_required: true, calibration_status: "blocked" }, checks: [] }))).toBe(false);
    expect(isModelStepReady(detr, readiness({ model_risk: { method: "tta_detection_disagreement", calibration_required: false, calibration_status: "not_required" }, checks: [{ code: "KNOWN_REFERENCE", status: "disabled", blocking: false }] }))).toBe(true);
  });

  it("keeps requested weights local and uses a null effective novelty value from the server", () => {
    const request = buildCreateRunRequest(defaultDatasetDraft, indexed(), { ...yoloDraft(), checkpointRef: "/srv/yolo.pt" }, defaultSelectionDraft);
    expect(request.selection.weights).toMatchObject({ uncertainty: .5, novelty: .3, rarity: .2 });
    expect(readiness().selection.effective_weights.novelty).toBeNull();
  });

  it("sends a New Known Reference only through the real draft field", () => {
    const model = { ...yoloDraft(), checkpointRef: "/srv/yolo.pt" };
    expect(buildCreateRunRequest(defaultDatasetDraft, indexed(), model, { ...defaultSelectionDraft, referenceMode: "new" }, undefined, { reference_set_ref: "/srv/internal.json", reference_set_hash: "hash" }).reference_set_ref).toBe("/srv/internal.json");
    expect(buildCreateRunRequest(defaultDatasetDraft, indexed(), model, defaultSelectionDraft).reference_set_ref).toBeUndefined();
  });

  it("supports safe developer formats and canonical header mapping", () => {
    for (const [source, expected] of [["folder", "FOLDER"], ["csv", "MANIFEST_CSV"], ["json", "MANIFEST_JSON"], ["jsonl", "MANIFEST_JSONL"]] as const) {
      expect(buildDatasetIndexRequest({ ...defaultDatasetDraft, mode: "developer", developerSource: source, rootPath: "/data", manifestPath: source === "folder" ? "" : `frames.${source}`, imageUri: source === "folder" ? "" : "image_path" }).source_type).toBe(expected);
    }
    expect(autoMapCanonicalManifestHeaders(defaultDatasetDraft, ["image_uri", "frame_id", "scene_id", "timestamp", "camera_channel"])).toMatchObject({ imageUri: "image_uri", frameId: "frame_id" });
  });

  it("uses the backend candidate pool for Top-K validation", () => {
    const selection = { ...defaultSelectionDraft, topK: 8 };
    expect(validateSelection(selection, selectionPool)).toBeNull();
    expect(validateSelection({ ...selection, topK: 12 }, selectionPool)).toBeNull();
    expect(validateSelection({ ...selection, topK: 13 }, selectionPool)).toContain("tập ứng viên (12 frame)");
  });

  it("uses the candidate pool rather than deriving it in separate mode", () => {
    const separate: SelectionPoolContext = { dataset_id: "fleet", indexed_frame_count: 100, labeled_frame_count: 20, unlabeled_frame_count: 100, organization: "SEPARATE" };
    expect(validateSelection({ ...defaultSelectionDraft, topK: 100 }, separate)).toBeNull();
    expect(validateSelection({ ...defaultSelectionDraft, topK: 101 }, separate)).toContain("tập ứng viên (100 frame)");
  });

  it("supports Uncertainty with canonical U-only weights and restores Hybrid intent", () => {
    const selection = { ...defaultSelectionDraft, topK: 4 };
    expect(validateSelection(selection, selectionPool)).toBeNull();
    const uncertainty = selectionForStrategy({ ...selection, weights: { uncertainty: .6, novelty: .1, rarity: .3 } }, "uncertainty");
    expect(uncertainty.weights).toEqual({ uncertainty: 1, novelty: 0, rarity: 0 });
    expect(uncertainty.referenceMode).toBe("none");
    expect(validateSelection(uncertainty, selectionPool)).toBeNull();
    expect(selectionForStrategy(uncertainty, "hybrid").weights).toEqual({ uncertainty: .6, novelty: .1, rarity: .3 });
    const request = buildCreateRunRequest(defaultDatasetDraft, indexed(), { ...yoloDraft(), checkpointRef: "/srv/yolo.pt" }, uncertainty, undefined, { reference_set_ref: "/srv/ref.json", reference_set_hash: "ref-hash" });
    expect(request.selection).toMatchObject({ strategy: "uncertainty", weights: { uncertainty: 1, novelty: 0, rarity: 0, quality: 0 } });
    expect(request).not.toHaveProperty("reference_set_ref");
    const random = selectionForStrategy({ ...selection, weights: { uncertainty: .6, novelty: .1, rarity: .3 } }, "random");
    expect(validateSelection(random, selectionPool)).toBeNull();
    expect(random.weights).toEqual({ uncertainty: .5, novelty: .3, rarity: .2 });
    expect(selectionForStrategy(random, "hybrid").weights).toEqual({ uncertainty: .6, novelty: .1, rarity: .3 });
    const randomRequest = buildCreateRunRequest(defaultDatasetDraft, indexed(), { ...yoloDraft(), checkpointRef: "/srv/yolo.pt" }, random, undefined, { reference_set_ref: "/srv/ref.json", reference_set_hash: "ref-hash" });
    expect(randomRequest.selection).toMatchObject({ strategy: "random", config_version: "random-v1" });
    expect(randomRequest.reference_set_ref).toBe("/srv/ref.json");
  });
});
