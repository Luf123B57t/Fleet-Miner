import type {
  CreateRunRequest,
  DatasetIndexRequest,
  DatasetIndexResponse,
  DatasetReuseConfigResponse,
  DatasetSourceType,
  DatasetOrganization,
  ModelCatalogResponse,
  ModelFamilyCatalog,
  ModelVersionCatalog,
  PerceptionTask,
  RunPreflightResponse,
  VerifyModelRequest,
  AnnotationStatus,
  SelectionStrategy,
} from "../../types/api";
import { normalizeUserPathInput } from "../../pathInput";

export type DatasetMode = "builtin" | "developer";
export type DeveloperSource = "folder" | "csv" | "json" | "jsonl";
export type ReferenceMode = "none" | "saved" | "new";

export interface DatasetDraft {
  mode: DatasetMode;
  builtin: "nuScenes" | "BDD100K" | "Waymo Open";
  rootPath: string;
  datasetName: string;
  developerSource: DeveloperSource;
  manifestPath: string;
  imageUri: string;
  frameId: string;
  scene: string;
  timestamp: string;
  cameraChannel: string;
  annotationStatus: AnnotationStatus;
  annotationFormat: string;
  annotationPath: string;
  useForCalibration: boolean;
  simulationMode: boolean;
  organization: DatasetOrganization;
  annotationSourceType: string;
  annotationDialect: string;
  labeledSourceDatasetId: string;
}

export interface ModelDraft {
  task: PerceptionTask;
  modelId: string;
  modelFamily: string;
  modelVersion: string;
  checkpointRef: string;
  device: "AUTO" | "CPU" | "CUDA" | "MPS";
  batchSize: number;
  confidenceThreshold: number;
}

export interface SelectionDraft {
  strategy: SelectionStrategy;
  topK: number;
  seed: number;
  referenceMode: ReferenceMode;
  savedReferenceDatasetId: string;
  newReferenceName: string;
  newReferenceRootPath: string;
  weights: { uncertainty: number; novelty: number; rarity: number };
  hybridWeights?: { uncertainty: number; novelty: number; rarity: number };
}

export interface SelectionPoolContext {
  dataset_id: string;
  indexed_frame_count: number | null;
  labeled_frame_count: number;
  unlabeled_frame_count: number;
  organization: DatasetOrganization;
}

export const defaultDatasetDraft: DatasetDraft = {
  mode: "builtin", builtin: "BDD100K", rootPath: "", datasetName: "custom-dataset",
  developerSource: "folder", manifestPath: "", imageUri: "", frameId: "", scene: "", timestamp: "", cameraChannel: "",
  annotationStatus: "UNLABELED", annotationFormat: "", annotationPath: "", useForCalibration: false, simulationMode: false,
  organization: "MIXED", annotationSourceType: "folder", annotationDialect: "YOLO_DETECTION_TXT_V1", labeledSourceDatasetId: "",
};
export const defaultModelDraft: ModelDraft = {
  task: "detection", modelId: "", modelFamily: "", modelVersion: "", checkpointRef: "",
  device: "AUTO", batchSize: 1, confidenceThreshold: 0.25,
};
export const defaultSelectionDraft: SelectionDraft = {
  strategy: "hybrid", topK: 100, seed: 42, referenceMode: "none", savedReferenceDatasetId: "", newReferenceName: "", newReferenceRootPath: "",
  weights: { uncertainty: 0.5, novelty: 0.3, rarity: 0.2 },
};

const defaultHybridWeights = { uncertainty: 0.5, novelty: 0.3, rarity: 0.2 };

export function selectionForStrategy(draft: SelectionDraft, strategy: SelectionStrategy): SelectionDraft {
  if (strategy === "uncertainty") {
    return { ...draft, strategy, referenceMode: "none", hybridWeights: draft.strategy === "hybrid" ? { ...draft.weights } : draft.hybridWeights, weights: { uncertainty: 1, novelty: 0, rarity: 0 } };
  }
  if (strategy === "random") {
    return {
      ...draft,
      strategy,
      hybridWeights: draft.strategy === "hybrid" ? { ...draft.weights } : draft.hybridWeights,
      weights: { ...(draft.hybridWeights ?? defaultHybridWeights) },
    };
  }
  if (strategy === "hybrid") return { ...draft, strategy, weights: { ...(draft.hybridWeights ?? defaultHybridWeights) } };
  return { ...draft, strategy };
}

export function referenceDependencyChanged(previous: SelectionDraft, next: SelectionDraft): boolean {
  return previous.referenceMode !== next.referenceMode
    || previous.savedReferenceDatasetId !== next.savedReferenceDatasetId
    || previous.newReferenceName !== next.newReferenceName
    || previous.newReferenceRootPath !== next.newReferenceRootPath;
}

const builtinConfig: Record<DatasetDraft["builtin"], { sourceType: DatasetSourceType; name: string; camera: string }> = {
  nuScenes: { sourceType: "NUSCENES", name: "nuScenes", camera: "CAM_FRONT" },
  BDD100K: { sourceType: "BDD100K", name: "BDD100K", camera: "CAM_FRONT" },
  "Waymo Open": { sourceType: "WAYMO_OPEN", name: "Waymo Open", camera: "CAM_FRONT" },
};
const sourceTypeByDeveloper: Record<DeveloperSource, DatasetSourceType> = {
  folder: "FOLDER", csv: "MANIFEST_CSV", json: "MANIFEST_JSON", jsonl: "MANIFEST_JSONL",
};
const canonicalManifestMappings: ReadonlyArray<[keyof Pick<DatasetDraft, "imageUri" | "frameId" | "scene" | "timestamp" | "cameraChannel">, string]> = [
  ["imageUri", "image_uri"], ["frameId", "frame_id"], ["scene", "scene_id"], ["timestamp", "timestamp"], ["cameraChannel", "camera_channel"],
];

export function autoMapCanonicalManifestHeaders(draft: DatasetDraft, headers: Iterable<string>): DatasetDraft {
  const available = new Set(headers);
  const mapped = Object.fromEntries(canonicalManifestMappings.filter(([, header]) => available.has(header)).map(([field, header]) => [field, header]));
  return { ...draft, ...mapped };
}

export function buildDatasetIndexRequest(draft: DatasetDraft): DatasetIndexRequest {
  if (!draft.rootPath.trim()) throw new Error("Cần nhập đường dẫn dữ liệu.");
  if (draft.mode === "builtin") {
    const config = builtinConfig[draft.builtin];
    return { name: config.name, root_uri: normalizeUserPathInput(draft.rootPath), source_type: config.sourceType, camera: config.camera, schema_version: "1.0", skip_invalid_items: true, metadata_mapping: {} };
  }
  if (!draft.datasetName.trim()) throw new Error("Cần nhập tên dataset.");
  if (!draft.imageUri.trim() && draft.developerSource !== "folder") throw new Error("Cần ánh xạ trường image_uri trước khi kiểm tra.");
  if (draft.developerSource !== "folder" && !draft.manifestPath.trim()) throw new Error("Cần nhập đường dẫn Manifest.");
  const mapping: Record<string, string> = { profile_id: `developer-${draft.datasetName.trim().toLowerCase().replace(/\s+/g, "-")}` };
  [["image_uri", draft.imageUri], ["native_id", draft.frameId], ["scene", draft.scene], ["timestamp", draft.timestamp], ["camera_channel", draft.cameraChannel]].forEach(([key, value]) => {
    if (value.trim()) mapping[key] = value.trim();
  });
  return {
    name: draft.datasetName.trim(), root_uri: normalizeUserPathInput(draft.rootPath), source_type: sourceTypeByDeveloper[draft.developerSource],
    camera: draft.cameraChannel.trim() || "FRONT", schema_version: "1.0",
    manifest_uri: draft.developerSource === "folder" ? undefined : normalizeUserPathInput(draft.manifestPath), skip_invalid_items: true, metadata_mapping: mapping,
  };
}

export function datasetDraftFromReuse(current: DatasetDraft, reuse: DatasetReuseConfigResponse): DatasetDraft {
  const builtins = { NUSCENES: "nuScenes", BDD100K: "BDD100K", WAYMO_OPEN: "Waymo Open" } as const;
  const source = reuse.source_type ?? "FOLDER";
  if (source in builtins) return { ...current, mode: "builtin", builtin: builtins[source as keyof typeof builtins], datasetName: reuse.name };
  const mapping = reuse.metadata_mapping;
  return {
    ...current,
    mode: "developer",
    developerSource: source === "MANIFEST_CSV" ? "csv" : source === "MANIFEST_JSON" ? "json" : source === "MANIFEST_JSONL" ? "jsonl" : "folder",
    rootPath: reuse.root_uri,
    manifestPath: reuse.manifest_uri ?? "",
    datasetName: reuse.name,
    imageUri: mapping.image_uri ?? "",
    frameId: mapping.native_id ?? "",
    scene: mapping.scene ?? "",
    timestamp: mapping.timestamp ?? "",
    cameraChannel: mapping.camera_channel ?? "",
  };
}

/** Join a server-visible local path without depending on Node's browser-incompatible path module. */
export function joinServerPath(root: string, child: string): string {
  root = normalizeUserPathInput(root);
  const separator = root.includes("\\") && !root.includes("/") ? "\\" : "/";
  return `${root.replace(/[\\/]+$/, "")}${separator}${child}`;
}

export function canContinueDataset(result: DatasetIndexResponse | null): boolean { return result?.core_compatible === true && result.valid_frame_count > 0; }

export function validateSelection(selection: SelectionDraft, pool: SelectionPoolContext | null): string | null {
  if (selection.strategy !== "hybrid" && selection.strategy !== "uncertainty" && selection.strategy !== "random") return "Chiến lược này chưa được Fleet Miner hỗ trợ.";
  if (!Number.isInteger(selection.topK) || selection.topK <= 0) return "K phải là số nguyên dương.";
  if (pool && selection.topK > pool.unlabeled_frame_count) return `K không được lớn hơn tập ứng viên (${pool.unlabeled_frame_count} frame).`;
  if (!Number.isInteger(selection.seed) || selection.seed < 0) return "Seed phải là số nguyên không âm.";
  if ([selection.weights.uncertainty, selection.weights.novelty, selection.weights.rarity].some((weight) => !Number.isFinite(weight) || weight < 0 || weight > 1)) return "Trọng số phải nằm trong khoảng 0 đến 1.";
  if (selection.strategy === "uncertainty" && (selection.weights.uncertainty !== 1 || selection.weights.novelty !== 0 || selection.weights.rarity !== 0)) return "Uncertainty yêu cầu trọng số U=1, N=R=0.";
  return null;
}

export function catalogFamily(catalog: ModelCatalogResponse | null, task: PerceptionTask, family: string): ModelFamilyCatalog | undefined {
  return catalog?.tasks.find((item) => item.task === task)?.families.find((item) => item.family === family);
}

export function selectedCatalogVersion(catalog: ModelCatalogResponse | null, draft: ModelDraft): ModelVersionCatalog | undefined {
  return catalogFamily(catalog, draft.task, draft.modelFamily)?.versions.find((version) => version.version === draft.modelVersion);
}

export function catalogSelectionIsStillValid(catalog: ModelCatalogResponse, draft: ModelDraft): boolean {
  const version = selectedCatalogVersion(catalog, draft);
  return version?.available === true && version.model_id === draft.modelId;
}

export function modelDraftForTask(draft: ModelDraft, task: PerceptionTask): ModelDraft {
  return { ...draft, task, modelId: "", modelFamily: "", modelVersion: "", checkpointRef: "" };
}
export function reconcileModelForDatasetCapabilities(draft: ModelDraft, capabilities: PerceptionTask[]): ModelDraft {
  return capabilities.length === 1 && draft.task !== capabilities[0] ? modelDraftForTask(draft, capabilities[0]) : draft;
}
export function modelDraftForFamily(draft: ModelDraft, family: string): ModelDraft {
  return { ...draft, modelId: "", modelFamily: family, modelVersion: "", checkpointRef: "" };
}
export function modelDraftForVersion(draft: ModelDraft, version: ModelVersionCatalog): ModelDraft {
  return { ...draft, modelId: version.model_id ?? "", modelVersion: version.version, checkpointRef: "" };
}

export function isRunnableModelDraft(catalog: ModelCatalogResponse | null, draft: ModelDraft): boolean {
  const version = selectedCatalogVersion(catalog, draft);
  return version?.available === true && version.model_id === draft.modelId && draft.checkpointRef.trim().length > 0
    && draft.batchSize === 1 && draft.confidenceThreshold >= 0 && draft.confidenceThreshold <= 1;
}

const taskLabels: Record<PerceptionTask, string> = {
  detection: "Phát hiện đối tượng",
  segmentation: "Phân đoạn ngữ nghĩa",
  depth: "Bản đồ độ sâu",
};
export function taskCapabilityLabel(task: PerceptionTask): string { return taskLabels[task]; }
export function taskCapabilitiesLabel(capabilities: PerceptionTask[]): string {
  return capabilities.length ? capabilities.map(taskCapabilityLabel).join(", ") : "Chưa có tác vụ cố định";
}

export function buildCreateRunRequest(dataset: DatasetDraft, datasetIdentity: DatasetIndexResponse | string, model: ModelDraft, selection: SelectionDraft, partitionId?: string, knownReference?: { reference_set_ref: string; reference_set_hash: string } | null): CreateRunRequest {
  const datasetId = typeof datasetIdentity === "string" ? datasetIdentity : datasetIdentity.dataset_id;
  const manifestRef = dataset.mode === "developer" && dataset.developerSource !== "folder" ? dataset.manifestPath : dataset.rootPath;
  const configVersion = selection.strategy === "uncertainty" ? "uncertainty-v1" : selection.strategy === "random" ? "random-v1" : "hybrid-v1";
  const usesDiagnosticReference = selection.strategy === "hybrid" || selection.strategy === "random";
  return {
    name: `${datasetId}-${selection.strategy}`,
    dataset_id: datasetId,
    ...(partitionId ? { partition_id: partitionId } : {}),
    manifest_ref: manifestRef.trim() ? normalizeUserPathInput(manifestRef) : "",
    ...(usesDiagnosticReference && knownReference ? knownReference : {}),
    model: {
      model_version: model.modelVersion, device: model.device, batch_size: model.batchSize, perception_task: model.task,
      model_id: model.modelId, model_family: model.modelFamily, checkpoint_ref: model.checkpointRef.trim() ? normalizeUserPathInput(model.checkpointRef) : undefined,
      confidence_threshold: model.confidenceThreshold,
    },
    encoder: { encoder_name: "OpenCLIP-ViT-B-32", encoder_version: "v1", dimension: 512, normalized: true },
    quality: { skip_unreadable: true }, privacy: { mode: "PUBLIC_DATA", fail_closed: true },
    selection: {
      strategy: selection.strategy, top_k: selection.topK, seed: selection.seed, config_version: configVersion,
      weights: { ...selection.weights, quality: 0 },
      constraints: selection.strategy === "hybrid" ? {
        candidate_multiplier: 3.0,
        cosine_duplicate_threshold: 0.98,
        deterministic_fallback: true,
        soft_quota: {
          policy: "deficit_aware_class_cluster_v1",
          config_version: "soft-quota-v1",
          class_enabled: true,
          class_max_fraction: 0.20,
          cluster_enabled: true,
          cluster_max_fraction: 0.10,
          cluster_min_per_target_cluster: 1,
          condition_enabled: false,
          business_priority_enabled: false,
        },
      } : { deterministic_fallback: true },
    },
  };
}

function stableJson(value: unknown): string {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(stableJson).join(",")}]`;
  const object = value as Record<string, unknown>;
  return `{${Object.keys(object).sort().map((key) => `${JSON.stringify(key)}:${stableJson(object[key])}`).join(",")}}`;
}
export function preflightRequestKey(request: CreateRunRequest): string { return stableJson(request); }
export function verificationRequestKey(request: VerifyModelRequest): string {
  let checkpointRef = request.checkpoint_ref;
  try { checkpointRef = normalizeUserPathInput(checkpointRef); } catch { checkpointRef = checkpointRef.trim(); }
  return stableJson({ ...request, checkpoint_ref: checkpointRef });
}

const modelStepBlockingCodes = new Set([
  "MODEL_VERSION", "MODEL_ID_MISMATCH", "UNSUPPORTED_MODEL_PROFILE", "UNSUPPORTED_MODEL_VERSION",
  "CHECKPOINT", "MODEL_CHECKPOINT_UNAVAILABLE", "DEVICE", "DEVICE_UNAVAILABLE",
  "CALIBRATION", "LIUS_CALIBRATION_REQUIRED", "SEGMENTATION_CALIBRATION_REQUIRED",
  "U_CALIBRATION_UNAVAILABLE", "CALIBRATION_KIND_MISMATCH",
]);

export function isModelStepReady(version: ModelVersionCatalog | undefined, readiness: RunPreflightResponse | null): boolean {
  if (!version?.available || !readiness?.model.available) return false;
  if (!["ready", "pending_build", "not_required"].includes(readiness.model_risk.calibration_status)) return false;
  return !readiness.checks.some((check) => check.blocking && check.status === "blocked" && modelStepBlockingCodes.has(check.code));
}

export function isTerminal(status: string): boolean { return status === "completed" || status === "failed"; }
