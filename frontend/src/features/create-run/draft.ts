import { defaultDatasetDraft, defaultModelDraft, defaultSelectionDraft, type DatasetDraft, type ModelDraft, type SelectionDraft } from "./workflow";

export const CREATE_RUN_DRAFT_KEY = "fleet-miner:create-run-draft:v1";
export const CREATE_RUN_DRAFT_VERSION = 1;

export interface CreateRunDraft {
  version: typeof CREATE_RUN_DRAFT_VERSION;
  step: number;
  model: ModelDraft;
  dataset: DatasetDraft;
  selection: SelectionDraft;
  /** A server-issued ID retained only to retry Start; it never restores run status. */
  pendingStartRunId?: string;
}

export interface StorageLike { getItem(key: string): string | null; setItem(key: string, value: string): void; removeItem(key: string): void; }
export type DraftInvalidation = "model" | "dataset" | "selection";
export interface DraftInvalidationCallbacks { clearVerification: () => void; clearPartition: () => void; clearPreflight: () => void; }

const tasks = ["detection", "segmentation", "depth"] as const;
const devices = ["AUTO", "CPU", "CUDA", "MPS"] as const;
const modes = ["builtin", "developer"] as const;
const builtins = ["nuScenes", "BDD100K", "Waymo Open"] as const;
const developerSources = ["folder", "csv", "json", "jsonl"] as const;
const organizations = ["MIXED", "SEPARATE"] as const;
const referenceModes = ["none", "saved", "new"] as const;
const strategies = ["hybrid", "uncertainty", "random"] as const;

function storage(): StorageLike | null {
  try { return typeof window === "undefined" ? null : window.sessionStorage; } catch { return null; }
}
function record(value: unknown): Record<string, unknown> | null { return value !== null && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : null; }
function string(value: unknown, fallback: string): string { return typeof value === "string" ? value : fallback; }
function number(value: unknown, fallback: number): number { return typeof value === "number" && Number.isFinite(value) ? value : fallback; }
function oneOf<T extends readonly string[]>(value: unknown, values: T, fallback: T[number]): T[number] { return typeof value === "string" && (values as readonly string[]).includes(value) ? value as T[number] : fallback; }

function modelFrom(value: unknown): ModelDraft {
  const source = record(value) ?? {};
  return {
    task: oneOf(source.task, tasks, defaultModelDraft.task), modelId: string(source.modelId, defaultModelDraft.modelId), modelFamily: string(source.modelFamily, defaultModelDraft.modelFamily), modelVersion: string(source.modelVersion, defaultModelDraft.modelVersion), checkpointRef: string(source.checkpointRef, defaultModelDraft.checkpointRef),
    device: oneOf(source.device, devices, defaultModelDraft.device), batchSize: number(source.batchSize, defaultModelDraft.batchSize), confidenceThreshold: number(source.confidenceThreshold, defaultModelDraft.confidenceThreshold),
  };
}
function datasetFrom(value: unknown): DatasetDraft {
  const source = record(value) ?? {};
  return {
    mode: oneOf(source.mode, modes, defaultDatasetDraft.mode), builtin: oneOf(source.builtin, builtins, defaultDatasetDraft.builtin), rootPath: string(source.rootPath, defaultDatasetDraft.rootPath), datasetName: string(source.datasetName, defaultDatasetDraft.datasetName), developerSource: oneOf(source.developerSource, developerSources, defaultDatasetDraft.developerSource),
    manifestPath: string(source.manifestPath, defaultDatasetDraft.manifestPath), imageUri: string(source.imageUri, defaultDatasetDraft.imageUri), frameId: string(source.frameId, defaultDatasetDraft.frameId), scene: string(source.scene, defaultDatasetDraft.scene), timestamp: string(source.timestamp, defaultDatasetDraft.timestamp), cameraChannel: string(source.cameraChannel, defaultDatasetDraft.cameraChannel),
    annotationStatus: string(source.annotationStatus, defaultDatasetDraft.annotationStatus) as DatasetDraft["annotationStatus"], annotationFormat: string(source.annotationFormat, defaultDatasetDraft.annotationFormat), annotationPath: string(source.annotationPath, defaultDatasetDraft.annotationPath), useForCalibration: typeof source.useForCalibration === "boolean" ? source.useForCalibration : defaultDatasetDraft.useForCalibration, simulationMode: typeof source.simulationMode === "boolean" ? source.simulationMode : defaultDatasetDraft.simulationMode,
    organization: oneOf(source.organization, organizations, defaultDatasetDraft.organization), annotationSourceType: string(source.annotationSourceType, defaultDatasetDraft.annotationSourceType), annotationDialect: string(source.annotationDialect, defaultDatasetDraft.annotationDialect), labeledSourceDatasetId: string(source.labeledSourceDatasetId, defaultDatasetDraft.labeledSourceDatasetId),
  };
}
function selectionFrom(value: unknown): SelectionDraft {
  const source = record(value) ?? {}; const weights = record(source.weights) ?? {};
  const hybridWeights = record(source.hybridWeights);
  return {
    strategy: oneOf(source.strategy, strategies, "hybrid"), topK: number(source.topK, defaultSelectionDraft.topK), seed: number(source.seed, defaultSelectionDraft.seed), referenceMode: oneOf(source.referenceMode, referenceModes, defaultSelectionDraft.referenceMode), savedReferenceDatasetId: string(source.savedReferenceDatasetId, ""), newReferenceName: string(source.newReferenceName, ""), newReferenceRootPath: string(source.newReferenceRootPath, ""),
    weights: { uncertainty: number(weights.uncertainty, defaultSelectionDraft.weights.uncertainty), novelty: number(weights.novelty, defaultSelectionDraft.weights.novelty), rarity: number(weights.rarity, defaultSelectionDraft.weights.rarity) },
    ...(hybridWeights ? { hybridWeights: { uncertainty: number(hybridWeights.uncertainty, .5), novelty: number(hybridWeights.novelty, .3), rarity: number(hybridWeights.rarity, .2) } } : {}),
  };
}

export function loadCreateRunDraft(target: StorageLike | null = storage()): CreateRunDraft | null {
  try {
    const parsed = target?.getItem(CREATE_RUN_DRAFT_KEY); if (!parsed) return null;
    const source = record(JSON.parse(parsed));
    if (!source || source.version !== CREATE_RUN_DRAFT_VERSION) return null;
    return { version: CREATE_RUN_DRAFT_VERSION, step: Math.max(1, Math.min(4, Math.floor(number(source.step, 1)))), model: modelFrom(source.model), dataset: datasetFrom(source.dataset), selection: selectionFrom(source.selection), ...(typeof source.pendingStartRunId === "string" && source.pendingStartRunId ? { pendingStartRunId: source.pendingStartRunId } : {}) };
  } catch { return null; }
}

export function saveCreateRunDraft(draft: Omit<CreateRunDraft, "version">, target: StorageLike | null = storage()): void {
  try { target?.setItem(CREATE_RUN_DRAFT_KEY, JSON.stringify({ version: CREATE_RUN_DRAFT_VERSION, ...draft })); } catch { /* Storage is best-effort only. */ }
}

export function clearCreateRunDraft(target: StorageLike | null = storage()): void {
  try { target?.removeItem(CREATE_RUN_DRAFT_KEY); } catch { /* Storage is best-effort only. */ }
}

export function restoredCreateRunStep(draft: CreateRunDraft | null, prerequisites: { verified: boolean; partitionReady: boolean; preflightReady: boolean }): number {
  if (!draft) return 1;
  if (draft.step >= 4 && prerequisites.preflightReady) return 4;
  if (draft.step >= 3 && prerequisites.partitionReady) return 3;
  if (draft.step >= 2 && prerequisites.verified) return 2;
  return 1;
}

export function invalidateCreateRunDependencies(kind: DraftInvalidation, callbacks: DraftInvalidationCallbacks): void {
  if (kind === "model") callbacks.clearVerification();
  if (kind !== "selection") callbacks.clearPartition();
  callbacks.clearPreflight();
}
