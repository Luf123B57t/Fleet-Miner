import type { BatchStatus, SelectionStrategy } from "../../types/api";

const MODEL_ALIASES: Record<string, string> = {
  yolo11s: "y11s",
  "detr-resnet-50": "detr-r50",
  "segformer-b0-ade512": "segf-b0",
  "segformer-b1-ade512": "segf-b1",
  "segformer-b2-ade512": "segf-b2",
  "segformer-b3-ade512": "segf-b3",
  "segformer-b4-ade512": "segf-b4",
  "deeplabv3-resnet50": "dlv3-r50",
  "deeplabv3-resnet101": "dlv3-r101",
  "deeplabv3-mobilenet-v3-large": "dlv3-mbv3",
  "deeplabv3plus-resnet50": "dlv3+-r50",
  "mask2former-swin-s-ade20k": "m2f-swin-s",
  "mask2former-swin-b-ade20k": "m2f-swin-b",
  "mask2former-swin-l-ade20k": "m2f-swin-l",
  "mask2former-swin-t-cityscapes": "m2f-swin-t-city",
  "depth-anything-v2-small": "depth-v2-s",
  "depth-anything-v2-base": "depth-v2-b",
  "depth-anything-v2-large": "depth-v2-l",
  "depth-anything-v2-metric-small-indoor": "depth-v2-m-s-in",
  "depth-anything-v2-metric-small-outdoor": "depth-v2-m-s-out",
};
const PRODUCTION_STRATEGIES = new Set(["random", "hybrid", "uncertainty"]);

const shortenDataset = (value: string) => value.length > 22 ? `${value.slice(0, 21)}…` : value;

function dateSegment(value: string | null | undefined): string | null {
  if (!value) return null;
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return null;
  const two = (number: number) => String(number).padStart(2, "0");
  return `${two(date.getMonth() + 1)}${two(date.getDate())}-${two(date.getHours())}${two(date.getMinutes())}`;
}

function datasetSegment(datasetName?: string | null, datasetId?: string | null): string | null {
  const value = datasetName?.trim() || datasetId?.trim();
  return value ? shortenDataset(value) : null;
}

function modelSegment(modelId?: string | null, modelFamily?: string | null, modelVersion?: string | null): string | null {
  const model = modelId?.trim() || [modelFamily?.trim(), modelVersion?.trim()].filter(Boolean).join(" ");
  return model ? MODEL_ALIASES[model] ?? model : null;
}

function strategySegment(value?: SelectionStrategy | string | null): string | null {
  const normalized = value?.trim().toLowerCase();
  return normalized && PRODUCTION_STRATEGIES.has(normalized) ? normalized : null;
}

export interface RunDisplayNameInput {
  datasetName?: string | null;
  datasetId?: string | null;
  modelId?: string | null;
  modelFamily?: string | null;
  modelVersion?: string | null;
  strategy?: SelectionStrategy | string | null;
  topK?: number | null;
  createdAt?: string | null;
}

export function formatRunDisplayName(input: RunDisplayNameInput): string {
  const strategy = strategySegment(input.strategy);
  const topK = typeof input.topK === "number" && Number.isFinite(input.topK) && input.topK > 0 ? `K${input.topK}` : null;
  return [
    datasetSegment(input.datasetName, input.datasetId),
    modelSegment(input.modelId, input.modelFamily, input.modelVersion),
    strategy,
    topK,
    dateSegment(input.createdAt),
  ].filter((item): item is string => Boolean(item)).join(" · ");
}

export interface BatchDisplayNameInput {
  datasetName?: string | null;
  datasetId?: string | null;
  requestedTopK?: number | null;
  approvedCount?: number | null;
  selectedCount?: number | null;
  status?: BatchStatus | string | null;
}

export function formatBatchDisplayName(input: BatchDisplayNameInput): string {
  const topK = typeof input.requestedTopK === "number" && Number.isFinite(input.requestedTopK) && input.requestedTopK > 0 ? `K${input.requestedTopK}` : null;
  const counts = typeof input.approvedCount === "number" && typeof input.selectedCount === "number" ? `${input.approvedCount}/${input.selectedCount}` : null;
  return [datasetSegment(input.datasetName, input.datasetId), topK, counts, input.status?.trim() || null]
    .filter((item): item is string => Boolean(item)).join(" · ");
}

export function shortCanonicalId(value: string, maxLength = 22): string {
  if (value.length <= maxLength) return value;
  const suffix = 5;
  return `${value.slice(0, maxLength - suffix - 1)}…${value.slice(-suffix)}`;
}
