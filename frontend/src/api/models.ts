import { request } from "./client";
import type { ModelCatalogResponse, VerifyModelRequest, VerifyModelResponse } from "../types/api";

export function getModelCatalog(): Promise<ModelCatalogResponse> {
  return request<ModelCatalogResponse>("/api/models/catalog");
}

export function verifyModel(payload: VerifyModelRequest, signal?: AbortSignal): Promise<VerifyModelResponse> {
  return request<VerifyModelResponse>("/api/models/verify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
}
