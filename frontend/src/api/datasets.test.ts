import { describe, expect, it, vi } from "vitest";
import { getDataset, getKnownReferenceBuild, listDatasets, startKnownReferenceBuild } from "./datasets";

describe("datasets API", () => {
  it("uses read-only list and detail routes", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(new Response(JSON.stringify({ offset: 0, limit: 25, total: 0, datasets: [] }), { status: 200 }))
      .mockResolvedValueOnce(new Response(JSON.stringify({ dataset_id: "d/1", name: "D", source_descriptor: "FOLDER:images", frame_count: 2, task_capabilities: [], ground_truth_available: false, source_type: "FOLDER", schema_version: null, created_at: "2026-01-01T00:00:00Z", updated_at: "2026-01-01T00:00:00Z" }), { status: 200 }));
    await listDatasets();
    await getDataset("d/1");
    expect(fetchMock.mock.calls[0][0]).toBe("/api/datasets?offset=0&limit=25");
    expect(fetchMock.mock.calls[1][0]).toBe("/api/datasets/d%2F1");
    fetchMock.mockRestore();
  });

  it("starts and reads Known Reference builds through typed routes", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(new Response(JSON.stringify({ build_id: "build/1" }), { status: 202 }))
      .mockResolvedValueOnce(new Response(JSON.stringify({ build_id: "build/1" }), { status: 200 }));
    await startKnownReferenceBuild("reference/1", "current");
    await getKnownReferenceBuild("reference/1", "build/1");
    expect(fetchMock.mock.calls[0][0]).toBe("/api/datasets/reference%2F1/known-reference/builds");
    expect(fetchMock.mock.calls[0][1]).toMatchObject({ method: "POST", body: JSON.stringify({ current_dataset_id: "current" }) });
    expect(fetchMock.mock.calls[1][0]).toBe("/api/datasets/reference%2F1/known-reference/builds/build%2F1");
    fetchMock.mockRestore();
  });
});
