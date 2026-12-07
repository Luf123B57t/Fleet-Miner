import { describe, expect, it, vi } from "vitest";
import { createBatchExport, deleteBatchExport, ensureRunBatch, exportBatchImagesLocal, getBatchImageExportLocalJob, lockBatch, previewBatchExport, startBatchImageExportLocal } from "./batch";

describe("batch API", () => {
  it("uses server batch endpoints and actor/idempotency headers", async () => {
    const fetchMock = vi.fn().mockImplementation(() => Promise.resolve(new Response(JSON.stringify({ batch_id: "b" }), { status: 200 })));
    vi.stubGlobal("fetch", fetchMock);
    await ensureRunBatch("run 1");
    await lockBatch("b", 3, "lock-key");
    await previewBatchExport("b", "CSV");
    await createBatchExport("b", "JSON", "export-key");
    await deleteBatchExport("b", "export 1");
    await exportBatchImagesLocal("batch 1", "F:\\exports", "approved-images");
    await startBatchImageExportLocal("batch 1", "F:\\exports", "approved-images-job");
    await getBatchImageExportLocalJob("batch 1", "job 1");
    await startBatchImageExportLocal("batch 1", "   ", "default-images-job");
    expect(fetchMock.mock.calls[0][0]).toBe("/api/runs/run%201/batch");
    expect(fetchMock.mock.calls[1][1].headers).toMatchObject({ "X-Actor-Id": "react-demo-engineer", "X-Actor-Role": "PERCEPTION_ENGINEER", "Idempotency-Key": "lock-key" });
    expect(fetchMock.mock.calls[3][1].headers).toMatchObject({ "Idempotency-Key": "export-key" });
    expect(fetchMock.mock.calls[4][0]).toBe("/api/batches/b/exports/export%201");
    expect(fetchMock.mock.calls[4][1]).toMatchObject({ method: "DELETE", headers: { "X-Actor-Id": "react-demo-engineer", "X-Actor-Role": "PERCEPTION_ENGINEER" } });
    expect(fetchMock.mock.calls[5][0]).toBe("/api/batches/batch%201/exports/images/local");
    expect(fetchMock.mock.calls[5][1]).toMatchObject({ method: "POST", body: JSON.stringify({ destination_root: "F:\\exports", folder_name: "approved-images" }) });
    expect(fetchMock.mock.calls[6][0]).toBe("/api/batches/batch%201/exports/images/local/jobs");
    expect(fetchMock.mock.calls[6][1]).toMatchObject({ method: "POST", body: JSON.stringify({ destination_root: "F:\\exports", folder_name: "approved-images-job" }) });
    expect(fetchMock.mock.calls[7][0]).toBe("/api/batches/batch%201/exports/images/local/jobs/job%201");
    expect(fetchMock.mock.calls[8][1]).toMatchObject({ method: "POST", body: JSON.stringify({ destination_root: "", folder_name: "default-images-job" }) });
  });
});
