import { describe, expect, it, vi } from "vitest";
import { listHistory } from "./history";

describe("history API", () => {
  it("keeps server pagination/filter parameters and ordering payload", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(JSON.stringify({ offset: 25, limit: 25, total: 26, runs: [{ run_id: "run-b" }] }), { status: 200 }));
    const response = await listHistory({ offset: 25, limit: 25, status: "completed", datasetId: "dataset-a", task: "detection" });
    expect(fetchMock).toHaveBeenCalledWith("/api/runs?offset=25&limit=25&status=completed&dataset_id=dataset-a&task=detection", expect.objectContaining({ headers: expect.objectContaining({ "X-Actor-Id": "react-demo-engineer", "X-Actor-Role": "PERCEPTION_ENGINEER" }) }));
    expect(response.runs[0].run_id).toBe("run-b");
    fetchMock.mockRestore();
  });
});
