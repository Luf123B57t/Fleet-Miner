import { afterEach, describe, expect, it, vi } from "vitest";
import { getModelCatalog, verifyModel } from "./models";

afterEach(() => vi.unstubAllGlobals());

describe("model catalog API boundary", () => {
  it("loads the backend catalog without a frontend fallback", async () => {
    const fetch = vi.fn().mockResolvedValue(new Response(JSON.stringify({ tasks: [] }), { status: 200 }));
    vi.stubGlobal("fetch", fetch);
    await expect(getModelCatalog()).resolves.toEqual({ tasks: [] });
    expect(fetch).toHaveBeenCalledWith("/api/models/catalog", expect.objectContaining({ headers: expect.objectContaining({ Accept: "application/json" }) }));
  });

  it("surfaces catalog transport failure instead of returning static models", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("offline")));
    await expect(getModelCatalog()).rejects.toThrow("Cannot reach Fleet Miner");
  });

  it("passes cancellation through to exact model verification", async () => {
    const fetch = vi.fn().mockResolvedValue(new Response(JSON.stringify({ verified: true }), { status: 200 }));
    vi.stubGlobal("fetch", fetch);
    const controller = new AbortController();
    await verifyModel({ model_id: "yolo11s", checkpoint_ref: "F:/models/yolo.pt", device: "CPU", perception_task: "detection" }, controller.signal);
    expect(fetch).toHaveBeenCalledWith("/api/models/verify", expect.objectContaining({ signal: controller.signal }));
  });
});
