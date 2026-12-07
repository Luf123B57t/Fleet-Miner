import { describe, expect, it } from "vitest";
import { RequestGate } from "./requestGate";

describe("preflight request gate", () => {
  it("never allows an old response to restore readiness after draft mutation", () => {
    const gate = new RequestGate();
    const requestA = gate.begin("dataset-a/checkpoint-a");
    gate.invalidate();
    const requestB = gate.begin("dataset-a/checkpoint-b");
    expect(gate.accepts(requestB)).toBe(true);
    expect(gate.accepts(requestA)).toBe(false);
  });
});
