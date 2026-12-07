import { describe, expect, it } from "vitest";
import { acceptsWorkflowResponse, cancelWorkflowRequest } from "./requestLifecycle";
import { RequestGate } from "./requestGate";

describe("cancellable workflow request lifecycle", () => {
  it("cancels a preflight before Back and rejects its late ready response", () => {
    const gate = new RequestGate();
    const ticket = gate.begin("preflight");
    const controller = new AbortController();

    const cleared = cancelWorkflowRequest(gate, controller);

    expect(cleared).toBeNull();
    expect(controller.signal.aborted).toBe(true);
    expect(acceptsWorkflowResponse(gate, ticket)).toBe(false);
  });

  it("cancels active verification and preflight requests on lifecycle cleanup", () => {
    const verificationGate = new RequestGate();
    const preflightGate = new RequestGate();
    const verificationTicket = verificationGate.begin("verify");
    const preflightTicket = preflightGate.begin("preflight");
    const verificationController = new AbortController();
    const preflightController = new AbortController();

    cancelWorkflowRequest(verificationGate, verificationController);
    cancelWorkflowRequest(preflightGate, preflightController);

    expect(verificationController.signal.aborted).toBe(true);
    expect(preflightController.signal.aborted).toBe(true);
    expect(acceptsWorkflowResponse(verificationGate, verificationTicket)).toBe(false);
    expect(acceptsWorkflowResponse(preflightGate, preflightTicket)).toBe(false);
  });
});
