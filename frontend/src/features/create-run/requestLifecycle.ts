import { RequestGate, type RequestTicket } from "./requestGate";

/** Invalidate and abort one workflow request without applying stale state. */
export function cancelWorkflowRequest(gate: RequestGate, controller: AbortController | null): null {
  gate.invalidate();
  controller?.abort();
  return null;
}

export function acceptsWorkflowResponse(gate: RequestGate, ticket: RequestTicket): boolean {
  return gate.accepts(ticket);
}
