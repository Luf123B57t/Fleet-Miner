import type { CreateRunRequest, JobReceipt, RunResponse } from "../../types/api";

export interface RunLifecycleClient {
  create(payload: CreateRunRequest, idempotencyKey: string): Promise<RunResponse>;
  start(runId: string, idempotencyKey: string): Promise<JobReceipt>;
}

export type CreateThenStartResult =
  | { run: RunResponse; receipt: JobReceipt; startError?: never }
  | { run: RunResponse; receipt?: never; startError: unknown };

export async function createThenStart(
  client: RunLifecycleClient,
  payload: CreateRunRequest,
  createKey: string,
  startKey: string,
  onCreated: (run: RunResponse) => void,
  onStarting: () => void,
  onStarted?: () => void,
): Promise<CreateThenStartResult> {
  const run = await client.create(payload, createKey);
  onCreated(run);
  onStarting();
  try { const receipt = await client.start(run.run_id, startKey); onStarted?.(); return { run, receipt }; }
  catch (startError) { return { run, startError }; }
}

export function retryExistingStart(client: RunLifecycleClient, runId: string, idempotencyKey: string): Promise<JobReceipt> {
  return client.start(runId, idempotencyKey);
}
