import { useParams } from "react-router-dom";
import { BatchWorkspace } from "../features/batch/BatchWorkspace";

export function BatchPage() {
  const { runId = "" } = useParams();
  return <BatchWorkspace runId={runId} />;
}
