import { useParams } from "react-router-dom";
import { ReviewWorkspace } from "../features/review/ReviewWorkspace";

export function ReviewPage() {
  const { runId = "" } = useParams();
  if (!runId) return <section className="review-page"><div className="review-card review-first-error"><h1>Review</h1><p>Không tìm thấy mã run trong đường dẫn.</p></div></section>;
  return <ReviewWorkspace runId={runId} />;
}
