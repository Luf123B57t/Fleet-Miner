import type { ReviewSummaryResponse } from "../../types/api";

export function ReviewSummary({ summary }: { summary: ReviewSummaryResponse }) {
  const requestedTopK = summary.requested_top_k;
  const hasRequestedTopK = requestedTopK !== null;
  const hasSelectionShortfall = requestedTopK !== null && summary.candidate_count < requestedTopK;
  return <section className="review-summary-section" aria-label="Tóm tắt Review">
    <div className="review-selection-summary"><span>Đã chọn</span><strong>{summary.candidate_count} / {hasRequestedTopK ? summary.requested_top_k : "không có dữ liệu"}{hasRequestedTopK ? " ảnh" : ""}</strong></div>
    {requestedTopK !== null && hasSelectionShortfall && <div className="review-selection-warning" role="alert">Chỉ {summary.candidate_count}/{requestedTopK} ảnh đáp ứng các ràng buộc lựa chọn.</div>}
    <div className="review-summary" aria-label="Thống kê Human Review">
      <div><span>Đã duyệt</span><strong>{summary.reviewed_count} / {summary.candidate_count}</strong></div>
      <div><span>Chấp nhận</span><strong className="review-positive">{summary.approved_count}</strong></div>
      <div><span>Từ chối</span><strong className="review-negative">{summary.rejected_count}</strong></div>
      <div><span>Chưa duyệt</span><strong>{summary.pending_count}</strong></div>
    </div>
  </section>;
}
