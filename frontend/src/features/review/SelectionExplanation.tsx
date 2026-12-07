import type { ReviewCandidateDetailResponse } from "../../types/api";
import { SignalMeter } from "./SignalMeter";
import {
  duplicateLabel, PRESELECTION_RANK_HELPER, preselectionRankLabel, quotaLabel, selectionRouteLabel, temporalLabel,
} from "./reviewPresentation";

export function SelectionExplanation({ detail }: { detail: ReviewCandidateDetailResponse }) {
  const evidence = detail.candidate.selection_evidence;
  const scores = detail.candidate.score_evidence;
  const randomMode = evidence.strategy === "random" || evidence.rare_case.route === "RANDOM_UNIFORM" || detail.candidate.reason_codes.includes("RANDOM_BASELINE");
  if (randomMode) return <RandomSelectionExplanation detail={detail} />;
  const refinement = evidence.batch_refinement;
  const rareHistoric = evidence.rare_case.used && evidence.rare_case.normalized === null;
  const diversityHistoric = refinement.diversity_score === null && detail.candidate.reason_codes.includes("DIVERSITY_GAIN");
  const steps = [
    selectionRouteLabel(evidence.rare_case.route),
    "Candidate",
    `Dedup ${duplicateLabel(refinement.duplicate_status, evidence.fallback_reason)}`,
    refinement.diversity_score === null ? "Diversity" : `Diversity ${Math.round(refinement.diversity_score * 100)}`,
    evidence.final_rank === null ? "Final" : `Final #${evidence.final_rank}`,
  ];

  return <section className="review-card selection-explanation">
    <p className="review-kicker">TẠI SAO ẢNH NÀY ĐƯỢC CHỌN?</p>
    <div className="selection-rank-grid">
      <span>Final rank <b>{evidence.final_rank === null ? "Không có dữ liệu" : `#${evidence.final_rank}`}</b></span>
      <span>Trước sàng lọc <b title={PRESELECTION_RANK_HELPER}>{preselectionRankLabel(evidence.preselection_rank, evidence.preselection_pool_size)}</b></span>
    </div>
    <small className="selection-rank-helper">{PRESELECTION_RANK_HELPER}</small>
    <h2>TÍN HIỆU CỦA FRAME</h2>
    <div className="review-signal-list">
      <SignalMeter label="Khó với model" value={scores.model_risk?.normalized ?? null} unavailable={scores.model_risk?.status === "UNCALIBRATED" ? "Chưa đủ dữ liệu đánh giá" : "Không sử dụng"} helper="Mức rủi ro/không chắc chắn của model trên frame này. Điểm càng cao, frame càng đáng kiểm tra." />
      <SignalMeter label="Khác dữ liệu đã biết" value={scores.novelty?.normalized ?? null} unavailable="Không sử dụng" />
      <SignalMeter label="Hiếm trong fleet hiện tại" value={scores.rarity?.normalized ?? null} unavailable="Không sử dụng" helper="Frame càng khác các frame khác trong mining pool thì điểm càng cao." />
      <SignalMeter label="Rare-case" value={evidence.rare_case.used ? evidence.rare_case.normalized : null} unavailable={evidence.rare_case.used ? (rareHistoric ? "Đã được dùng · run này chưa lưu điểm chi tiết" : "Không sử dụng") : "Không sử dụng"} helper="Hệ thống phát hiện đây là trường hợp hiếm/đáng chú ý và dùng tín hiệu này trong quá trình tạo candidate." />
    </div>
    <h2>SÀNG LỌC BATCH</h2>
    <div className="batch-refinement-list">
      <span>Gần trùng <b>{duplicateLabel(refinement.duplicate_status, evidence.fallback_reason)}</b></span>
      {evidence.fallback_reason === "FIXED_K_RELAXED_COSINE_DEDUP" && refinement.similarity !== null && <span>Độ giống ảnh gần nhất <b>{`${(refinement.similarity * 100).toFixed(1)}%`}</b></span>}
      <span>Đóng góp đa dạng cho batch <b>{refinement.diversity_score === null ? (diversityHistoric ? "Đã tham gia · run này chưa lưu điểm chi tiết" : "Không có dữ liệu") : `${Math.round(refinement.diversity_score * 100)} / 100`}</b></span>
      <span>Temporal <b>{temporalLabel(refinement.temporal_status)}</b></span>
      <span>Quota <b>{quotaLabel(refinement.class_quota, refinement.cluster_quota)}</b></span>
    </div>
    <h2>ĐƯỜNG ĐƯỢC CHỌN</h2>
    <ol className="selection-path">{steps.map((step) => <li key={step}>{step}</li>)}</ol>
    <details><summary>Chi tiết kỹ thuật</summary><pre>{JSON.stringify({ score_evidence: scores, selection_evidence: evidence, final_score: detail.candidate.final_score, reason_codes: detail.candidate.reason_codes, provenance: detail.provenance }, null, 2)}</pre></details>
  </section>;
}

function RandomSelectionExplanation({ detail }: { detail: ReviewCandidateDetailResponse }) {
  const evidence = detail.candidate.selection_evidence;
  const scores = detail.candidate.score_evidence;
  const poolSize = evidence.candidate_pool_size ?? evidence.preselection_pool_size;
  const probability = evidence.sampling_probability ?? (poolSize && evidence.requested_top_k ? Math.min(evidence.requested_top_k, poolSize) / poolSize : null);
  const drawOrder = preselectionRankLabel(evidence.preselection_rank, poolSize);
  const steps = [
    poolSize ? `Tập ứng viên · ${poolSize} frame` : "Tập ứng viên",
    evidence.seed === null || evidence.seed === undefined ? "Random sampling" : `Random sampling · Seed ${evidence.seed}`,
    evidence.preselection_rank === null ? "Lượt rút" : `Lượt rút #${evidence.preselection_rank}`,
    evidence.final_rank === null ? "Final" : `Final #${evidence.final_rank}`,
  ];
  return <section className="review-card selection-explanation random-baseline-card">
    <p className="review-kicker">TẠI SAO ẢNH NÀY ĐƯỢC CHỌN?</p>
    <div className="selection-rank-grid"><span>Final rank <b>{evidence.final_rank === null ? "Không có dữ liệu" : `#${evidence.final_rank}`}</b></span><span>Thứ tự lấy mẫu <b>{drawOrder}</b></span></div>
    <small className="selection-rank-helper">Với Random, thứ hạng là thứ tự lấy mẫu, không phải mức độ giá trị của frame.</small>
    <div className="random-sampling-info"><h2>RANDOM BASELINE</h2><p>{poolSize ? `Ảnh này được chọn ngẫu nhiên từ ${poolSize} frame ứng viên. ` : "Ảnh này được chọn ngẫu nhiên từ tập ứng viên. "}Không có tín hiệu nào được ưu tiên trong quyết định này.</p></div>
    <h2>THÔNG TIN LẤY MẪU</h2><div className="batch-refinement-list"><span>Phương pháp <b>Random</b></span>{poolSize && <span>Tập ứng viên <b>{poolSize} frame</b></span>}{evidence.requested_top_k !== null && evidence.requested_top_k !== undefined && <span>Số frame cần chọn <b>{evidence.requested_top_k}</b></span>}{evidence.seed !== null && evidence.seed !== undefined && <span>Seed <b>{evidence.seed}</b></span>}{probability !== null && <span>Xác suất được chọn <b>{formatProbability(probability)}</b></span>}</div>
    <h2 className="random-diagnostic-header">TÍN HIỆU CỦA FRAME · CHỈ THAM KHẢO</h2><p className="random-diagnostic-note">Các tín hiệu này được tính để đánh giá kết quả, nhưng không ảnh hưởng quyết định Random.</p><div className="review-signal-list"><SignalMeter label="Khó với model" value={scores.model_risk?.normalized ?? null} unavailable="Không sử dụng" helper="Chỉ dùng để phân tích kết quả Random." /><SignalMeter label="Khác dữ liệu đã biết" value={scores.novelty?.normalized ?? null} unavailable="Không sử dụng" /><SignalMeter label="Hiếm trong fleet hiện tại" value={scores.rarity?.normalized ?? null} unavailable="Không sử dụng" /></div>
    <h2>QUY TẮC BASELINE</h2><div className="random-baseline-rules"><span>✓ Chỉ lấy từ tập ứng viên hợp lệ</span><span>✓ Mỗi frame có cơ hội như nhau</span><span>✓ Lấy mẫu không hoàn lại</span><span>— Không dùng Model Risk / U, Novelty / N, Rarity / R, Dedup, Diversity, Temporal hoặc Quota</span></div>
    <h2>ĐƯỜNG ĐƯỢC CHỌN</h2><ol className="selection-path">{steps.map((step) => <li key={step}>{step}</li>)}</ol>
    <details><summary>Chi tiết kỹ thuật</summary><pre>{JSON.stringify({ score_evidence: scores, selection_evidence: evidence, final_score: detail.candidate.final_score, reason_codes: detail.candidate.reason_codes, provenance: detail.provenance }, null, 2)}</pre></details>
  </section>;
}

function formatProbability(value: number): string {
  const percent = value * 100;
  return `${Math.abs(percent - Math.round(percent)) < 1e-9 ? Math.round(percent) : percent.toFixed(1)}%`;
}
