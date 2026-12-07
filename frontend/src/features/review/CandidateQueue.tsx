import type { ReviewCandidateResponse, ReviewDecisionState } from "../../types/api";
import { decisionLabel, scoreTo100 } from "./reviewPresentation";

interface Props {
  candidates: ReviewCandidateResponse[];
  selectedFrameId: string | null;
  offset: number;
  total: number;
  limit: number;
  loading: boolean;
  onSelect: (candidate: ReviewCandidateResponse) => void;
  onPage: (offset: number) => void;
}

function badgeClass(decision: ReviewDecisionState): string { return `review-decision-badge ${decision.toLowerCase()}`; }
const metric = (label: string, value: number | null) => `${label} ${scoreTo100(value) ?? "—"}`;

export function CandidateQueue({ candidates, selectedFrameId, offset, total, limit, loading, onSelect, onPage }: Props) {
  const hasPrevious = offset > 0;
  const hasNext = offset + candidates.length < total;
  return <section className="review-card review-queue" aria-label="Danh sách candidate">
    <div className="review-section-heading"><div><p className="review-kicker">Candidate queue</p><h2>Frame cần duyệt</h2></div><span className="mono review-count">{total}</span></div>
    {loading && <p className="review-muted">Đang tải danh sách…</p>}
    {!loading && candidates.length === 0 && <p className="review-muted">Không có candidate trong hàng đợi.</p>}
    <div className="candidate-list">{candidates.map((candidate) => <button key={`${candidate.dataset_id}:${candidate.frame_id}`} className={`candidate-row ${candidate.frame_id === selectedFrameId ? "selected" : ""}`} onClick={() => onSelect(candidate)}>
      <span className="candidate-rank mono">#{candidate.rank ?? "—"}</span>
      <span className="candidate-main"><strong title={candidate.frame_id}>{candidate.frame_id}</strong><small className="candidate-metrics">{metric("U", candidate.score_evidence.model_risk?.normalized ?? null)} · {metric("N", candidate.score_evidence.novelty?.normalized ?? null)} · {metric("R", candidate.score_evidence.rarity?.normalized ?? null)}{candidate.selection_evidence.rare_case.used && <>{" · "}{metric("Rare", candidate.selection_evidence.rare_case.normalized)}</>} {candidate.selection_evidence.batch_refinement.diversity_score !== null && <span className="candidate-metric">D {scoreTo100(candidate.selection_evidence.batch_refinement.diversity_score)}</span>}</small></span>
      <span className={badgeClass(candidate.decision)}>{decisionLabel[candidate.decision]}</span>
      {candidate.preview_available && <span className="candidate-preview-dot" title="Có preview" aria-label="Có preview" />}
    </button>)}</div>
    <div className="review-pagination"><button className="secondary" disabled={!hasPrevious || loading} onClick={() => onPage(Math.max(0, offset - limit))}>Trước</button><span>{total === 0 ? "0" : `${offset + 1}–${Math.min(offset + candidates.length, total)}`} / {total}</span><button className="secondary" disabled={!hasNext || loading} onClick={() => onPage(offset + limit)}>Sau</button></div>
  </section>;
}
