import type { RunResponse, RunStatusResponse } from "../../types/api";
import { activeProgressPresentation, PipelineProgress, stageLabel } from "../../components/PipelineProgress";
import { StatusBadge } from "../../components/StatusBadge";
import { isRetryEligible } from "./statusPresentation";
import { useNavigate } from "react-router-dom";
import { formatRunDisplayName, shortCanonicalId } from "../presentation/displayNames";

interface RunStatusViewProps {
  run: RunResponse;
  status: RunStatusResponse;
  stale: boolean;
  staleError: string | null;
  refreshing: boolean;
  retryError: string | null;
  retrying: boolean;
  reviewReady: boolean;
  reviewLoading: boolean;
  reviewError: string | null;
  onRefresh: () => void;
  onRetry: () => void;
}

function dateLabel(value: string): string {
  return new Date(value).toLocaleString();
}

function currentStageLabel(status: RunStatusResponse): string {
  if (status.status === "completed") return "Hoàn thành pipeline";
  const stage = status.status === "failed" ? status.failed_stage : status.current_stage;
  return stage ? stageLabel(stage) : "Đang chờ bắt đầu";
}

export function RunStatusView({
  run,
  status,
  stale,
  staleError,
  refreshing,
  retryError,
  retrying,
  reviewReady,
  reviewLoading,
  reviewError,
  onRefresh,
  onRetry,
}: RunStatusViewProps) {
  const navigate = useNavigate();
  const retryEligible = isRetryEligible(status, stale);
  const failure = status.failure;
  const failureStage = failure?.stage ?? status.failed_stage;
  const liusCoverageUnavailable = failure?.code === "LIUS_CLASS_CALIBRATION_UNAVAILABLE";
  const displayName = formatRunDisplayName({ datasetId: run.dataset_id, modelId: run.model_id, modelVersion: run.model_version, strategy: run.strategy, topK: run.top_k, createdAt: run.created_at }) || shortCanonicalId(run.run_id);
  const activeProgress = activeProgressPresentation(status.stage_progress);
  return (
    <div className="status-page">
      <header className="status-header">
        <div>
          <p className="eyebrow">ĐANG XỬ LÝ</p>
          <h1 className="run-display-name">{displayName}</h1>
          <p className="status-run-id canonical-id" title={run.run_id}>Run ID: {shortCanonicalId(run.run_id)}</p>
        </div>
        <div className="status-actions">
          <button className="secondary" onClick={onRefresh} disabled={refreshing} title="Tải lại trạng thái hiện tại từ backend. Không chạy lại pipeline.">{refreshing ? "Đang cập nhật…" : "Cập nhật trạng thái"}</button>
          {retryEligible && <button className="primary" onClick={onRetry} disabled={retrying}>{retrying ? "Đang thử lại" : "Thử lại"}</button>}
          <button className="secondary" disabled={!reviewReady || reviewLoading || stale || status.status !== "completed"} title={reviewReady ? "Mở Review workspace" : (reviewError ?? "Review chưa sẵn sàng theo backend")} onClick={() => navigate(`/runs/${encodeURIComponent(run.run_id)}/review`)}>{reviewLoading ? "Đang kiểm tra Review" : "Duyệt kết quả"}</button>
        </div>
      </header>

      {stale && <section className="status-stale" role="status"><strong>Dữ liệu có thể đã cũ</strong><span>{staleError ?? "Không thể cập nhật trạng thái từ backend."}</span><small>Cập nhật backend gần nhất: {dateLabel(status.updated_at)}</small></section>}

      <section className="status-stat-grid" aria-label="Tóm tắt run">
        <article className="status-stat card"><span>Run ID</span><strong className="mono">{run.run_id}</strong></article>
        <article className="status-stat card"><span>Model</span><strong>{run.model_id}</strong><small>{run.model_version}</small></article>
        <article className="status-stat card"><span>Top-K</span><strong className="mono">{run.top_k}</strong></article>
        <article className="status-stat card"><span>Trạng thái</span><StatusBadge status={status.status} /></article>
      </section>

      <div className="status-layout">
        <main className="status-main">
          <PipelineProgress status={status} />
          {status.status === "failed" && <section className="status-card card failure-card">
            <p className="status-kicker">Cần xử lý</p>
            <h2>{liusCoverageUnavailable ? "LIUS chưa đủ dữ liệu tham chiếu" : `Thất bại tại ${failureStage ? stageLabel(failureStage) : "giai đoạn không xác định"}`}</h2>
            {failure && <p className="status-error-detail mono">{failure.code}</p>}
            <p className="status-error-detail">{failure?.message ?? status.error ?? "Backend không cung cấp chi tiết lỗi."}</p>
            {liusCoverageUnavailable && <p>Hãy bổ sung nhãn L cho các lớp còn thiếu rồi tạo lượt chạy mới. Lượt chạy này không thể thử lại vì thang điểm đã được cố định cho lượt chạy hiện tại.</p>}
            {retryError && <p className="status-retry-error" role="alert">{retryError}</p>}
            {retryEligible && <p>Run này có thể thử lại từ checkpoint hiện tại.</p>}
          </section>}
          {status.status === "completed" && <section className="status-card card success-card"><strong>Pipeline đã hoàn thành</strong><span>Kết quả đã được lưu qua giai đoạn Persistence.</span></section>}
        </main>

        <aside className="status-aside">
          <section className="status-card card">
            <p className="status-kicker">Thông tin lượt chạy</p>
            <dl className="status-details">
              <dt>Dataset</dt><dd className="mono">{run.dataset_id}</dd>
              <dt>Model</dt><dd>{run.model_id} · {run.model_version}</dd>
              <dt>Strategy</dt><dd>{run.strategy}</dd>
              <dt>Seed</dt><dd className="mono">{run.seed}</dd>
              <dt>Đã tạo</dt><dd>{dateLabel(run.created_at)}</dd>
              <dt>Cập nhật</dt><dd>{dateLabel(status.updated_at)}</dd>
              <dt>Revision</dt><dd className="mono">{status.revision}</dd>
            </dl>
          </section>
          <section className="status-card card current-stage-card">
            <p className="status-kicker">Giai đoạn hiện tại</p>
            <strong>{currentStageLabel(status)}</strong>
            {activeProgress && <div className="current-stage-detail"><strong>{activeProgress.title}</strong><small>{activeProgress.description}</small>{activeProgress.meta && <em>{activeProgress.meta}</em>}</div>}
            <small>{status.status === "failed" ? "Run đã dừng tại giai đoạn lỗi." : status.status === "completed" ? "Tất cả bảy giai đoạn đã hoàn thành." : "Đang đọc trạng thái thực từ backend."}</small>
          </section>
          <section className={`status-card card review-unavailable ${reviewReady ? "review-ready" : ""}`}>
            <strong>{reviewReady ? "Review đã sẵn sàng" : "Duyệt kết quả chưa khả dụng"}</strong>
            <span>{reviewReady ? "Backend đã xác nhận queue candidate có thể đọc." : (reviewError ?? "Chỉ trạng thái completed chưa đủ để mở Review.")}</span>
          </section>
        </aside>
      </div>
    </div>
  );
}
