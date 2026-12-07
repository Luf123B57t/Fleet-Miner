import { useEffect, useRef, useState } from "react";
import { useParams } from "react-router-dom";
import { getRun, getRunStatus, retryRun } from "../api/runs";
import { getReviewSummary } from "../api/review";
import { ApiClientError } from "../api/client";
import { ErrorState } from "../components/ErrorState";
import { LoadingState } from "../components/LoadingState";
import { PageHeader } from "../components/PageHeader";
import { RunStatusView } from "../features/run-status/RunStatusView";
import { createStatusPollingCoordinator, type StatusPollingCoordinator } from "../features/run-status/statusPolling";
import { isRetryEligible } from "../features/run-status/statusPresentation";
import type { RunResponse, RunStatusResponse } from "../types/api";

const newKey = () => globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random()}`;

function transportMessage(reason: unknown, fallback: string): string {
  return reason instanceof ApiClientError ? reason.message : fallback;
}

export function RunStatusPage() {
  const { runId = "" } = useParams();
  const [loadAttempt, setLoadAttempt] = useState(0);
  const [run, setRun] = useState<RunResponse | null>(null);
  const [status, setStatus] = useState<RunStatusResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [stale, setStale] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [staleError, setStaleError] = useState<string | null>(null);
  const [retryError, setRetryError] = useState<string | null>(null);
  const [retrying, setRetrying] = useState(false);
  const [reviewReady, setReviewReady] = useState(false);
  const [reviewLoading, setReviewLoading] = useState(false);
  const [reviewError, setReviewError] = useState<string | null>(null);
  const generation = useRef(0);
  const coordinator = useRef<StatusPollingCoordinator | null>(null);
  const retryKey = useRef<string | null>(null);

  useEffect(() => {
    const requestGeneration = generation.current + 1;
    generation.current = requestGeneration;
    let mounted = true;
    const isCurrent = () => mounted && generation.current === requestGeneration;
    const polling = createStatusPollingCoordinator({
      fetchStatus: () => getRunStatus(runId),
      onStatus: (nextStatus) => {
        if (!isCurrent()) return;
        setStatus(nextStatus);
        setStale(false);
        setStaleError(null);
        if (nextStatus.status === "completed") {
          setReviewLoading(true);
          void getReviewSummary(runId).then((summary) => {
            if (!isCurrent()) return;
            setReviewReady(summary.ready);
            setReviewError(summary.ready ? null : "Review chưa sẵn sàng theo backend.");
          }, (reason) => {
            if (!isCurrent()) return;
            setReviewReady(false);
            setReviewError(transportMessage(reason, "Không thể kiểm tra readiness của Review."));
          }).finally(() => { if (isCurrent()) setReviewLoading(false); });
        } else {
          setReviewReady(false);
          setReviewError(null);
        }
      },
      onError: (reason) => {
        if (!isCurrent()) return;
        setStale(true);
        setStaleError(transportMessage(reason, "Không thể cập nhật trạng thái từ backend."));
      },
    });
    coordinator.current = polling;
    retryKey.current = null;
    setRun(null);
    setStatus(null);
    setLoading(true);
    setRefreshing(false);
    setStale(false);
    setError(null);
    setStaleError(null);
    setRetryError(null);
    setRetrying(false);
    setReviewReady(false);
    setReviewLoading(false);
    setReviewError(null);

    if (!runId) {
      setLoading(false);
      setError("Không tìm thấy mã run trong đường dẫn.");
      return () => {
        mounted = false;
        polling.stop();
      };
    }

    void Promise.all([getRun(runId), getRunStatus(runId)]).then(
      ([nextRun, nextStatus]) => {
        if (!isCurrent()) return;
        setRun(nextRun);
        setStatus(nextStatus);
        setLoading(false);
        setError(null);
        setStale(false);
        polling.start(nextStatus);
        if (nextStatus.status === "completed") {
          setReviewLoading(true);
          void getReviewSummary(runId).then((summary) => {
            if (!isCurrent()) return;
            setReviewReady(summary.ready);
            setReviewError(summary.ready ? null : "Review chưa sẵn sàng theo backend.");
          }, (reason) => {
            if (!isCurrent()) return;
            setReviewReady(false);
            setReviewError(transportMessage(reason, "Không thể kiểm tra readiness của Review."));
          }).finally(() => { if (isCurrent()) setReviewLoading(false); });
        }
      },
      (reason) => {
        if (!isCurrent()) return;
        setLoading(false);
        setError(transportMessage(reason, "Không thể tải trạng thái run từ backend."));
      },
    );

    return () => {
      mounted = false;
      polling.stop();
      if (coordinator.current === polling) coordinator.current = null;
    };
  }, [runId, loadAttempt]);

  const refresh = async () => {
    const polling = coordinator.current;
    if (!polling || !runId || refreshing) return;
    const requestGeneration = generation.current;
    setRefreshing(true);
    setRetryError(null);
    try {
      const [nextRun] = await Promise.all([getRun(runId), polling.refresh()]);
      if (generation.current !== requestGeneration) return;
      setRun(nextRun);
      setError(null);
    } catch (reason) {
      if (status) {
        setStale(true);
        setStaleError(transportMessage(reason, "Không thể cập nhật trạng thái từ backend."));
      } else {
        setError(transportMessage(reason, "Không thể tải trạng thái run từ backend."));
      }
    } finally {
      setRefreshing(false);
    }
  };

  const retry = async () => {
    if (!isRetryEligible(status, stale) || retrying || !runId || !status?.failed_stage) return;
    const key = retryKey.current ?? newKey();
    retryKey.current = key;
    setRetrying(true);
    setRetryError(null);
    try {
      await retryRun(runId, status.failed_stage, key);
      retryKey.current = null;
      const polling = coordinator.current;
      if (polling) {
        try {
          await polling.refresh();
        } catch (reason) {
          setStale(true);
          setStaleError(transportMessage(reason, "Retry đã được gửi nhưng chưa thể cập nhật trạng thái."));
        }
      }
    } catch (reason) {
      setRetryError(transportMessage(reason, "Không thể retry run."));
      if (!(reason instanceof ApiClientError) || reason.status === undefined) {
        setStale(true);
        setStaleError("Không thể xác nhận trạng thái mới từ backend.");
      }
    } finally {
      setRetrying(false);
    }
  };

  const retryInitialLoad = () => setLoadAttempt((attempt) => attempt + 1);
  if (loading) return <LoadingState label="Đang tải trạng thái run…" />;
  if (error || !run || !status) {
    return <>
      <PageHeader eyebrow="TRẠNG THÁI XỬ LÝ" title="Trạng thái lượt chạy" description="Trang này đọc trạng thái trực tiếp từ backend." />
      <section className="status-card card status-first-error">
        <ErrorState message={error ?? "Không tìm thấy run."} />
        <button className="secondary" onClick={retryInitialLoad}>Thử lại</button>
      </section>
    </>;
  }
  return <RunStatusView run={run} status={status} stale={stale} staleError={staleError} refreshing={refreshing} retryError={retryError} retrying={retrying} reviewReady={reviewReady} reviewLoading={reviewLoading} reviewError={reviewError} onRefresh={refresh} onRetry={retry} />;
}
