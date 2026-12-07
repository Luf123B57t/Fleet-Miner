import { useEffect, useState } from "react";

function parsedStartMs(startedAt?: string | null): number | null {
  if (!startedAt) return null;
  const parsed = Date.parse(startedAt);
  return Number.isFinite(parsed) ? parsed : null;
}

export function initialActivityStartMs(
  nowMs: number,
  startedAt?: string | null,
  initialElapsedSeconds?: number | null,
): number {
  const parsed = parsedStartMs(startedAt);
  if (parsed !== null) return parsed;
  const elapsed = Number.isFinite(initialElapsedSeconds) ? Math.max(0, initialElapsedSeconds ?? 0) : 0;
  return nowMs - elapsed * 1000;
}

export function reconcileActivityStartMs(
  currentStartMs: number,
  nowMs: number,
  startedAt?: string | null,
  initialElapsedSeconds?: number | null,
): number {
  return Math.min(currentStartMs, initialActivityStartMs(nowMs, startedAt, initialElapsedSeconds));
}

export function liveElapsedSeconds(nowMs: number, startMs: number): number {
  return Math.max(0, Math.floor((nowMs - startMs) / 1000));
}

export function LiveActivityProgress({ identity, startedAt, initialElapsedSeconds = 0 }: {
  identity: string;
  startedAt?: string | null;
  initialElapsedSeconds?: number | null;
}) {
  const [now, setNow] = useState(() => Date.now());
  const [anchor, setAnchor] = useState(() => ({
    identity,
    startMs: initialActivityStartMs(Date.now(), startedAt, initialElapsedSeconds),
  }));
  useEffect(() => {
    const currentNow = Date.now();
    setNow(currentNow);
    setAnchor({ identity, startMs: initialActivityStartMs(currentNow, startedAt, initialElapsedSeconds) });
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [identity]);
  useEffect(() => {
    const currentNow = Date.now();
    setNow(currentNow);
    setAnchor((current) => current.identity === identity
      ? { ...current, startMs: reconcileActivityStartMs(current.startMs, currentNow, startedAt, initialElapsedSeconds) }
      : current);
  }, [identity, startedAt, initialElapsedSeconds]);
  const seconds = liveElapsedSeconds(now, anchor.startMs);
  return <small className="live-activity-progress">Đã chạy {seconds} giây</small>;
}
