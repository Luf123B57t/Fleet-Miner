import { afterEach, describe, expect, it, vi } from "vitest";
import {
  initialActivityStartMs,
  liveElapsedSeconds,
  reconcileActivityStartMs,
} from "./LiveActivityProgress";

const now = new Date("2026-08-30T00:00:00.000Z");

describe("LiveActivityProgress clock", () => {
  afterEach(() => vi.useRealTimers());

  it("ticks from a zero elapsed fallback using wall-clock time", () => {
    vi.useFakeTimers();
    vi.setSystemTime(now);
    const start = initialActivityStartMs(Date.now(), null, 0);
    expect(liveElapsedSeconds(Date.now(), start)).toBe(0);
    vi.advanceTimersByTime(1000);
    expect(liveElapsedSeconds(Date.now(), start)).toBe(1);
    vi.advanceTimersByTime(4000);
    expect(liveElapsedSeconds(Date.now(), start)).toBe(5);
  });

  it("starts from the backend elapsed value and catches up after a delayed tick", () => {
    vi.useFakeTimers();
    vi.setSystemTime(now);
    const start = initialActivityStartMs(Date.now(), null, 12);
    expect(liveElapsedSeconds(Date.now(), start)).toBe(12);
    vi.advanceTimersByTime(1000);
    expect(liveElapsedSeconds(Date.now(), start)).toBe(13);
    vi.advanceTimersByTime(29000);
    expect(liveElapsedSeconds(Date.now(), start)).toBe(42);
  });

  it("uses a valid server start timestamp", () => {
    vi.useFakeTimers();
    vi.setSystemTime(now);
    const start = initialActivityStartMs(Date.now(), "2026-08-29T23:59:50.000Z", 0);
    expect(liveElapsedSeconds(Date.now(), start)).toBe(10);
    vi.advanceTimersByTime(1000);
    expect(liveElapsedSeconds(Date.now(), start)).toBe(11);
  });

  it("reconciles same-activity server updates forward but never backward", () => {
    vi.useFakeTimers();
    vi.setSystemTime(now);
    const start = initialActivityStartMs(Date.now(), null, 12);
    vi.advanceTimersByTime(3000);
    const forward = reconcileActivityStartMs(start, Date.now(), null, 20);
    expect(liveElapsedSeconds(Date.now(), forward)).toBe(20);
    vi.advanceTimersByTime(2000);
    const stale = reconcileActivityStartMs(forward, Date.now(), null, 12);
    expect(liveElapsedSeconds(Date.now(), stale)).toBe(22);
  });

  it("reanchors only when a new logical identity creates a new anchor", () => {
    vi.useFakeTimers();
    vi.setSystemTime(now);
    const lius = initialActivityStartMs(Date.now(), null, 8);
    vi.advanceTimersByTime(2000);
    expect(liveElapsedSeconds(Date.now(), lius)).toBe(10);
    const rarity = initialActivityStartMs(Date.now(), null, 0);
    expect(liveElapsedSeconds(Date.now(), rarity)).toBe(0);
  });

  it("uses a safe fallback for invalid timestamps and elapsed values", () => {
    vi.useFakeTimers();
    vi.setSystemTime(now);
    const start = initialActivityStartMs(Date.now(), "not-a-date", null);
    expect(liveElapsedSeconds(Date.now(), start)).toBe(0);
    vi.advanceTimersByTime(1000);
    expect(liveElapsedSeconds(Date.now(), start)).toBe(1);
  });
});
