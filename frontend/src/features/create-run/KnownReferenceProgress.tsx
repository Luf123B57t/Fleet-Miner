import type { KnownReferenceBuildResponse } from "../../types/api";
import { LiveActivityProgress } from "../../components/LiveActivityProgress";

function phaseCopy(progress: KnownReferenceBuildResponse): { title: string; action: string } {
  if (progress.phase === "LOADING_EMBEDDING_MODEL") return { title: "Bước 2/5 · Chuẩn bị model embedding", action: "Đang tải OpenCLIP ViT-B/32 vào bộ nhớ..." };
  if (progress.phase === "EMBEDDING" && progress.substage === "CHECKING_EMBEDDING_CACHE") return { title: "Bước 3/5 · Kiểm tra embedding đã có", action: "Đã kiểm tra cache" };
  if (progress.phase === "EMBEDDING") return { title: "Bước 3/5 · Đang tạo embedding", action: "Đã tạo embedding" };
  if (progress.phase === "PERSISTING_REFERENCE" && progress.substage === "BUILDING_MEMORY_ENTRIES") return { title: "Bước 4/5 · Đang chuẩn bị Known Reference", action: "Đã đóng gói embedding" };
  if (progress.phase === "PERSISTING_REFERENCE" && progress.substage === "VERIFYING_MEMORY_ENTRIES") return { title: "Bước 4/5 · Đang kiểm tra Known Reference", action: "Đã xác thực" };
  if (progress.phase === "PERSISTING_REFERENCE") return { title: "Bước 4/5 · Đang ghi manifest", action: "Đang ghi manifest..." };
  return { title: "Bước 5/5 · Known Reference sẵn sàng", action: "Known Reference sẵn sàng" };
}

export function knownReferenceProgressLabel(progress: KnownReferenceBuildResponse | null): string {
  return progress ? phaseCopy(progress).action : "Đang chuẩn bị reference…";
}

export function knownReferenceActivityIdentity(progress: Pick<KnownReferenceBuildResponse, "build_id" | "phase" | "substage">): string {
  return `${progress.build_id}:${progress.phase}:${progress.substage ?? ""}`;
}

export function KnownReferenceProgress({ progress }: { progress: KnownReferenceBuildResponse }) {
  const copy = phaseCopy(progress);
  const processed = progress.phase_processed_frames;
  const total = progress.phase_total_frames;
  const hasFrameProgress = processed !== null && total !== null && processed > 0;
  const percent = hasFrameProgress ? Math.round(processed / total * 100) : null;
  if (progress.phase === "COMPLETED") return <div className="reference-progress" aria-live="polite"><strong>✓ {copy.title}</strong><p>{progress.total_frames} / {progress.total_frames} frame</p></div>;
  const timer = <LiveActivityProgress identity={knownReferenceActivityIdentity(progress)} initialElapsedSeconds={progress.elapsed_seconds} />;
  if (!hasFrameProgress) return <div className="reference-progress" aria-live="polite"><strong>{copy.title}</strong><p>{total ? `${copy.action} ${total} frame...` : copy.action}</p>{timer}</div>;
  return <div className="reference-progress" aria-live="polite"><div className="reference-progress-label"><span><strong>{copy.title}</strong><br />{copy.action} <strong>{processed} / {total} frame</strong>{progress.phase === "EMBEDDING" && progress.batch_index !== null && progress.total_batches !== null && <><br />Batch {progress.batch_index} / {progress.total_batches}</>}</span><strong>{percent}%</strong></div><div className="reference-progress-track" role="progressbar" aria-label={copy.title} aria-valuemin={0} aria-valuemax={total} aria-valuenow={processed}><span style={{ width: `${percent}%` }} /></div>{timer}</div>;
}
