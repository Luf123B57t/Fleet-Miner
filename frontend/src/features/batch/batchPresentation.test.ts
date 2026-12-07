import { describe, expect, it } from "vitest";
import { batchState, canLock, exportPreviewNote, filterExportsByFormat, formatExportCreatedAt } from "./batchPresentation";
import type { BatchSummaryResponse, ExportResponse } from "../../types/api";

const summary = (overrides: Partial<BatchSummaryResponse> = {}): BatchSummaryResponse => ({
  batch_id: "b", run_id: "r", status: "DRAFT", revision: 1, selected_count: 2,
  approved_count: 1, rejected_count: 1, pending_count: 0, lockable: true,
  blocking_reasons: [], created_at: "", updated_at: "", ...overrides,
});

const exportItem = (overrides: Partial<ExportResponse>): ExportResponse => ({
  export_id: "export-a", batch_id: "batch", run_id: "run", format: "CSV", schema_version: "v1", filename: "a.csv",
  item_count: 1, checksum: { algorithm: "sha256", digest: "digest" }, created_at: "2026-08-23T10:00:00Z", download_href: "", ...overrides,
});

describe("batch presentation", () => {
  it("uses server lockability and status without recomputing counts", () => {
    expect(batchState(summary())).toBe("ready");
    expect(canLock(summary({ lockable: false }), false, false)).toBe(false);
    expect(batchState(summary({ status: "LOCKED", lockable: false }))).toBe("locked");
  });

  it("shows the JSONL layout note only while its preview is visible", () => {
    expect(exportPreviewNote("JSONL", true)).toBe("Bản xem mẫu được định dạng để dễ đọc. File JSONL tải xuống vẫn giữ chuẩn 1 record trên mỗi dòng.");
    expect(exportPreviewNote("JSONL", false)).toBeNull();
    expect(exportPreviewNote("JSON", true)).toBeNull();
    expect(exportPreviewNote("CSV", true)).toBeNull();
  });

  it("filters export history by format and sorts newest first", () => {
    const exports = [
      exportItem({ export_id: "csv-old", created_at: "2026-08-23T09:00:00Z" }),
      exportItem({ export_id: "json", format: "JSON" }),
      exportItem({ export_id: "csv-new", created_at: "2026-08-23T11:00:00Z" }),
      exportItem({ export_id: "jsonl", format: "JSONL" }),
    ];
    expect(filterExportsByFormat(exports, "CSV").map((item) => item.export_id)).toEqual(["csv-new", "csv-old"]);
    expect(filterExportsByFormat(exports, "JSON").map((item) => item.export_id)).toEqual(["json"]);
  });

  it("formats valid export timestamps and safely handles invalid values", () => {
    expect(formatExportCreatedAt("2026-08-23T10:00:00Z")).not.toBe("");
    expect(formatExportCreatedAt("invalid")).toBe("Không rõ thời gian");
  });
});
