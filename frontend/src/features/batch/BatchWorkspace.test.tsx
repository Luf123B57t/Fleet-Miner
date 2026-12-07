import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { imageExportButtonLabel, imageExportCompletedDestination, ImageExportModal } from "./BatchWorkspace";

describe("ImageExportModal", () => {
  it("uses the dedicated modal and action-row classes", () => {
    const markup = renderToStaticMarkup(<ImageExportModal approvedCount={8} destinationRoot="F:\\exports" folderName="approved" saving={false} job={null} onDestinationRootChange={() => undefined} onFolderNameChange={() => undefined} onCancel={() => undefined} onSave={() => undefined} />);
    expect(markup).toContain("image-export-modal");
    expect(markup).toContain("image-export-modal-actions");
    expect(markup).toContain("Hủy");
    expect(markup).toContain("Lưu 8 ảnh");
  });

  it("allows a blank destination while retaining folder validation", () => {
    const enabled = renderToStaticMarkup(<ImageExportModal approvedCount={8} destinationRoot="" folderName="approved" saving={false} job={null} onDestinationRootChange={() => undefined} onFolderNameChange={() => undefined} onCancel={() => undefined} onSave={() => undefined} />);
    const disabled = renderToStaticMarkup(<ImageExportModal approvedCount={8} destinationRoot="" folderName="" saving={false} job={null} onDestinationRootChange={() => undefined} onFolderNameChange={() => undefined} onCancel={() => undefined} onSave={() => undefined} />);

    expect(enabled).toContain('value=""');
    expect(enabled).toContain("Để trống để lưu vào thư mục cha của Fleet Miner.");
    expect(enabled).toContain("Tự động: thư mục cha của Fleet Miner");
    expect(enabled).not.toContain('class="primary" disabled=""');
    expect(disabled).toContain('class="primary" disabled=""');
  });

  it("labels backend job progress without estimating it", () => {
    expect(imageExportButtonLabel(null, 8)).toBe("Lưu 8 ảnh");
    expect(imageExportButtonLabel({ job_id: "j", batch_id: "b", run_id: "r", state: "PENDING", processed_count: 0, total_count: 8, current_frame_id: null, destination: null, error: null }, 8)).toBe("Chuẩn bị lưu 0 / 8");
    expect(imageExportButtonLabel({ job_id: "j", batch_id: "b", run_id: "r", state: "RUNNING", processed_count: 3, total_count: 8, current_frame_id: "f", destination: null, error: null }, 8)).toBe("Lưu 3 / 8 ảnh");
    expect(imageExportButtonLabel({ job_id: "j", batch_id: "b", run_id: "r", state: "RUNNING", processed_count: 8, total_count: 8, current_frame_id: "f", destination: null, error: null }, 8)).toBe("Đang hoàn tất 8 / 8 ảnh…");
    expect(imageExportCompletedDestination({ job_id: "j", batch_id: "b", run_id: "r", state: "COMPLETED", processed_count: 8, total_count: 8, current_frame_id: "f", destination: "F:\\exports\\approved", error: null })).toBe("F:\\exports\\approved");
  });
});
