import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { HelpModal } from "../../components/help/HelpModal";
import { CustomDatasetWizard } from "./CustomDatasetWizard";
import { defaultDatasetDraft } from "./workflow";
import { HELP_REGISTRY } from "../../components/help/helpRegistry";

describe("advanced dataset mapping presentation", () => {
  it("uses readable labels and help for every mapping field", () => {
    const markup = renderToStaticMarkup(<CustomDatasetWizard draft={{ ...defaultDatasetDraft, mode: "developer", developerSource: "csv" }} task="detection" onChange={() => undefined} />);
    for (const label of ["Image URI column", "Frame ID column", "Scene ID column", "Timestamp column", "Camera Channel column"]) expect(markup).toContain(label);
    expect(markup).toContain("Tên cột chứa đường dẫn tới file ảnh.");
    expect(markup).not.toContain("metadata_mapping");
  });

  it("shows the Folder structure help beside Dataset root only in Folder mode", () => {
    const folderMarkup = renderToStaticMarkup(<CustomDatasetWizard draft={{ ...defaultDatasetDraft, mode: "developer", developerSource: "folder" }} task="detection" onChange={() => undefined} />);
    const manifestMarkup = renderToStaticMarkup(<CustomDatasetWizard draft={{ ...defaultDatasetDraft, mode: "developer", developerSource: "jsonl" }} task="detection" onChange={() => undefined} />);

    expect(folderMarkup).toContain('aria-label="Cấu trúc dữ liệu cho Detection"');
    expect(manifestMarkup).not.toContain("Cấu trúc dữ liệu cho Detection");
  });

  it("uses Detection-only Folder guidance without Segmentation or Depth instructions", () => {
    const topic = HELP_REGISTRY.detectionFolderStructure;
    const markup = renderToStaticMarkup(<HelpModal topicId="detectionFolderStructure" onClose={() => undefined} />);

    expect(topic.title).toBe("Cấu trúc dữ liệu cho Detection");
    expect(topic.summary).toBe("Chuẩn bị ảnh và file nhãn theo một trong hai cách dưới đây.");
    for (const detail of ["1. Trộn trong cùng dataset", "2. Tách riêng", "YOLO .txt", "/data/traffic_dataset", "Current Fleet: /data/current_fleet", "Labeled Dataset: /data/labeled_dataset", "class_id x_center y_center width height", "images/0001.jpg", "labels/0001.txt", "Đã hiểu"]) {
      expect(markup).toContain(detail);
    }
    expect(markup).not.toContain("Segmentation");
    expect(markup).not.toContain("Depth");
  });

  it("uses Segmentation-only Folder guidance with PNG masks", () => {
    const folderMarkup = renderToStaticMarkup(<CustomDatasetWizard draft={{ ...defaultDatasetDraft, mode: "developer", developerSource: "folder" }} task="segmentation" onChange={() => undefined} />);
    const topic = HELP_REGISTRY.segmentationFolderStructure;
    const markup = renderToStaticMarkup(<HelpModal topicId="segmentationFolderStructure" onClose={() => undefined} />);

    expect(folderMarkup).toContain('aria-label="Cấu trúc dữ liệu cho Segmentation"');
    expect(topic.summary).toBe("Chuẩn bị ảnh và file mask theo một trong hai cách dưới đây.");
    for (const detail of ["1. Trộn trong cùng dataset", "2. Tách riêng", "Mask .png", "/data/segmentation_dataset", "Current Fleet: /data/current_fleet", "Labeled Dataset: /data/labeled_dataset", "File nhãn: mask PNG", "images/0001.jpg", "labels/0001.png", "Đã hiểu"]) {
      expect(markup).toContain(detail);
    }
    expect(markup).not.toContain(".npy");
    expect(markup).not.toContain("YOLO");
    expect(markup).not.toContain("Detection");
    expect(markup).not.toContain("Depth");
  });

  it("uses Depth-only Folder guidance with NPY depth maps", () => {
    const folderMarkup = renderToStaticMarkup(<CustomDatasetWizard draft={{ ...defaultDatasetDraft, mode: "developer", developerSource: "folder" }} task="depth" onChange={() => undefined} />);
    const topic = HELP_REGISTRY.depthFolderStructure;
    const markup = renderToStaticMarkup(<HelpModal topicId="depthFolderStructure" onClose={() => undefined} />);

    expect(folderMarkup).toContain('aria-label="Cấu trúc dữ liệu cho Depth"');
    expect(topic.summary).toBe("Chuẩn bị ảnh và file depth map theo một trong hai cách dưới đây.");
    for (const detail of ["1. Trộn trong cùng dataset", "2. Tách riêng", "Depth .npy", "/data/depth_dataset", "Current Fleet: /data/current_fleet", "Labeled Dataset: /data/labeled_dataset", "Depth map: .npy — mảng 2D float32, cùng kích thước với ảnh", "images/0001.jpg", "labels/0001.npy", "Đã hiểu"]) {
      expect(markup).toContain(detail);
    }
    expect(markup).not.toContain("YOLO");
    expect(markup).not.toContain("Mask");
    expect(markup).not.toContain("Detection");
    expect(markup).not.toContain("Segmentation");
  });
});
