import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ModelStep } from "./ModelStep";
import { defaultModelDraft, modelDraftForFamily, modelDraftForVersion } from "./workflow";
import type { ModelCatalogResponse, VerifyModelResponse } from "../../types/api";

const catalog: ModelCatalogResponse = { tasks: [{ task: "detection", label: "Object Detection", families: [{ family: "YOLO", label: "YOLO", available: true, versions: [{ version: "yolov5n", label: "YOLOv5n", available: false, model_id: null, uncertainty_method: null, calibration_required: null, unavailable_reason: "runtime_profile_not_proven", architecture: "YOLOv5", variant: "n" }, { version: "yolo11s", label: "YOLO11s", available: true, model_id: "yolo11s", uncertainty_method: "lius", calibration_required: true, unavailable_reason: null, architecture: "YOLO11", variant: "s" }, { version: "v10m", label: "YOLOv10m", available: false, model_id: null, uncertainty_method: null, calibration_required: null, unavailable_reason: "nms_free_probability_capture_not_verified", architecture: "YOLOv10", variant: "m" }, { version: "yolo11x", label: "YOLO11x", available: true, model_id: "yolo11x", uncertainty_method: "lius", calibration_required: true, unavailable_reason: null, architecture: "YOLO11", variant: "x" }, { version: "v26n", label: "YOLO26n", available: false, model_id: null, uncertainty_method: null, calibration_required: null, unavailable_reason: "nms_free_probability_capture_not_verified", architecture: "YOLO26", variant: "n" }, { version: "nas-s", label: "YOLO-NAS-S", available: false, model_id: null, uncertainty_method: null, calibration_required: null, unavailable_reason: "optional_runtime_dependency_not_installed", architecture: "YOLO-NAS", variant: "S" }, { version: "yolox-nano", label: "YOLOX-Nano", available: false, model_id: null, uncertainty_method: null, calibration_required: null, unavailable_reason: "native_yolox_runtime_not_proven", architecture: "YOLOX", variant: "Nano", aliases: ["nano"] }, { version: "world-sv2", label: "YOLOv8s-worldv2", available: false, model_id: null, uncertainty_method: null, calibration_required: null, unavailable_reason: "requires_open_vocabulary_class_prompt_contract", architecture: "YOLO-World", variant: "s-worldv2" }, { version: "pose", label: "YOLO-Pose", available: false, model_id: null, uncertainty_method: null, calibration_required: null, unavailable_reason: "pose_task_not_in_current_fleet_miner_contract", architecture: "YOLO-Pose", variant: "pose" }] }, { family: "DETR", label: "DETR", available: true, versions: [{ version: "detr", label: "DETR", available: true, model_id: "detr-resnet-50", uncertainty_method: "tta_detection_disagreement", calibration_required: false, unavailable_reason: null }, { version: "rt-detr", label: "RT-DETR", available: false, model_id: null, uncertainty_method: null, calibration_required: null, unavailable_reason: "not_implemented" }] }] }] };
const render = (draft = defaultModelDraft) => renderToStaticMarkup(<ModelStep catalog={catalog} draft={draft} readiness={null} pending={false} error={null} onChange={() => undefined} onValidate={() => undefined} />);

describe("catalog-backed model UI", () => {
  it("renders unavailable YOLO versions from catalog without exposing model IDs", () => {
    const markup = render(modelDraftForFamily(defaultModelDraft, "YOLO"));
    expect(markup).toContain("YOLOv5n");
    expect(markup).toContain("YOLOv10m");
    expect(markup).toContain("Ứng dụng chưa hỗ trợ");
    expect(markup).not.toContain("yolo11s");
  });
  it("keeps RT-DETR nested under DETR and unavailable", () => {
    const markup = render(modelDraftForFamily(defaultModelDraft, "DETR"));
    expect(markup).toContain("RT-DETR");
    expect(markup).toContain("Ứng dụng chưa hỗ trợ");
  });
  it("shows checkpoint only for an available catalog version", () => {
    const draft = modelDraftForVersion(modelDraftForFamily(defaultModelDraft, "YOLO"), catalog.tasks[0].families[0].versions[1]);
    expect(render(draft)).toContain("Checkpoint");
  });
  it("renders exact YOLO variants and never claims the whole family is NMS-based", () => {
    const markup = render(modelDraftForFamily(defaultModelDraft, "YOLO"));
    for (const label of ["YOLOv5n", "YOLOv10m", "YOLO11x", "YOLO26n", "YOLO-NAS-S", "YOLOX-Nano", "YOLOv8s-worldv2", "YOLO-Pose"]) expect(markup).toContain(label);
    expect(markup).toContain("khả năng được xác thực theo từng model");
    expect(markup).not.toContain("Single-stage, NMS-based detection");
  });
  it("shows the confidence threshold only for detection", () => {
    const detectionDraft = modelDraftForVersion(modelDraftForFamily(defaultModelDraft, "YOLO"), catalog.tasks[0].families[0].versions[1]);
    const detectionMarkup = render(detectionDraft);
    expect(detectionMarkup).toContain("Confidence threshold");
    expect(detectionMarkup).toContain("Ngưỡng tin cậy tối thiểu để giữ một dự đoán.");

    const depthCatalog: ModelCatalogResponse = { tasks: [{ task: "depth", label: "Depth", families: [{ family: "Depth Anything", label: "Depth Anything", available: true, versions: [{ version: "v2-small", label: "V2 Small", available: true, model_id: "depth-anything-v2-small", uncertainty_method: "tta_relative_disagreement", calibration_required: true, unavailable_reason: null }] }] }] };
    const depthDraft = { ...defaultModelDraft, task: "depth" as const, modelFamily: "Depth Anything", modelVersion: "v2-small", modelId: "depth-anything-v2-small" };
    expect(renderToStaticMarkup(<ModelStep catalog={depthCatalog} draft={depthDraft} pending={false} error={null} onChange={() => undefined} onValidate={() => undefined} />)).not.toContain("Confidence threshold");
  });
  it("shows verified Depth evidence without altering the checkpoint input", () => {
    const depthCatalog: ModelCatalogResponse = { tasks: [{ task: "depth", label: "Depth", families: [{ family: "Depth Anything", label: "Depth Anything", available: true, versions: [{ version: "v2-small", label: "V2 Small", available: true, model_id: "depth-anything-v2-small", uncertainty_method: "tta_relative_disagreement", calibration_required: true, unavailable_reason: null, architecture: "Depth Anything", variant: "V2 Small" }] }] }] };
    const draft = { ...defaultModelDraft, task: "depth" as const, modelFamily: "Depth Anything", modelVersion: "v2-small", modelId: "depth-anything-v2-small", checkpointRef: "F:\\PAST\\VinUni\\BUILD_PHASE\\test_data\\depth-anything-v2-small" };
    const verification: VerifyModelResponse = { verified: true, model_id: draft.modelId, task: "depth", architecture: "Depth Anything", variant: "V2 Small", checkpoint_status: "valid", checkpoint_kind: "directory", checkpoint_layout: "transformers", requested_device: "CUDA", resolved_device: "CUDA", declared_capabilities: {}, verified_capabilities: {}, uncertainty_method: "tta_relative_disagreement", calibration_required: true, verification_version: "v1", verification_fingerprint: "fingerprint", blocker_code: null, blocker_reason: null };
    const markup = renderToStaticMarkup(<ModelStep catalog={depthCatalog} draft={draft} verification={verification} pending={false} error={null} onChange={() => undefined} onValidate={() => undefined} />);
    expect(markup).toContain("Model đã xác thực");
    expect(markup).toContain("TTA Relative Disagreement");
    expect(markup).toContain(draft.checkpointRef);
  });
  it("shows the backend-resolved CUDA device for AUTO", () => {
    const draft = modelDraftForVersion(modelDraftForFamily(defaultModelDraft, "YOLO"), catalog.tasks[0].families[0].versions[1]);
    const verification: VerifyModelResponse = { verified: true, model_id: "yolo11s", task: "detection", architecture: "YOLO", variant: "11s", checkpoint_status: "verified", checkpoint_kind: "pt", checkpoint_layout: "yolo_pt", requested_device: "AUTO", resolved_device: "cuda", declared_capabilities: {}, verified_capabilities: {}, uncertainty_method: "lius", calibration_required: true, verification_version: "v1", verification_fingerprint: "fingerprint", blocker_code: null, blocker_reason: null };

    expect(renderToStaticMarkup(<ModelStep catalog={catalog} draft={draft} verification={verification} pending={false} error={null} onChange={() => undefined} onValidate={() => undefined} />)).toContain("CUDA · Tự động");
  });
  it("renders checkpoint help supplied by the catalog", () => {
    const segmentationCatalog: ModelCatalogResponse = { tasks: [{ task: "segmentation", label: "Segmentation", families: [{ family: "SegFormer", label: "SegFormer", available: true, versions: [{ version: "b0-ade512", label: "B0 / ADE512", available: true, model_id: "segformer-b0-ade512", uncertainty_method: "pixel_entropy_gmm_all", calibration_required: true, unavailable_reason: null, checkpoint_help: "Thư mục HuggingFace\n\nFile .pth\n\nB0 / ADE512\n\ntự nhận biết" }] }] }] };
    const draft = { ...defaultModelDraft, task: "segmentation" as const, modelFamily: "SegFormer", modelVersion: "b0-ade512", modelId: "segformer-b0-ade512" };

    const markup = renderToStaticMarkup(<ModelStep catalog={segmentationCatalog} draft={draft} pending={false} error={null} onChange={() => undefined} onValidate={() => undefined} />);
    expect(markup).toContain("File .pth");
    expect(markup).not.toContain("Confidence threshold");
  });
});
