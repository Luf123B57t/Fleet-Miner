export interface HelpTopicContent { title: string; summary: string; }

export const HELP_REGISTRY: Record<string, HelpTopicContent> = {
  modelRisk: { title: "Rủi ro mô hình", summary: "Được backend xác định từ model đã kiểm tra." },
  novelty: { title: "Độ mới", summary: "So sánh với Known Reference khi backend có reference hợp lệ." },
  rarity: { title: "Độ hiếm", summary: "Được backend tính trong quy trình chọn dữ liệu." },
  knownReference: { title: "Known Reference", summary: "Tùy chọn, dùng cho Độ mới và không thay thế dữ liệu đã gán nhãn." },
  labeledData: { title: "Tập đã gán nhãn", summary: "Dùng cho calibration; không trở thành candidate mining." },
  unlabeledData: { title: "Tập chưa gán nhãn", summary: "Là pool ứng viên để mining khi backend xác nhận sẵn sàng." },
  topK: { title: "Top-K", summary: "Số lượng frame được yêu cầu; backend lưu kết quả chọn cuối cùng." },
  seed: { title: "Seed", summary: "Giúp tái lập kết quả khi dữ liệu và cấu hình không đổi." },
  modelVerify: { title: "Kiểm tra model", summary: "Backend kiểm tra checkpoint, identity và capability trước khi chạy." },
  datasetFolderStructure: { title: "Cấu trúc Folder dataset", summary: "Nếu chọn “Trộn trong cùng dataset”, Dataset root là thư mục cha chứa:\n\n<dataset-root>/\n├── images/   Ảnh/frame\n└── labels/   Ground Truth\n\nKhông nhập trực tiếp đường dẫn tới images/ hoặc labels/. Label phải có cùng tên và cùng đường dẫn tương đối với ảnh, chỉ đổi phần mở rộng.\n\nVí dụ:\nimages/CAM_FRONT/0001.jpg\n↔ labels/CAM_FRONT/0001.txt\n\nĐịnh dạng hỗ trợ:\n• Detection: YOLO .txt\n• Segmentation: class-id mask .png hoặc .npy\n• Depth: .npy, uint16 .png hoặc .pfm\n\nKhông trộn nhiều định dạng nhãn cho cùng một task.\n\nNếu chọn “Tách riêng Labeled và Unlabeled”, Current Fleet có thể chỉ chứa ảnh; dataset L riêng phải có Ground Truth hợp lệ." },
  detectionFolderStructure: { title: "Cấu trúc dữ liệu cho Detection", summary: "Chuẩn bị ảnh và file nhãn theo một trong hai cách dưới đây." },
  segmentationFolderStructure: { title: "Cấu trúc dữ liệu cho Segmentation", summary: "Chuẩn bị ảnh và file mask theo một trong hai cách dưới đây." },
  depthFolderStructure: { title: "Cấu trúc dữ liệu cho Depth", summary: "Chuẩn bị ảnh và file depth map theo một trong hai cách dưới đây." },
  cvat: { title: "CVAT", summary: "Chỉ hiển thị trạng thái và job do backend connector trả về." },
  labelStudio: { title: "Label Studio", summary: "Chỉ hiển thị trạng thái và job do backend connector trả về." },
};
