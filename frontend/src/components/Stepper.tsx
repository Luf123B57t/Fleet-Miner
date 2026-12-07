export function Stepper({ current }: { current: number }) {
  const steps = ["Tác vụ & Mô hình", "Dữ liệu", "Cấu hình chọn lọc", "Xác nhận"];
  return <ol className="stepper" aria-label="Các bước tạo lượt chạy">{steps.map((step, index) => {
    const complete = index + 1 < current;
    return <li key={step} className={index + 1 === current ? "current" : complete ? "complete" : ""}><span aria-hidden="true">{complete ? "✓" : index + 1}</span><span className="step-label">{step}</span></li>;
  })}</ol>;
}
