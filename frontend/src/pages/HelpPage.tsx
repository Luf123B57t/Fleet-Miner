import { useState, type ReactNode } from "react";

interface HelpSection { icon: string; title: string; content: ReactNode; }

const workflow = [
  ["Chọn dữ liệu", "Index Current Fleet và chuẩn bị phân vùng L/U từ dữ liệu thực."],
  ["Chọn mô hình", "Chọn architecture đã được backend catalog hỗ trợ và xác thực checkpoint."],
  ["Cấu hình chọn lọc", "Thiết lập Final-K, Known Reference và trọng số Hybrid khi phù hợp."],
  ["Tạo lượt chạy", "Preflight kiểm tra cấu hình trước khi pipeline bắt đầu."],
  ["Duyệt kết quả", "Reviewer xem và xác nhận các frame đã được chọn."],
];

const sections: HelpSection[] = [
  { icon: "🚗", title: "Fleet Miner là gì?", content: <p>Fleet Miner hỗ trợ tìm và chọn các frame có giá trị cao từ fleet dataset lớn để phục vụ kiểm tra, gán nhãn và cải thiện mô hình.</p> },
  { icon: "🔄", title: "Quy trình làm việc chính", content: <div className="help-steps">{workflow.map(([title, description], index) => <div className="help-step" key={title}><span>{index + 1}</span><div><strong>{title}</strong><p>{description}</p></div></div>)}</div> },
  { icon: "📊", title: "Điểm số AI (U/N/R)", content: <div className="help-score-list"><Score tone="u" code="U" title="Model Risk" description="Mức độ mô hình không chắc chắn về frame. Giá trị này do backend xác định theo capability đã được xác thực." /><Score tone="n" code="N" title="Novelty" description="Độ mới khi so sánh frame với Known Reference, tức dữ liệu đã biết trước đó." /><Score tone="r" code="R" title="Rarity" description="Mức độ hiếm gặp của điều kiện trong dataset hiện tại." /></div> },
  { icon: "👥", title: "Vai trò người dùng", content: <div className="help-role-grid"><div className="help-role-card"><strong>Kỹ sư</strong><p>Chuẩn bị dữ liệu, chọn mô hình, tạo và theo dõi lượt chạy.</p></div><div className="help-role-card"><strong>Reviewer</strong><p>Duyệt frame được chọn và ghi nhận quyết định review.</p></div></div> },
  { icon: "⌨️", title: "Phím tắt khi duyệt frame", content: <div className="help-shortcuts"><div><span><kbd>←</kbd><kbd>→</kbd></span><p>Chuyển giữa các frame.</p></div><div><span><kbd>A</kbd></span><p>Chấp nhận frame đang chọn.</p></div><div><span><kbd>R</kbd></span><p>Từ chối frame đang chọn.</p></div></div> },
  { icon: "🖥️", title: "Backend & trạng thái hệ thống", content: <p>Chip backend trên topbar hiển thị trạng thái kết nối với Fleet Miner backend. Trạng thái được frontend cập nhật từ API health và không phải công tắc mô phỏng.</p> },
  { icon: "🚫", title: "Những gì Fleet Miner KHÔNG làm", content: <ul className="help-not-list"><li><span>✕</span>Tự thay đổi dữ liệu, annotation hoặc kết quả backend.</li><li><span>✕</span>Tự tạo điểm U/N/R có thể chỉnh sửa bằng tay.</li><li><span>✕</span>Thay thế quy trình review và quyết định của người dùng.</li></ul> },
];

export function HelpPage() {
  const [openIndex, setOpenIndex] = useState(0);
  return <section className="help-page">
    <header className="help-header"><h1>Hướng dẫn sử dụng</h1><p>Tài liệu Fleet Miner MVP v2.0</p></header>
    <div className="help-accordion-list">{sections.map((section, index) => {
      const open = openIndex === index;
      return <section className={`help-accordion ${open ? "open" : ""}`} key={section.title}>
        <button type="button" className="help-accordion-trigger" aria-expanded={open} onClick={() => setOpenIndex(open ? -1 : index)}><span><i aria-hidden="true">{section.icon}</i>{section.title}</span><b aria-hidden="true">▾</b></button>
        {open && <div className="help-accordion-content">{section.content}</div>}
      </section>;
    })}</div>
  </section>;
}

function Score({ tone, code, title, description }: { tone: "u" | "n" | "r"; code: string; title: string; description: string }) {
  return <div className={`help-score-row ${tone}`}><span>{code}</span><div><strong>{title}</strong><p>{description}</p></div></div>;
}
