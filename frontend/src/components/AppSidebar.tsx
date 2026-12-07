import { NavLink, useLocation } from "react-router-dom";

export function currentStatusPath(pathname: string): string | null {
  const match = pathname.match(/^\/runs\/([^/]+)(?:\/(?:review|batch))?$/);
  return match && match[1] !== "new" ? `/runs/${match[1]}` : null;
}

function linkClass({ isActive }: { isActive: boolean }) { return `nav-link ${isActive ? "active" : ""}`; }
export function isReviewPath(pathname: string): boolean { return pathname === "/review" || /^\/runs\/[^/]+\/review$/.test(pathname); }

export function AppSidebar() {
  const { pathname } = useLocation();
  return <aside className="sidebar">
    <div className="sidebar-brand">
      <span className="brand-mark">FM</span>
      <span><strong>Fleet Miner</strong><small>Tìm kiếm ảnh thông minh</small></span>
    </div>
    <NavLink to="/runs/new" className="create-run-cta">+ Tạo lượt chạy mới</NavLink>
    <div className="sidebar-divider" />
    <nav aria-label="Điều hướng chính">
      <NavLink to="/history" className={linkClass}><span aria-hidden="true">◷</span>Lịch sử lượt chạy</NavLink>
      <NavLink to="/review" className={() => `nav-link ${isReviewPath(pathname) ? "active" : ""}`}><span aria-hidden="true">🔍</span>Duyệt dữ liệu</NavLink>
      <NavLink to="/labeling" className={linkClass}><span aria-hidden="true">🔗</span>Gán nhãn &amp; Đồng bộ</NavLink>
      <NavLink to="/datasets" className={linkClass}><span aria-hidden="true">▣</span>Datasets của tôi</NavLink>
      <NavLink to="/help" className={linkClass}><span aria-hidden="true">📖</span>Hướng dẫn sử dụng</NavLink>
    </nav>
    <div className="sidebar-about">Fleet Miner tự động tìm kiếm và chọn lọc frame có giá trị cao từ tập dataset lớn.</div>
    <footer className="sidebar-footer"><span>MVP v2.0</span><span>© 2026</span></footer>
  </aside>;
}
