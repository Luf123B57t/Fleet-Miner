import { useEffect, useMemo, useState } from "react";
import { useLocation } from "react-router-dom";
import { request } from "../api/client";
import { useRole } from "../contexts/RoleContext";
import { shortCanonicalId } from "../features/presentation/displayNames";

type HealthState = "checking" | "healthy" | "offline";

type Breadcrumb = { label: string; title?: string };

function breadcrumbs(pathname: string): Breadcrumb[] {
  if (pathname === "/runs/new") return [{ label: "Fleet Miner" }, { label: "Tạo lượt chạy mới" }];
  if (pathname === "/history" || pathname === "/") return [{ label: "Fleet Miner" }, { label: "Lịch sử lượt chạy" }];
  if (pathname === "/review") return [{ label: "Fleet Miner" }, { label: "Duyệt dữ liệu" }];
  if (pathname === "/datasets") return [{ label: "Fleet Miner" }, { label: "Datasets của tôi" }];
  if (pathname === "/labeling") return [{ label: "Fleet Miner" }, { label: "Gán nhãn & Đồng bộ" }];
  if (pathname === "/help") return [{ label: "Fleet Miner" }, { label: "Hướng dẫn sử dụng" }];
  const run = pathname.match(/^\/runs\/([^/]+)/)?.[1];
  const canonicalRun = run ? decodeURIComponent(run) : null;
  const runCrumb = canonicalRun ? { label: shortCanonicalId(canonicalRun), title: canonicalRun } : null;
  if (runCrumb && pathname.endsWith("/review")) return [{ label: "Fleet Miner" }, { label: "Duyệt dữ liệu" }, runCrumb];
  if (runCrumb && pathname.endsWith("/batch")) return [{ label: "Fleet Miner" }, { label: "Tổng quan batch" }, runCrumb];
  if (runCrumb) return [{ label: "Fleet Miner" }, { label: "Trạng thái xử lý" }, runCrumb];
  return [{ label: "Fleet Miner" }];
}

export function AppTopbar() {
  const { pathname } = useLocation();
  const crumbs = useMemo(() => breadcrumbs(pathname), [pathname]);
  const [health, setHealth] = useState<HealthState>("checking");
  const { role, setRole } = useRole();

  useEffect(() => {
    let active = true;
    const check = async () => {
      try {
        await request<unknown>("/api/health");
        if (active) setHealth("healthy");
      } catch {
        if (active) setHealth("offline");
      }
    };
    void check();
    const timer = window.setInterval(() => void check(), 15000);
    return () => { active = false; window.clearInterval(timer); };
  }, []);

  return <header className="app-topbar">
    <nav className="breadcrumbs" aria-label="Breadcrumb">
      {crumbs.map((crumb, index) => <span key={`${crumb.label}-${index}`} className={index === crumbs.length - 1 ? "current" : ""} title={crumb.title}>{index > 0 && <i aria-hidden="true">/</i>}{crumb.label}</span>)}
    </nav>
    <div className="topbar-actions">
      <div className={`backend-health ${health}`} title={health === "healthy" ? "Backend đang phản hồi" : health === "offline" ? "Không thể kết nối backend" : "Đang kiểm tra backend"}>
        <span className="health-dot" aria-hidden="true" />
        <span>{health === "healthy" ? "Backend · Healthy" : health === "offline" ? "Backend · Offline" : "Backend · Checking"}</span>
      </div>
      <label className="role-control" title="Role switching chưa thuộc G6; service boundary vẫn là nguồn phân quyền.">
        <span>Vai trò:</span>
        <select value={role} onChange={(event) => setRole(event.target.value as typeof role)} aria-label="Vai trò hiện tại"><option value="engineer">Kỹ sư</option><option value="reviewer">Reviewer</option></select>
      </label>
      <span className="topbar-bell" aria-hidden="true">🔔<i /></span>
    </div>
  </header>;
}
